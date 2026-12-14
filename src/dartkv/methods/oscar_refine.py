"""StrataFlux-KV accuracy path on the OSCAR base (arXiv 2611.08363, Sec. 3.3),
plus a per-step log of which tokens attention actually reads.

StrataFlux keeps a low-bit KV cache on the GPU and stores "refinement
bits" for every entry in host RAM or on SSD. At each decode step it scores
tokens by the attention the resident low-bit keys give them, fetches the
refinement bits of the top-scoring tokens only, and recomputes their
scores and value contributions at higher precision. The paper's KV result
(RULER-NIAH 128K, Llama-3.1-8B-Instruct, KVarN 2/2 base): 68.6 -> 78.1.

Two things live in this class.

Reading log (always on). At every decode step and layer, from the
attention over the cache the model is actually running with:

  score[h, i]   max over the query heads sharing KV head h of the
                attention given to token i (paper Eq. 7)
  top-k set     the `refine_topk` highest-scoring tokens per KV head
  hot set       tokens with score > `refine_hot_thr`
  hot token    once all layers of a step are logged, a token whose mean
                attention mass per (layer, KV head) is >= `refine_hot_lift`
                times the uniform level 1/t of that step. "In the top-k of
                any layer and head" covers most of a context (32 layers x
                8 heads x 256) and says nothing, so the token-level history
                (how long it stays hot, whether it comes back) uses this
  per token     how many steps in the top-k set / hot set, first and
                last such step, how often a token came back after a run
                of unselected steps
  per step      attention mass of the top-k set and of the top 10% of
                tokens, fraction of (head, token) pairs that are hot,
                cosine similarity between the query now and 1 / 16 / 64 /
                256 steps earlier
  age           distance from the current position to the tokens being
                read, counted and attention-weighted (a fixed window can
                only serve young reads)

This is the raw material for asking whether "hot" and "cold" are stable,
how fast a token cools and how often it comes back. With `refine_apply`
off the log is taken and the attention is then computed by ordinary SDPA,
so the run is exactly the base method's.

Refinement (`refine_apply=True`): the top-k tokens are re-scored and
re-weighted with a copy of the middle quantized at `refine_bits` in the
rotated frame. It stands in for the refinement bits, which are assumed to
be always available: nothing is offloaded, so no transfer is modelled and
no memory is saved.

Differences from the paper: tokens are selected one by one (it packs
consecutive tokens into groups); the base quantizer is OSCAR's rather
than KVarN's; the refined copy is a plain higher-bit quantization that
keeps OSCAR's clip rather than nested sub-interval indices.

Set DARTKV_REFINE_DUMP=<dir> to save the per-token counters of each run.
"""
from __future__ import annotations

import math
import os
import time
import pathlib
import weakref

import torch

from ..quant.uniform import (dequantize_asym, pack_int, quantize_asym,
                              unpack_int)
from .oscar_recent import OscarRecentMethod

# a selection that follows >= this many unselected steps counts as a return
_GAPS = (1, 4, 16, 64, 256, 1024)
_N_AGE_BINS = 18                     # floor(log2(age)), age in [1, 2**18)
_PR_AT = (4096, 8192, 16384, 32768)  # context lengths at which `price` counts the prompt's middle
_AGE_256 = 8                         # first bin with age >= 256
_Q_LAGS = (1, 16, 64, 256)
_COUNTERS = ("n", "first", "last", "n_thr", "first_thr", "last_thr")
_SERIES = ("cover", "top10", "hot_frac") + tuple(f"qsim{g}" for g in _Q_LAGS)
_SER_CAP = 1024                     # steps a series holds before it doubles
_INT_MAX = 2 ** 31 - 1
# DARTKV_REFINE_SIGNAL=<every>: the candidate read signals logged for every
# token, every <every> steps (see OscarRefineMethod._signal_step)
_SIG_NAMES = ("born", "n_reads", "last_read", "cum_lift",
              "ema_lift_64", "ema_lift_256", "ema_lift_1024",
              "ema_logit_64", "ema_logit_256", "ema_logit_1024",
              "ema_topk_256", "lift_now")
_SIG_TAUS = (64, 256, 1024)
# DARTKV_REFINE_SIGNAL_KIND: what the decayed signal sums (see
# OscarRefineMethod._kind_layer); mass is the signal so far
_SIGNAL_KINDS = ("mass", "hmax", "vdev", "knorm")


def _take(x: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    """x [b, h_kv, t, d], i [h_kv, n] -> [b, h_kv, n, d]."""
    return x.gather(2, i[None, :, :, None].expand(x.shape[0], *i.shape,
                                                  x.shape[3]))


def _age_bins(age: torch.Tensor) -> torch.Tensor:
    return torch.log2(age.float().clamp_min(1)).floor().long().clamp(
        0, _N_AGE_BINS - 1)


class OscarRefineMethod(OscarRecentMethod):
    name = "oscar_refine"
    online = True

    _ACTIVE = None        # weakref to the method of the run generating now
    _ORIG_SDPA = None
    _DUMPS = 0

    def __init__(self, refine_bits: int = 3, refine_topk: int = 256,
                 refine_scope: str = "kv", refine_apply: bool = False,
                 refine_hot_thr: float = 1e-3, refine_hot_lift: float = 32.0,
                 refine_keep: str = "off", refine_cool: int = 256,
                 refine_protect: str = "none",
                 refine_budget: int = 1024, refine_score: str = "age",
                 refine_total: int = 0, refine_demote: str = "recover",
                 refine_evict: int = 0, refine_evict_prefill: int = 0,
                 refine_evict_pos: int = 0, refine_evict_cap: int = 0,
                 **kw):
        super().__init__(**kw)
        assert refine_keep in ("off", "first", "every", "cool",
                               "drop", "topb", "price"), refine_keep
        assert refine_score in ("age", "ema", "mass", "pos"), refine_score
        assert refine_demote in ("recover", "discard"), refine_demote
        assert refine_protect in ("none", "target", "all"), refine_protect
        assert refine_scope in ("kv", "k"), refine_scope
        self.refine_bits = int(refine_bits)
        self.refine_topk = int(refine_topk)
        self.refine_scope = refine_scope
        self.refine_apply = bool(refine_apply)
        self.refine_hot_thr = float(refine_hot_thr)
        self.refine_hot_lift = float(refine_hot_lift)
        # write-side ladder: the kept tokens' K is served from the refined
        # copy. "first": decided once, at the first decode step; "every":
        # once hot, kept for good; "cool": kept while hot, back to the base
        # bits after `refine_cool` quiet steps, served again if hot again
        # (the refined copy always exists: an upper bound); "drop": the
        # same, but irreversible as in a real system that frees the copy —
        # a token quiet for `refine_cool` steps never comes back.
        # "topb": budget-triggered. The budget holds `refine_budget` tokens
        # at the refined width; while the quantized part is no longer than
        # that nothing is compressed. Past it the coldest tokens by
        # `refine_score` go to the base bits, and a compressed token that
        # heats up again takes the place of the coldest kept one.
        #   age  time since the token was last hot (never hot: oldest first)
        #   ema  attention mass with an exponential decay whose time scale
        #        is `refine_cool` steps; added on the steps the token is hot
        #   mass the same decay on every step's attention, weak or strong
        #        (2026-11-27, chosen on the signal log of MATH500: the decayed
        #        attention of all layers and heads tells a token's strong
        #        reads better than the steps since its last one, AUC 0.70
        #        against 0.64 over the next 1024 steps; the 256 highest by
        #        it leave 18 % of the strong reads outside, the 256 most
        #        recently read 66 %)
        #   pos  the newest positions first: by position, not by reads
        # `refine_total` L > 0: the budget is a total one, the memory of L
        # tokens at the base bits. With K alone refined a kept token takes
        # 3 units of 2 bits (K 4 + V 2) and a base token 2, so nothing is
        # compressed up to 2L/3 tokens and past it 2 (L - t) stay refined.
        # `refine_demote` "discard": a token that lost its place never gets
        # it back, as when its refined copy has been freed ("recover": it
        # comes back as soon as it is hot again)
        # DARTKV_REFINE_PRICE=1 with refine_keep=topb (2026-12-09): the same
        # as refine_keep=price. It was added for callers whose command line
        # could not pass "price": run_bench.py's --oscar-refine-keep choices
        # stopped at topb until 2026-12-10, when the user allowed the change;
        # the groups queued before that still use it. The quota and lam come
        # from their variables either way.
        if refine_keep == "topb" and os.environ.get("DARTKV_REFINE_PRICE", "0") == "1":
            refine_keep = "price"
        self.refine_keep = refine_keep
        self.refine_cool = int(refine_cool)
        self.refine_budget = int(refine_budget)
        self.refine_score = refine_score
        self.refine_total = int(refine_total)
        self.refine_demote = refine_demote
        # DARTKV_REFINE_LAM=<a[/b]> with `refine_keep=price` (2026-12-06, the
        # paper's third draft, section 4.3): the loss ratio of a demotion
        # against an eviction, the one parameter of the unit-price rule. The
        # quota is `refine_evict_cap` C, read as tokens at the base bits: the
        # middle holds at most 2 * (C - sink - recent) units of 2 bits, a
        # kept token costs 3 (K 4 + V 2), a base token 2, an evicted 0.
        # Every step the new token enters kept; past the quota the cheapest
        # of 4->2 (lam * s), 2->0 (s / 2), 4->0 (s / 3) runs until it fits.
        # lam must stay under 1/3: past it a demotion of the coldest kept
        # token costs more than dropping it and the 2-bit tier never fills.
        lam = os.environ.get("DARTKV_REFINE_LAM", "1/6")
        num, _, den = lam.partition("/")
        self.refine_lam = float(num) / float(den or 1)
        if refine_keep == "price" and self.refine_lam <= 0:
            raise ValueError(f"DARTKV_REFINE_LAM={lam}: it has to be positive")
        if refine_keep == "price" and refine_score not in ("ema", "mass"):
            raise ValueError("refine_keep=price ranks by the decayed signal; "
                             f"refine_score={refine_score!r} is not it")
        # DARTKV_REFINE_EMA_ALWAYS=1 (2026-12-06): with a budget of 0 the
        # decayed signal below is only seeded at the prefill and never moves
        # (the update sits inside the `if n_keep:` of the topb branch), so
        # the cap-eviction groups are "prompt kept, generated out first in
        # first out" whatever the signal kind. This switch updates the
        # signal every step even with no kept places, which makes those
        # groups signal-driven; it changes nothing else.
        self.refine_ema_always = os.environ.get("DARTKV_REFINE_EMA_ALWAYS",
                                                "0") == "1"
        # DARTKV_REFINE_FLOOR=N, with `refine_total` (2026-11-26): a floor.
        # Once the budget leaves fewer than N refined places, N stay refined
        # for good, at the end of the budget and past it, as in a fixed pool.
        # Without it every place is gone at t = L and what is left is the
        # base layout. The floor costs at most N tokens' K at 2 extra bits,
        # on top of the budget. 0: off
        self.refine_floor = int(os.environ.get("DARTKV_REFINE_FLOOR", "0"))
        # `refine_evict` R > 0, or DARTKV_REFINE_EVICT=R (2026-11-26): a third
        # tier at 0 bits. A middle token not read for R steps loses its K and
        # V for good: it is masked out of every later attention and never
        # takes a refined place. A token that was never read counts as read
        # when it entered the cache, so the never-read part of a long prompt
        # goes R steps after the prefill. Under a total budget the evicted
        # tokens give their memory back (the budget counts what is left).
        # Sink, recent window and protected positions are never evicted
        self.refine_evict = int(os.environ.get("DARTKV_REFINE_EVICT", "")
                                or refine_evict or 0)
        # `refine_evict_prefill` W > 0, or DARTKV_REFINE_EVICT_PREFILL=W (with
        # `refine_evict`): the eviction also acts once before the first decode
        # step. The attention of the last W positions of the prompt over every
        # position, read as in the decode log, names what the prompt reads;
        # the rest of the middle is evicted at once. For tasks whose answer
        # comes in the first generated tokens, eviction during decoding alone
        # comes too late (RULER-NIAH: the answer starts at the third token)
        self.refine_evict_prefill = int(os.environ.get("DARTKV_REFINE_EVICT_PREFILL", "")
                                        or refine_evict_prefill or 0)
        self._prefill_hot_share = None     # read at prefill, share of the middle
        # `refine_evict_pos` W > 0, or DARTKV_REFINE_EVICT_POS=W: the control
        # that does not look at reads. A sliding window: a middle token older
        # than the newest W of them is evicted, read or not, from the end of
        # the prefill on. Same eviction machinery, no read record
        self.refine_evict_pos = int(os.environ.get("DARTKV_REFINE_EVICT_POS", "")
                                    or refine_evict_pos or 0)
        # `refine_evict_cap` C > 0, or DARTKV_REFINE_EVICT_CAP=C: a hard cap,
        # the memory of C tokens. Past it the least recently read middle
        # tokens are evicted, however long they have been quiet (2026-11-26,
        # the user's proposal: past the budget evict by reads). With
        # `refine_total` L and a floor N, C = L - N/2 keeps N places at K@4
        # inside 2L units
        self.refine_evict_cap = int(os.environ.get("DARTKV_REFINE_EVICT_CAP", "")
                                    or refine_evict_cap or 0)
        # DARTKV_REFINE_EVICT_SPAN=s (with a cap, 2026-11-27): every token the
        # signal keeps brings its s neighbours on both sides. On a long input
        # the attention of the question finds the key of a fact but not the
        # tokens that carry its value (RULER-NIAH with uuid values: the first
        # groups of the uuid came out right, the rest was gone); a span keeps
        # the value with the key. The seeds are the cap / (2s + 1) highest.
        # 0: the cap alone
        self.refine_evict_span = int(os.environ.get("DARTKV_REFINE_EVICT_SPAN", "0"))
        # DARTKV_REFINE_EVICT_RULE (2026-11-27): what ranks the middle tokens
        # when the cap evicts, so that the read signal can be set against the
        # rules of the published methods under the same cap and the same span.
        #   signal (the default): the decayed attention of `refine_score` mass,
        #           seeded at the prefill and re-ranked at every step
        #   snapkv: SnapKV's rule. The attention that the last positions of the
        #           prompt gave each token, frozen at the prefill; what is
        #           generated afterwards always outranks the prompt, the newer
        #           first. Nothing is re-ranked while decoding
        #   h2o:    H2O's rule. The attention a token has received over every
        #           step, summed without decay (seeded with the prefill read);
        #           and a fixed share of the cap goes to the newest tokens
        #           whatever they received (DARTKV_REFINE_H2O_RECENT, 0.2)
        self.refine_evict_rule = os.environ.get("DARTKV_REFINE_EVICT_RULE", "signal")
        if self.refine_evict_rule not in ("signal", "snapkv", "h2o"):
            raise ValueError(f"DARTKV_REFINE_EVICT_RULE={self.refine_evict_rule!r}: "
                             "signal, snapkv or h2o")
        self.refine_h2o_recent = float(os.environ.get("DARTKV_REFINE_H2O_RECENT", "0.2"))
        # DARTKV_REFINE_COOL=<steps> (2026-11-29 22:40): the time scale of the
        # decayed signal, set from the environment. The ablation of the signal's
        # time scale (64 / 256 / 1024) runs the same groups with one prefix
        # more in their names (`queue_ladder.sh`, dc<N>_), instead of another
        # command line
        if os.environ.get("DARTKV_REFINE_COOL"):
            self.refine_cool = int(os.environ["DARTKV_REFINE_COOL"])
        self.refine_decay = math.exp(-1.0 / max(self.refine_cool, 1))
        self._ema = None            # float [cap], decayed attention mass
        # DARTKV_REFINE_SIGNAL_KIND (2026-11-29 23:05): what the decayed signal
        # sums, for the ablation of the signal (the user's direction of 22:30:
        # the same cap, the same retention and the same items, only the signal
        # changes). Relative to the uniform attention 1 / t, as the mass lift
        # is, at the prefill and at every step:
        #   mass   every layer's and head's attention, averaged: the signal so far
        #   hmax   per layer the highest attention any head gives, averaged over
        #          the layers: a token read hard by one head is not diluted by
        #          the heads that do not read it (the evidence table, row 10).
        #          Ranks within each head would be the exact form; sorting
        #          every head's 32k tokens every layer every step is too slow
        #   vdev   per layer and head the attention times the distance of the
        #          token's value from the head's output, averaged over the
        #          layers and heads: removing the token moves the head's output
        #          by exactly that, so it stands for what the removal changes
        #   knorm  the norm of the token's key, averaged over the heads and the
        #          layers: no attention in it, the same at every step
        # The read log, the hot set, the dumps and the signal log keep the
        # mass lift; only the decayed signal that ranks and evicts changes
        self.refine_signal_kind = os.environ.get("DARTKV_REFINE_SIGNAL_KIND", "mass")
        if self.refine_signal_kind not in _SIGNAL_KINDS:
            raise ValueError(f"DARTKV_REFINE_SIGNAL_KIND={self.refine_signal_kind!r}: "
                             + ", ".join(_SIGNAL_KINDS))
        self._sacc = None       # float [cap], the signal of one step's layers (kind != mass)
        # DARTKV_REFINE_READ_MIN_DIST=<tokens>, DARTKV_REFINE_READ_MAX_DIST=<tokens>
        # (2026-11-30 21:50): the ablation of the read distance. The decayed
        # signal counts only what a query reads at least (MIN) / at most (MAX)
        # that many tokens away, the query's position minus the token's; the
        # other reads add nothing, at the prefill and at every step. Unset or
        # 0: every read counts, the signal so far. The user asked on 11-30
        # whether the signal could bring in the RoPE distance: 16 (without
        # what neighbouring tokens give each other), 256 (far reads only) and
        # "at most 256" (the control, meant to fall back to a window) run
        # against the signal so far. The pooled attention only; the read log,
        # the hot set, the published rules and the dumps keep every read
        self.refine_read_min_dist = int(os.environ.get("DARTKV_REFINE_READ_MIN_DIST", "0") or 0)
        self.refine_read_max_dist = int(os.environ.get("DARTKV_REFINE_READ_MAX_DIST", "0") or 0)
        if self.refine_read_min_dist < 0 or self.refine_read_max_dist < 0:
            raise ValueError("DARTKV_REFINE_READ_MIN_DIST and DARTKV_REFINE_READ_MAX_DIST "
                             "are distances in tokens, 0 or more")
        if (self.refine_read_min_dist or self.refine_read_max_dist) \
                and self.refine_signal_kind != "mass":
            raise ValueError("DARTKV_REFINE_READ_MIN_DIST / MAX_DIST filter the pooled "
                             "attention: not with DARTKV_REFINE_SIGNAL_KIND="
                             f"{self.refine_signal_kind!r}")
        self._accd = None      # float [cap], the prefill's read at the chosen distances
        self._rule = None           # float [cap], the score of `refine_evict_rule`
        self._rule_prompt = 0       # length of the prompt at the prefill
        # dataset oracle (upper bound of "pick the right tokens once"): the
        # K of positions fixed before the run comes from the refined copy.
        # The caller names them with set_protect(); "target"/"all" is what
        # the task is asked to name (RULER: the needle holding the answer,
        # or every needle)
        self.refine_protect = refine_protect
        self._fixed = None          # long [n], absolute positions
        self._fixed_mask = None     # bool [cap], the same as a mask
        self._keep_state = None      # bool [cap], positions served from the
        #                           refined copy; updated when a step's hot
        #                           set is logged, the same for every layer
        self._hot_step = None        # bool [t], hot set of the latest logged step
        self._hot_seq = 0            # serial number of that hot set
        self._first_hot = None       # hot set of the first decode step
        self._hot_idx = -1           # decode step it belongs to
        self._last_hot = None        # int32 [cap], step a token was last hot
        self._demoted = None         # bool [cap], dropped for good ("drop")
        self._price_hi = 0           # int, the mid window's high-water mark (`price`)
        self._pr = None              # the prompt's middle under `price`, counted only
        self._keep_peak = None       # most tokens kept in one layer at once
        self._keep_ver = 0           # bumped whenever the kept set may have moved
        self._kept_idx = None        # long, positions of the middle that are kept
        self._kept_idx_ver = -1      # the version it was taken at
        # activation timeline (DARTKV_REFINE_TIMELINE=1): token, step and
        # lift of every activation, saved with the counters; the past of
        # each token, for asking what tells whether it will be back
        self.timeline = bool(os.environ.get("DARTKV_REFINE_TIMELINE"))
        self._tl_tok: list = []
        self._tl_step: list = []
        self._tl_lift: list = []
        # DARTKV_REFINE_HOT=heads (2026-11-26, the user's point that the read
        # signal has to come out of the attention numbers of each head): a
        # token is read when its attention in ANY layer and KV head is at
        # least `refine_hot_lift` times the uniform level of that head, where
        # the default ("pooled") averages over all layers and heads first.
        # The threshold is applied to each head's softmax output, a monotone
        # function of its logits, so it is the same as a rank on the logits.
        # Everything that follows a read (the keep ranking, eviction, the
        # token history) uses this set; `lift` and the counters stay pooled
        self.refine_hot_mode = os.environ.get("DARTKV_REFINE_HOT", "pooled")
        # DARTKV_REFINE_SIGNAL=<every> (2026-11-26, the user's point that the
        # read signal has to be a function of attention outcomes combined with
        # distance): with the lite log, a snapshot for every token every
        # <every> steps, saved with the counters as d["signal"] (steps [n],
        # names, feat [n, 12, t]): when the token entered, how often and when
        # it was last read, the attention it got summed and decayed over 64,
        # 256 and 1024 steps, the same for its largest attention logit of
        # each step (over the layers and heads), and how many of the heads
        # had it in their top 64. To choose the signal offline
        self.signal_every = int(os.environ.get("DARTKV_REFINE_SIGNAL", "0"))
        # DARTKV_PROFILE=1 (2026-11-27): CPU time per decode step spent in the
        # attention wrapper and in the keep / eviction bookkeeping, reported by
        # stats() as refine.profile (ms per step): where the read path is slow
        self.profile = bool(os.environ.get("DARTKV_PROFILE"))
        self._prof = {"attn": 0.0, "keep": 0.0, "cache": 0.0, "calls": 0, "steps": 0}
        # DARTKV_REFINE_READLOG=0 (2026-11-27): leaves out the per-layer,
        # per-head reading log, the part of `_record` after the token-level
        # hot set. It is diagnostic only: what is evicted and what keeps a
        # refined copy is decided by the token-level log, which still runs
        self.read_log = os.environ.get("DARTKV_REFINE_READLOG", "1").lower() \
            not in ("0", "off", "false", "no")
        # DARTKV_REFINE_EVICT_FILL (2026-11-27; 0 since 18:50, the default):
        # at the prefill a span keeps the seed neighbourhoods only; the cap
        # is a ceiling, not a quota. That is what the runs before the 15:46
        # fix did. Filling the cap (=1) kept the tokens of the prompt that
        # look most like what was read, and left no room before the cap: from
        # the first generated token on, one more token went every step, the
        # lowest by the signal outside the neighbourhoods. On the thinking
        # model the characters of a uuid are not attended to themselves (only
        # their V is used) and live on their neighbours; once the words of
        # the question had become seeds they fell outside, and were dropped
        # one by one: single_3 7/17 with the cap filled, 8/12 left as it was
        # (20/20 with the needle sentence protected: the span is what leaves
        # characters out). On Llama the unfilled cap is the 236/240
        self.refine_evict_fill = os.environ.get("DARTKV_REFINE_EVICT_FILL", "0").lower() \
            not in ("0", "off", "false", "no")
        # DARTKV_REFINE_EVICT_SEEDS=N (2026-11-27 21:00): a fixed number of
        # seeds under a span, instead of the cap divided by the span's width
        self.refine_evict_seeds = int(os.environ.get("DARTKV_REFINE_EVICT_SEEDS", "0") or 0)
        # DARTKV_REFINE_EVICT_SEED_GAP=G (2026-11-27 21:50): seeds are taken
        # apart from each other, nothing within G of a seed already taken
        self.refine_evict_seed_gap = int(os.environ.get("DARTKV_REFINE_EVICT_SEED_GAP", "0") or 0)
        # DARTKV_REFINE_EVICT_CHUNK=B (2026-11-28 18:10): whole blocks of B
        # tokens go and stay gone, as a cache that stores pages does (the
        # user's direction: explore cutting whole blocks before anything
        # finer). The blocks inside the middle are ranked by the signal they
        # hold, the sum over their tokens; the lowest go until the cap holds,
        # and no block is cut. No seeds, no neighbourhoods: the block is the
        # unit (`_evict_blocks`). B has to divide the sink and the recent
        # window, so that those are whole blocks too. 0 (the default): tokens
        # go one by one as before
        self.refine_evict_chunk = int(os.environ.get("DARTKV_REFINE_EVICT_CHUNK", "0") or 0)
        if self.refine_evict_chunk and (self.n_sink % self.refine_evict_chunk
                                        or self.n_recent % self.refine_evict_chunk):
            raise ValueError(f"DARTKV_REFINE_EVICT_CHUNK={self.refine_evict_chunk}: it has to divide "
                             f"the sink ({self.n_sink}) and the recent window ({self.n_recent})")
        # DARTKV_REFINE_EVICT_CHUNK_SCORE=max (2026-11-29 03:45): a block is
        # ranked by its hottest live token, not by the sum over the block.
        # The sum favours blocks full of lukewarm tokens. On RULER's fwe the
        # commonest word is two fifths of all words, every block holds some,
        # and the kept blocks come out a near-uniform sample of the list (the
        # answer's words 68% of it, their share of the text) where seeds with
        # neighbourhoods keep 77% and score 74 against 66 (100 items). And a
        # block that holds half of a 7-token number loses to a block that
        # holds a whole sentence (multi-value, blocks of 64: 6/10). sum, the
        # default: as before
        self.refine_evict_chunk_score = os.environ.get("DARTKV_REFINE_EVICT_CHUNK_SCORE", "sum")
        if self.refine_evict_chunk_score not in ("sum", "max"):
            raise ValueError(f"DARTKV_REFINE_EVICT_CHUNK_SCORE={self.refine_evict_chunk_score!r}: sum or max")
        # DARTKV_REFINE_EVICT_SENTENCE=1 (2026-11-27 22:30): whole prompt
        # sentences instead of seeds with neighbourhoods (see
        # `_evict_by_sentence`); the bench tells which tokens end a sentence
        self.refine_evict_sentence = os.environ.get(
            "DARTKV_REFINE_EVICT_SENTENCE", "0").lower() in ("1", "on", "true", "yes")
        self._sent_ends = None
        self._sent_ids = None
        # DARTKV_REFINE_EVICT_GEN_FIRST=1 (2026-11-28 21:40): under the cap the
        # tokens the model generated go before those of the prompt. Ranked by
        # the signal, what a thinking model wrote is the most read of all, and
        # once it writes past the cap its own words push the prompt out: on
        # Qwen3-4B-Thinking, NIAH, cap 2048 with 56 seeds, the two items it
        # thought longest (1631 and 4096 tokens) were its two wrong ones, and
        # at their end 71% of the middle was its own text and the answer's
        # line was gone (`_gen_first`). What the prompt holds cannot be had
        # again; what it reasoned it can write again. Each group still goes
        # by its own signal, the lowest first, and the seeds of a span are
        # taken from the prompt only. The signal rule only
        self.refine_evict_gen_first = os.environ.get(
            "DARTKV_REFINE_EVICT_GEN_FIRST", "0").lower() in ("1", "on", "true", "yes")
        if self.refine_evict_gen_first and self.refine_evict_rule != "signal":
            raise ValueError("DARTKV_REFINE_EVICT_GEN_FIRST=1 goes with "
                             "DARTKV_REFINE_EVICT_RULE=signal only")
        # DARTKV_REFINE_EVICT_GEN_RECENT=N (2026-11-29 15:25): with gen-first,
        # a window of N for what the model generated. The cache's own recent
        # window is all the model keeps of its words once the cap is full of
        # the prompt: on Qwen3-4B-Thinking, RULER's five other tasks, cap
        # 4096, it read the documents one by one and, its earlier scan gone,
        # began again (qa_1 3003), or fell to copying the passage (fwe 2004).
        # The latest N generated tokens are never evicted and the prompt's
        # quota is the cap less them: over the first N generated tokens the
        # prompt part shrinks from cap - sink - window to cap - sink - N.
        # After that each new token costs the oldest generated token outside
        # the window, never one of the prompt. Gen-first and the signal rule
        self.refine_evict_gen_recent = int(os.environ.get("DARTKV_REFINE_EVICT_GEN_RECENT", "0") or 0)
        if self.refine_evict_gen_recent and (not self.refine_evict_gen_first
                                             or self.refine_evict_gen_recent < self.n_recent):
            raise ValueError("DARTKV_REFINE_EVICT_GEN_RECENT goes with "
                             "DARTKV_REFINE_EVICT_GEN_FIRST=1 and is at least "
                             f"the recent window ({self.n_recent})")
        self._prefill_lift = None      # what the end of the prefill read, for the dump
        self._prefill_lift_t = 0
        self._prefill_sig = None       # with another signal kind, its own prefill values (the dump)
        self._gaps = None         # _GAPS on the cache's device, made once
        self._age_bin = None      # age bin of every position, for one context length
        self._age_bin_t = -1
        self._sig = None
        self._sig_t = 0
        self._sig_snaps: list = []
        self._sig_steps: list = []
        self._hany = None      # per token, read by some head of this step so far
        self._acc = None       # per-token attention mass summed over the
        self._tok = None       # layers of the step; token-level hot history
        self._mid_ref: dict[int, tuple] = {}
        self._evicted = None       # bool [cap], K and V gone for good
        self._born = None          # int32 [cap], step at which a token entered
        self._t_seen = 0           # positions whose entry step is known
        self._t_prompt = 0         # length of the prompt; from it on the model's own tokens
        self._ev_ver = 0           # bumped whenever a token is evicted
        self._ev_mask = None       # bool [1,1,1,t] of one (t, version); None while nothing is evicted
        self._ev_mask_ver = -1
        self._res_sum = 0.0        # resident share of the context, summed per step
        self._res_n = 0            # (2026-11-27: summed on the GPU, read once)
        self._n_evict = 0          # positions evicted so far, kept as a count
        self._mask_bad = False     # the step's attention mask carries padding
        self._mid_ref_dense: dict[int, torch.Tensor] = {}   # batched mode
        self._kept_idx_nmid = -1
        self._rec: dict[int, dict] = {}
        self._qbuf: dict[int, list] = {}
        self._calls = 0            # SDPA calls since init; layer = calls % L
        self._steps = 0            # decode steps seen
        self._broken = False
        self._warned = False

    # -- storage ------------------------------------------------------------
    def init_run(self, ctx):
        super().init_run(ctx)
        self._qbuf = {l: [] for l in range(ctx.num_layers)}

    def _seal(self, l: int, ok, ov):
        super()._seal(l, ok, ov)
        if not (self.refine_apply or self.refine_keep != "off"
                or self.refine_protect != "none"):
            return
        # the refined K, packed the way a system would store it: the
        # quantized values, scales and zeros of `_q` at `refine_bits` in
        # the rotated frame, unpacked only for the tokens served from it
        # (a dense copy of the middle cost 2 GB more at 32k on Llama-8B and
        # ran out of memory, 2026-11-24)
        parts = [self._pack(ok[:, :, i:i + 2048], self.RK[l])
                 for i in range(0, ok.shape[2], 2048)]
        old = self._mid_ref.get(l)
        r = {"kq": torch.cat([x[0] for x in parts], 2),
             "ks": torch.cat([x[1] for x in parts], 2),
             "kz": torch.cat([x[2] for x in parts], 2),
             "n": self._n_per_group,      # quantized values in a group
             "v": None}
        if old is not None:
            for name in ("kq", "ks", "kz"):
                r[name] = torch.cat([old[name], r[name]], 2)
            r["v"] = old["v"]
        if self.refine_scope == "kv":
            # the refined V of the span: read-side refinement swaps it in at
            # the attention (`refine_apply`), and since 2026-11-27 the cache
            # serves it for the kept tokens without that path too
            v_new = self._q(ov, self.RV[l], self.v_clip, l, self.refine_bits)
            r["v"] = torch.cat([r["v"] if r["v"] is not None
                                else ov[:, :, :0], v_new], 2)
        self._mid_ref[l] = r
        if self.seal_batch:
            # the refined K dequantized here, once per sealed span, instead
            # of being unpacked again at every layer of every step
            dense = self._q(ok, self.RK[l], self.k_clip, l, self.refine_bits)
            old = self._mid_ref_dense.get(l)
            self._mid_ref_dense[l] = (dense if old is None
                                      else torch.cat([old, dense], dim=2))

    def _pack(self, x, R):
        """`_q` at `refine_bits` without its last step, on one token span:
        (packed values, scale, zero) of the clipped, rotated keys."""
        bits = self.refine_bits
        xf = x.float() @ R
        tau = torch.quantile(xf.abs(), self.k_clip, dim=-1, keepdim=True)
        g = self.G if xf.shape[-1] % self.G == 0 else None
        q, scale, zero = quantize_asym(xf.clamp(-tau, tau), bits, dim=-1,
                                       group_size=g)
        if bits in (1, 2, 4, 8):
            q = pack_int(q, bits)
        else:                       # 3-bit: one value per byte; 16: int32
            q = q.to(torch.uint8 if bits < 8 else torch.int32)
        self._n_per_group = xf.shape[-1] // scale.shape[-2]
        return q, scale, zero

    def _refined_k(self, l: int, idx):
        """Refined K of the middle positions `idx` (None: all of them),
        rotated back into the cache's frame."""
        r = self._mid_ref[l]
        q, scale, zero = r["kq"], r["ks"], r["kz"]
        if idx is not None:
            q, scale, zero = q[:, :, idx], scale[:, :, idx], zero[:, :, idx]
        bits, n = self.refine_bits, r["n"]
        q = unpack_int(q, bits, n) if bits in (1, 2, 4, 8) \
            else q[..., :n].int()
        xf = dequantize_asym(q, scale, zero)
        xf = xf.reshape(q.shape[0], q.shape[1], q.shape[2], -1)
        # as in `_q`: the dequantized values (rounded to the parameter dtype
        # of the phase) are rotated back in fp32 and cast to the cache dtype
        return (xf.float() @ self.RK[l].T).to(self._mid[l][0].dtype)

    # -- attention wrapper --------------------------------------------------
    def attach(self, model):
        """Arm the SDPA wrapper (CompressedCache calls this once per run)."""
        cls = type(self)
        cls._ACTIVE = weakref.ref(self)
        if cls._ORIG_SDPA is not None:
            return
        import torch.nn.functional as Fn
        cls._ORIG_SDPA = Fn.scaled_dot_product_attention

        def wrapped(q, k, *a, **kw):
            m = cls._ACTIVE() if cls._ACTIVE is not None else None
            if m is not None and not m._broken and q.ndim == 4:
                try:
                    out = m._step_attention(q, k, *a, **kw)
                except Exception as e:          # never break generation
                    m._broken = True
                    if not m._warned:
                        m._warned = True
                        print(f"  [oscar_refine] switched off after "
                              f"{type(e).__name__}: {e}", flush=True)
                    out = None
                if out is not None:
                    return out
            return cls._ORIG_SDPA(q, k, *a, **kw)

        Fn.scaled_dot_product_attention = wrapped
        torch.nn.functional.scaled_dot_product_attention = wrapped

    def detach(self):
        type(self)._ACTIVE = None

    def _evict_hide(self, t: int, dev):
        """bool [1, 1, 1, t], True on evicted positions; None while nothing
        is. Rebuilt when the context grows or another token is evicted, so
        every layer of a step sees the same mask."""
        ev = self._evicted
        if ev is None or self._ev_ver == 0:
            return None
        m, ver = self._ev_mask, self._ev_mask_ver
        if m is None or m.shape[-1] != t or ver != self._ev_ver:
            m = torch.zeros(1, 1, 1, t, dtype=torch.bool, device=dev)
            n = min(t, ev.numel())
            m[0, 0, 0, :n] = ev[:n].to(dev)
            self._ev_mask, self._ev_mask_ver = m, self._ev_ver
        return m

    def _prefill_read(self, l: int, q, k, scale, v=None):
        """Who the end of the prompt reads while the prompt is read in: the
        attention of its last `refine_evict_prefill` positions over every
        position, put together over the layers as the decode log does. The
        last layer evicts the middle that was not read, so the first decode
        step attends to what is left."""
        b, h_q, T, d = q.shape
        h_kv = k.shape[1]
        g = h_q // h_kv
        W = min(self.refine_evict_prefill, T)
        dev = q.device
        if self._acc is None or self._acc.numel() < T:
            cap = max(1024, 1 << (T - 1).bit_length())
            new = torch.zeros(cap, device=dev)
            if self._acc is not None:
                new[:self._acc.numel()] = self._acc
            self._acc = new
        scale = d ** -0.5 if scale is None else scale
        qe = q.view(b, h_kv, g, T, d)[:, :, :, -W:]            # every query head of the last W
        # [b,hkv,g,W,d] @ [b,hkv,1,d,T]: the key head is shared by its g query heads
        a = torch.softmax((qe * scale) @ k[:, :, None].transpose(-1, -2), dim=-1)   # [b,hkv,g,W,T]
        self._acc[:T] += a.float().mean(dim=(2, 3))[0].sum(0)           # [T], over the heads
        if self.refine_read_min_dist or self.refine_read_max_dist:
            # the same read, only what the last W positions read at the
            # chosen distances (DARTKV_REFINE_READ_MIN_DIST / MAX_DIST)
            if self._accd is None or self._accd.numel() < T:
                cap_d = max(1024, 1 << (T - 1).bit_length())
                new = torch.zeros(cap_d, device=dev)
                if self._accd is not None:
                    new[:self._accd.numel()] = self._accd
                self._accd = new
            dist = (T - W + torch.arange(W, device=dev))[:, None] \
                - torch.arange(T, device=dev)[None, :]                   # [W, T]: query minus token
            keep_read = dist >= self.refine_read_min_dist
            if self.refine_read_max_dist:
                keep_read &= dist <= self.refine_read_max_dist
            # over the query heads, summed over the KV heads, averaged over
            # the W positions: a query outside the distances reads nothing
            self._accd[:T] += (a.float().mean(dim=2)[0] * keep_read).sum(dim=(0, 1)) / W
        if self.refine_signal_kind != "mass":
            self._kind_add(self._kind_value(a, v, k, T), T, a.device)
        if l != self.ctx.num_layers - 1:
            return
        lift = self._acc[:T] * (T / (self.ctx.num_layers * h_kv))
        start = lift                                  # what the signal starts from
        if self._accd is not None:
            start = self._accd[:T] * (T / (self.ctx.num_layers * h_kv))
            self._accd.zero_()
        sig = None
        if self.refine_signal_kind != "mass":
            # the signal's own "lift": the layers' contributions, averaged
            sig = self._sacc[:T] / self.ctx.num_layers
            self._sacc.zero_()
        self._prefill_lift = lift.clone()            # kept for the dump only
        self._prefill_lift_t = T
        self._prefill_sig = None if sig is None else sig.clone()   # kept for the dump only
        self._acc.zero_()
        hot = lift >= self.refine_hot_lift
        lo, hi = self.n_sink, max(T - self.n_recent, self.n_sink)
        self._t_seen = T                         # the prompt entered at step 0
        self._t_prompt = max(self._t_prompt, T)  # from here on comes what the model generates
        self._prefill_hot_share = float(hot[lo:hi].float().mean()) if hi > lo else None
        if self.refine_keep in ("topb", "price") and self.refine_score in ("ema", "mass"):
            # the read signal starts from what the end of the prompt read: the
            # same lift as a decode step's, held for the time scale
            cap = max(1024, 1 << (T - 1).bit_length())
            if self._ema is None or self._ema.numel() < T:
                new_e = torch.zeros(cap, device=dev)
                if self._ema is not None:
                    new_e[:self._ema.numel()] = self._ema
                self._ema = new_e
            self._ema[:T] = (start if sig is None else sig)[:T] * self.refine_cool
        if self.refine_evict_rule != "signal":
            # the published rules start from the same read: SnapKV's score is
            # this one, frozen; H2O's is this one plus every later read
            cap = max(1024, 1 << (T - 1).bit_length())
            if self._rule is None or self._rule.numel() < T:
                new_r = torch.zeros(cap, device=dev)
                if self._rule is not None:
                    new_r[:self._rule.numel()] = self._rule
                self._rule = new_r
            self._rule[:T] = lift[:T] * self.refine_cool
            self._rule_prompt = T
        if self.refine_evict:
            # the quiet rule: what the end of the prompt did not read goes at once
            new = torch.zeros(T, dtype=torch.bool, device=dev)
            new[lo:hi] = ~hot[lo:hi]
            self._evict_now(new)
        if self.refine_evict_pos:
            self._evict_window(T, dev)
        self._evict_cap(T, dev, 0, prefill=True)
        if self.refine_keep == "price":
            # everything the prompt left in the middle enters kept at 4
            # bits; the quota is not enforced until the first decode step
            # (section 4.4: the first demotions come when it fills)
            cap = max(1024, 1 << (T - 1).bit_length())
            if self._keep_state is None or self._keep_state.numel() < T:
                ks = torch.zeros(cap, dtype=torch.bool, device=dev)
                if self._keep_state is not None:
                    ks[:self._keep_state.numel()] = self._keep_state
                self._keep_state = ks
            self._keep_state[lo:hi] = True
            self._price_hi = hi

    def _evict_alloc(self, t: int, dev):
        """The eviction state (evicted, entry step), grown to hold `t`."""
        if self._evicted is None or self._evicted.numel() < t:
            cap = max(1024, 1 << (t - 1).bit_length())
            ev = torch.full((cap,), False, dtype=torch.bool, device=dev)
            born = torch.zeros(cap, dtype=torch.int32, device=dev)
            if self._evicted is not None:
                ev[:self._evicted.numel()] = self._evicted
                born[:self._born.numel()] = self._born
            self._evicted, self._born = ev, born

    def _evict_cap(self, t: int, dev, step, prefill: bool = False):
        """The hard cap (`refine_evict_cap`): past it the lowest-ranked middle
        tokens are evicted. With `refine_keep=price` this cap is the quota of
        the unit-price rule instead (2-bit token equivalents), enforced in
        `_update_keep_impl`; nothing is evicted here. Otherwise they go as
        before. They are ranked by the read signal when the keep ladder
        keeps one (`refine_score` ema or mass: the decayed attention, lowest
        first), otherwise by the steps since their last read. With
        `refine_evict_gen_first` the tokens the model generated rank below
        every token of the prompt (`_gen_first`). With a window for the
        generated tokens (`refine_evict_gen_recent`) that window is as wide
        as what is generated so far, up to N, and nothing in it goes."""
        if self.refine_keep == "price":
            return
        if not self.refine_evict_cap:
            return
        self._evict_alloc(t, dev)
        ev = self._evicted
        lo, hi = self.n_sink, max(t - self.n_recent, self.n_sink)
        if self.refine_evict_gen_recent and self._t_prompt:
            n_gen = max(t - self._t_prompt, 0)
            hi = max(t - max(self.n_recent, min(self.refine_evict_gen_recent, n_gen)), self.n_sink)
        # how many are gone is kept as a count (`_evict_now`): fetching it
        # made the CPU wait for the GPU twice a step (2026-11-27). Every
        # evicted position lies in [lo, hi), so live = (hi - lo) - evicted
        n_ev = min(t - self._n_evict - self.refine_evict_cap,
                   (hi - lo) - self._n_evict)
        if n_ev <= 0:
            return
        live = torch.zeros(t, dtype=torch.bool, device=dev)
        live[lo:hi] = ~ev[lo:hi]
        e = self._ema
        if (self.refine_evict_chunk and self.refine_evict_rule == "signal"
                and self.refine_keep == "topb" and self.refine_score in ("ema", "mass")
                and e is not None and e.numel() >= t):
            # whole blocks by the signal (DARTKV_REFINE_EVICT_CHUNK): no
            # seeds, no neighbourhoods, no rule; the rest of this function
            # is the token-by-token path
            self._evict_now(self._evict_blocks(t, dev, lo, hi, n_ev, live, e))
            return
        rule, r = self.refine_evict_rule, self._rule
        gen = self._gen_first(torch.arange(t, device=dev))   # None, or the generated tokens
        ks_seed = None                             # with a span: seeds by the rule's own score
        if rule != "signal" and r is not None and r.numel() >= t:
            ks = r[:t].clone()                     # the rule's score, highest first
            ks_seed = ks.clone()
            first = torch.zeros(t, device=dev, dtype=ks.dtype)
            if rule == "snapkv":
                # what came after the prompt always outranks it, the newer first
                first[self._rule_prompt:] = 2e30
                ks[self._rule_prompt:] += torch.arange(
                    self._rule_prompt, t, device=dev, dtype=ks.dtype)
            else:
                # H2O: a share of the cap is the newest tokens's whatever they got
                idx = live.nonzero(as_tuple=True)[0]
                n_rec = min(int(self.refine_h2o_recent * self.refine_evict_cap),
                            int(idx.numel()))
                if n_rec:
                    first[idx[-n_rec:]] = 2e30
                    ks[idx[-n_rec:]] += torch.arange(n_rec, device=dev, dtype=ks.dtype)
            # (2026-11-27, fixed the same day: these tokens used to outrank
            # everything in the score the seeds are taken from as well, so with
            # a span every seed fell on the newest tokens and the needle
            # sentences got no neighbourhood. They rank first when it is
            # decided what stays; the seeds are the rule's own highest)
            ks += first
            if ks_seed is not None:
                ks_seed += torch.where(first > 0, torch.full_like(ks, -1e30),
                                       torch.zeros_like(ks))
        elif (self.refine_keep == "topb" and self.refine_score in ("ema", "mass")
                and e is not None and e.numel() >= t):
            ks = e[:t].clone()                    # the most attention first
        else:
            if self._tok is None:
                return
            last = self._tok["last"][:t]
            ks = -(step - torch.where(last >= 0, last, self._born[:t])).to(torch.float32)   # the most recently read first
        ks[~live] = -float("inf")                # never the sink, the window, the gone
        n_keep = int(live.sum()) - n_ev
        if self.refine_evict_sentence and self._sent_ends:
            # whole sentences instead of seeds and neighbourhoods. What goes
            # is whole sentences, so it may be more than n_ev; it is counted,
            # and nothing goes again until the cap is really reached
            self._evict_now(self._evict_by_sentence(live, ks, n_keep, t, dev))
            return
        span = self.refine_evict_span
        new = torch.zeros(t, dtype=torch.bool, device=dev)
        count = None                           # with a span only the GPU knows how many go
        if span > 0 and n_keep > 0:
            # The cap / (2s + 1) highest and their s neighbours on both sides
            # rank first, each by its own signal; every other live token
            # follows by its signal; the n_keep highest of them all stay and
            # exactly n_ev go. (Fixed 2026-11-27: this branch used to evict
            # every live token outside the neighbourhoods, however few the
            # cap asked for. At the prefill that only left the cap unfilled;
            # on a long generation, at the first step past the recent window,
            # it threw away the rest of the prefill selection at once, and
            # with it needle sentences the model had not read yet: on the
            # thinking model the recipe kept 1700 tokens after the prefill
            # and 600 after 500 generated tokens, multi-value 1/10.)
            # The seeds: the cap divided by a neighbourhood (as many as fill
            # it when they do not overlap), or a fixed number
            # (DARTKV_REFINE_EVICT_SEEDS). A wide span makes few of them: 56
            # with a span of 15, 19 with 45. On the thinking model that was
            # enough for every NIAH subtask but multi-value, where four
            # needle sentences a few thousand tokens apart share one key and
            # all four have to stay: once the model had read one of them its
            # 22 tokens took every seed, the other three fell outside the
            # neighbourhoods and went, 1/10 (2026-11-27 21:00)
            n_seed = self.refine_evict_seeds or max(1, -(-n_keep // (2 * span + 1)))
            scored = ks_seed if ks_seed is not None else ks
            if gen is not None:                    # the seeds come from the prompt
                scored = scored.masked_fill(gen, -float("inf"))
            seed = torch.zeros(t, dtype=torch.bool, device=dev)
            gap = self.refine_evict_seed_gap
            if gap > 0:
                # seeds apart from each other (DARTKV_REFINE_EVICT_SEED_GAP,
                # 2026-11-27 21:50): the highest signal first, then nothing
                # within `gap` of a seed already taken. Taken by rank alone,
                # the tokens of one sentence that is read take a seed each,
                # and a sentence read less gets none. One seed a sentence
                # covers it as well. No sync: argmax and the masked writes
                # stay on the GPU, whatever is left when all is masked goes
                # to position 0, which is in the sink and never live
                work = scored.clone()
                idx = torch.arange(t, device=dev)
                for _ in range(n_seed):
                    i = work.argmax()
                    seed[i] = True
                    work.masked_fill_((idx >= i - gap) & (idx <= i + gap), -float("inf"))
            else:
                seed[scored.topk(n_seed).indices] = True
            # the distance in tokens to the nearest seed. Inside the
            # neighbourhoods the tokens next to a seed rank before the far
            # edge of one, so when the neighbourhoods do not fit under the
            # cap the far edge goes first; they used to tie, and topk's pick
            # among ties is arbitrary. The signal is at most a few times
            # 1e7 (the lift is bounded by the context length), so 1e9
            # separates the two groups in double
            pos = torch.arange(t, device=dev)
            # the nearest seed at or left of each position (the greatest seed
            # position so far), and the nearest one to its right (the least
            # seed position from the end on); none on a side: -1, or t
            left = torch.cummax(torch.where(seed, pos, torch.full_like(pos, -1)), 0).values
            right = torch.flip(torch.cummin(torch.flip(torch.where(seed, pos, torch.full_like(pos, t)), [0]), 0).values, [0])
            far = torch.full_like(pos, t)
            dist = torch.minimum(torch.where(left >= 0, pos - left, far),
                                 torch.where(right < t, right - pos, far))
            near = (dist <= span) & live
            rank = ks.masked_fill(~live, -float("inf")).double() + torch.where(
                near, 1e9 - 1e4 * dist.double(),
                torch.zeros_like(dist, dtype=torch.float64))
            if gen is not None:
                # below every token of the prompt, whatever it read: the
                # near bonus is at most 1e9 and the signal a few times 1e7
                rank = rank - (gen & live).double() * 1e10
            new = live.clone()
            if prefill and not self.refine_evict_fill:
                # the neighbourhoods only, and what goes beyond n_ev is
                # counted (`_evict_now` reads it): nothing goes again until
                # the cap is really reached
                new[near] = False
            else:
                new[rank.topk(n_keep).indices] = False
        else:
            # the n_ev lowest of the live ones (the others sit at -inf and must
            # not be picked as "lowest": they go to +inf here). In double
            # with the switch: the offset is 1e10 and the signals small
            key = ks if gen is None else ks.double() - gen.double() * 1e10
            new[torch.where(live, key, torch.full_like(key, float("inf")))
                .topk(n_ev, largest=False).indices] = True
            new &= live
            count = (None if self._fixed is not None and self._fixed.numel()
                     else n_ev)                  # n_ev live ones, none protected
        self._evict_now(new, count)

    def _evict_blocks(self, t, dev, lo, hi, n_ev, live, e):
        """Whole blocks (`refine_evict_chunk`, 2026-11-28): the blocks that lie
        entirely in [lo, hi) are ranked by the signal their live tokens hold
        (the sum over the block, or with `refine_evict_chunk_score` max the
        hottest of them), and the lowest go, a block at a time, until
        at least `n_ev` tokens are gone: a cap that is over by one token loses
        one block, and nothing more for B - 1 steps. No block is cut, and
        what went never comes back (`_evicted` only grows). The blocks that
        straddle lo or hi stay with the sink and the recent window. With
        `refine_evict_gen_first` the blocks of generated tokens go first, a
        block that holds both being the prompt's."""
        B = self.refine_evict_chunk
        new = torch.zeros(t, dtype=torch.bool, device=dev)
        b0, b1 = lo // B, hi // B                        # the whole blocks: b0 .. b1 - 1
        n_blk = b1 - b0
        if n_ev <= 0 or n_blk <= 0:
            return new
        a = b0 * B
        blk = torch.arange(b0 * B, b1 * B, device=dev) // B - b0
        lv = live[a:b1 * B]
        cnt = torch.zeros(n_blk, dtype=torch.int64, device=dev).index_add_(0, blk, lv.long())
        free = cnt > 0                                    # a block that still holds something
        x = e[a:b1 * B].double() * lv
        if self.refine_evict_chunk_score == "max":
            # the hottest live token of the block (`refine_evict_chunk_score`)
            sig = torch.full((n_blk,), -float("inf"), dtype=torch.float64, device=dev).scatter_reduce_(
                0, blk, torch.where(lv, x, torch.full_like(x, -float("inf"))), reduce="amax")
            sig = torch.where(free, sig, torch.zeros_like(sig))
        else:
            sig = torch.zeros(n_blk, dtype=torch.float64, device=dev).index_add_(0, blk, x)
        gen = self._gen_first(torch.arange(a, b1 * B, B, device=dev))   # by its first token
        if gen is None:
            order = torch.argsort(torch.where(free, sig, torch.full_like(sig, float("inf"))))
        else:
            # the generated blocks first, then the prompt's, each group by the
            # signal it holds. (Fixed 2026-11-29 04:57: the groups used to be
            # sorted as `where(mask, sig, inf)`, which puts every block of the
            # OTHER group into the sort as inf in index order, after this
            # group; at the prefill, with no generated block, that evicted the
            # prompt's blocks in index order instead of by their signal — the
            # run lad_Qt_Rhard_c4096_b32_gf_k_allm_s0 was stopped for it)
            def by_signal(mask):
                ix = mask.nonzero(as_tuple=True)[0]
                return ix[torch.argsort(sig[ix])]
            order = torch.cat([by_signal(free & gen), by_signal(free & ~gen)])
        gone = torch.cumsum(cnt[order], 0)                # tokens gone if all up to here goes
        take = (gone - cnt[order]) < n_ev                 # the lowest blocks until n_ev is reached
        chosen = torch.zeros(n_blk, dtype=torch.bool, device=dev)
        chosen[order[take]] = True
        new[a:b1 * B] = chosen[blk]
        new &= live
        return new

    def _gen_first(self, positions: torch.Tensor):
        """None, or a bool tensor as `positions`: True where
        `refine_evict_gen_first` sends a token (a block, by its first token)
        first under the cap, the generated ones, from the prompt's length on.
        Nothing is generated before the first decode step, so at the prefill
        this is all False and changes nothing."""
        if not (self.refine_evict_gen_first and self._t_prompt):
            return None
        return positions >= self._t_prompt

    def set_sentence_ends(self, ends) -> None:
        """Which tokens of the prompt end a sentence (one bool a prompt
        token; the bench reads it off the tokenizer, 2026-11-27). The tokens
        generated after the prompt are not in it: under
        DARTKV_REFINE_EVICT_SENTENCE they are kept by the signal."""
        self._sent_ends = list(ends) if ends else None
        self._sent_ids = None

    def _sentence_ids(self, t: int, dev):
        """int [t]: the sentence each position is in (the end token sits in
        its own sentence); the tokens past the prompt share one more."""
        n = len(self._sent_ends)
        m = self._sent_ids
        if m is None or m.numel() < t or m.device != dev:
            cap = max(1024, 1 << (t - 1).bit_length())
            e = torch.zeros(cap, dtype=torch.bool)
            e[:n] = torch.tensor(self._sent_ends, dtype=torch.bool)
            e = e.long()
            self._sent_ids = m = (torch.cumsum(e, 0) - e).to(dev)
        return m[:t]

    def _evict_by_sentence(self, live, ks, n_keep: int, t: int, dev):
        """DARTKV_REFINE_EVICT_SENTENCE: the prompt's sentences are ranked by
        the signal summed over their live tokens and kept whole, the best
        first, while they fit under what the cap leaves; the tokens generated
        after the prompt are kept by the signal with what is left. No sync
        here beyond the count `_evict_now` reads.

        Why (2026-11-27): a seed with its neighbourhoods takes 91 tokens, so
        a cap of 1728 holds about 19 places. On the thinking model's
        multi-value items the fourth needle sentence ranked 67-81 by its best
        token and never got a seed. A needle sentence is read weakly all
        along (21 tokens at 2-30), a haystack sentence hard in one token:
        summed over the sentence the needle wins. On the dumps of ten items,
        9 keep all four needle sentences this way and 1 by the best token,
        with the cap unchanged."""
        n = len(self._sent_ends)
        pos = torch.arange(t, device=dev)
        is_prompt = pos < n
        sent = self._sentence_ids(t, dev)
        live_p = live & is_prompt
        zero = torch.zeros(t, device=dev, dtype=torch.float64)
        score = zero.new_zeros(t + 1).index_add_(0, sent, torch.where(live_p, ks.double(), zero))
        n_live = torch.zeros(t + 1, device=dev, dtype=torch.long).index_add_(0, sent, live_p.long())
        score = torch.where(n_live > 0, score, torch.full_like(score, -1.0))
        order = torch.argsort(score, descending=True)        # the best sentence first
        used = torch.cumsum(n_live[order], 0)                # tokens taken so far, whole sentences
        take = (score[order] >= 0) & (used <= n_keep)
        keep_sent = torch.zeros(t + 1, dtype=torch.bool, device=dev).scatter_(0, order, take)
        taken = (used * take).amax()                        # what the sentences took, a tensor
        new = live.clone()
        new[keep_sent[sent] & is_prompt] = False
        gen = live & ~is_prompt
        rank = torch.empty(t, dtype=torch.long, device=dev)
        rank[torch.argsort(torch.where(gen, ks.double(), torch.full_like(zero, -float("inf"))),
                           descending=True)] = pos
        new[gen & (rank < (n_keep - taken).clamp_min(0))] = False
        return new

    def _pr_mark(self, what: str, i: int, t: int):
        """The prompt's middle under the unit-price rule, counted only: the
        rule acted on token `i` at the step where the context is `t` long;
        keep the first such step over all tokens (`any_demote`, `any_drop`)
        and the first among the prompt's own tokens (`demote`, `drop`).
        `what` is "dem" (4 -> 2) or "drop" (4 -> 0 or 2 -> 0)."""
        pr = self._pr
        key = "any_" + what
        if pr[key] is None:
            pr[key] = t
        if self.n_sink <= i < self._t_prompt and pr[what] is None:
            pr[what] = t

    def _pr_counts(self, live4: torch.Tensor, ev: torch.Tensor, lo: int, hi: int):
        """The prompt's middle [lo, min(prompt length, hi)) at a step: how
        many of its tokens hold a 4-bit copy, a 2-bit one, or are gone. None
        while none of the prompt has left the recent window."""
        hp = min(self._t_prompt, hi)
        if hp <= lo:
            return None
        n4 = int(live4[lo:hp].sum())
        gone = int(ev[lo:hp].sum())
        return [n4, hp - lo - n4 - gone, gone]

    def _evict_now(self, new: torch.Tensor, count=None):
        """Evict the positions where `new` [t] is True, protected positions
        excepted. `count`: how many of them are new, when the caller knows;
        otherwise it is read off the GPU (the one wait of a step)."""
        t = new.numel()
        dev = new.device
        self._evict_alloc(t, dev)
        if self._fixed is not None and self._fixed.numel():
            fx = self._fixed.to(dev)
            new[fx[fx < t]] = False              # protected positions stay
        if count is None:
            count = int((new & ~self._evicted[:t]).sum())
        if count:
            self._evicted[:t] |= new
            self._n_evict += count
            self._ev_ver += 1

    def _evict_window(self, t: int, dev):
        """The sliding window (`refine_evict_pos` W): a middle token older
        than the newest W of them is evicted, read or not."""
        hi = max(t - self.n_recent, self.n_sink)
        lo = max(self.n_sink, hi - self.refine_evict_pos)
        if lo <= self.n_sink:
            return
        new = torch.zeros(t, dtype=torch.bool, device=dev)
        new[self.n_sink:lo] = True
        self._evict_now(new)

    def _step_attention(self, q, k, *a, **kw):
        if not self.profile:
            return self._step_attention_impl(q, k, *a, **kw)
        decode = q.ndim == 4 and q.shape[-2] == 1 and q.shape[0] == 1
        t_enter = time.perf_counter()
        try:
            return self._step_attention_impl(q, k, *a, **kw)
        finally:
            if decode:                         # the decode calls only: prefill is its own cost
                self._prof["attn"] += time.perf_counter() - t_enter
                self._prof["calls"] += 1

    def _step_attention_impl(self, q, k, *a, **kw):
        """Log what this decode step reads; refine it when asked to.

        Returns None (the caller then uses plain SDPA) for prefill steps
        and for any real attention mask, where the picture would differ
        from the model's actual attention.
        """
        if self.ctx is None:
            return None
        l = self._calls % self.ctx.num_layers
        decode = q.ndim == 4 and q.shape[-2] == 1 and q.shape[0] == 1
        if l == 0 and decode:
            self._steps += 1
        self._calls += 1
        if not decode:
            if self._steps == 0 and k.ndim == 4 and k.shape[0] == 1:
                # read in before the first decode step, at once or in chunks
                # (k holds what came so far): the prompt's length
                self._t_prompt = max(self._t_prompt, k.shape[2])
            full = (q.ndim == 4 and k.ndim == 4 and q.shape[0] == 1 and k.shape[0] == 1
                    and q.shape[-2] == k.shape[2])          # the prompt read in at once
            reads = self.refine_evict_prefill and (self.refine_evict or self.refine_evict_cap)
            if (full and self.refine_evict_pos and not reads
                    and l == self.ctx.num_layers - 1):
                self._evict_window(q.shape[-2], q.device)   # the window starts full
                self._t_seen = q.shape[-2]
            if reads and full and q.shape[-2] > self.refine_evict_prefill:
                self._prefill_read(l, q, k,
                                   kw.get("scale", a[4] if len(a) > 4 else None),
                                   a[0] if a else kw.get("value"))
            return None
        if l not in self._mid:
            return None
        v = a[0] if a else kw.get("value")
        mask = kw.get("attn_mask", a[1] if len(a) > 1 else None)
        causal = kw.get("is_causal", a[3] if len(a) > 3 else False)
        if l == 0:                 # every layer of a step gets the same mask
            self._mask_bad = mask is not None and bool((mask != 0).any())
        if v is None or v.shape != k.shape or causal or self._mask_bad:
            return None

        b, h_q, _, d = q.shape
        h_kv, t = k.shape[1], k.shape[2]
        g = h_q // h_kv
        self._gqa = g        # score sums over tokens up to g, not 1
        scale = kw.get("scale", a[4] if len(a) > 4 else None)
        scale = d ** -0.5 if scale is None else scale
        # One decode query per head, so fold the query heads that share a
        # KV head into the matrix rows: [b, h_kv, g, d] @ [b, h_kv, d, t]
        # keeps (b, h_kv) as the only batch dimensions. With a separate
        # length-1 axis matmul aligns that axis with h_kv and permutes the
        # heads (found by the unit tests).
        q_g = q.view(b, h_kv, g, d) * scale
        s_b = q_g @ k.transpose(-1, -2)                    # [b,hkv,g,t]
        hide = self._evict_hide(t, s_b.device)             # True where evicted
        if hide is not None:                               # the model does not see them,
            s_b = s_b.float().masked_fill(hide, float("-inf"))     # so the log does not either
        a_b = torch.softmax(s_b.float(), dim=-1)
        score = a_b.amax(dim=2)[0]                         # [h_kv, t]
        if self.refine_signal_kind != "mass":
            # the signal's own layer contribution (`_kind_value`); the mass
            # lift that the log keeps is folded in `_log_token_mass`
            self._kind_add(self._kind_value(a_b, v, k, t), t, a_b.device)
        if self.refine_topk > 0 and (self.read_log or self.refine_apply):
            n_sel = min(self.refine_topk, t)
            idx = score.topk(n_sel, dim=-1).indices        # [h_kv, n_sel]
            self._record(l, idx, score, q[0, :, 0], t)
        else:
            # only the token-level hot set the keep ladder follows (the
            # per-layer log is off, or lite: topk 0). The per-layer log
            # costs about ten synchronisations a layer a step, which halves
            # the decode speed on long generations
            self._log_token_mass(l, score, t, s_b.amax(dim=2)[0])   # [h_kv, t]: the logits

        if not self.refine_apply:
            if hide is not None:
                # The attention over what is left is already there for the log
                # (a_b: softmax in fp32 over the unhidden positions). K and V
                # used to be repeated once per query head and sent through SDPA
                # with the mask, which halved the decode speed on long
                # generations (2026-11-27)
                return (a_b.to(v.dtype) @ v).view(b, h_q, 1, d)
            return None
        r = self._mid_ref.get(l)
        if r is None or r["kq"].shape[2] == 0:
            return None
        n_mid = r["kq"].shape[2]
        mid_k = self._refined_k(l, None)
        # refined K/V of the selected tokens (sink/recent are already BF16)
        n_sink = self._sink[l][0].shape[2]
        in_mid = (idx >= n_sink) & (idx < n_sink + n_mid)
        pos = (idx - n_sink).clamp(0, n_mid - 1)
        at = in_mid[None, :, :, None]
        # gather rather than fancy-index: x[:, :, i] with i [h_kv, n] would
        # put the index dimensions first and give a 5-D tensor
        k_ref = torch.where(at, _take(mid_k, pos), _take(k, idx))   # [b,hkv,n,d]
        v_ref = _take(v, idx) if r["v"] is None else \
            torch.where(at, _take(r["v"], pos), _take(v, idx))
        # swap the selected scores in and re-normalise (paper Eq. 8)
        s_r = q_g @ k_ref.transpose(-1, -2)                # [b,hkv,g,n]
        where = idx[None, :, None, :].expand(b, h_kv, g, n_sel)
        a_mix = torch.softmax(s_b.float().scatter(-1, where, s_r.float()),
                              dim=-1).to(k.dtype)          # [b,hkv,g,t]
        out = (a_mix @ v).view(b, h_q, 1, d)
        if self.refine_scope == "kv":
            a_sel = torch.gather(a_mix, -1, where).float()          # [b,hkv,g,n]
            dv = (v_ref - _take(v, idx)).float()                     # [b,hkv,n,d]
            out = out + (a_sel @ dv).view(b, h_q, 1, d).to(k.dtype)
        return out

    def get_cache(self, layer_idx: int):
        if not self.profile:
            return self._get_cache_impl(layer_idx)
        t_enter = time.perf_counter()
        try:
            return self._get_cache_impl(layer_idx)
        finally:
            self._prof["cache"] += time.perf_counter() - t_enter

    def _get_cache_impl(self, layer_idx: int):
        """Base cache, with the kept tokens' K taken from the refined copy,
        and their V too when the scope is kv (2026-11-27: on the thinking
        model the recipe that kept the needle sentences at K@4 with V@2 went
        on checking them; the K@16 V@2 run did not)."""
        l = layer_idx
        k, v = super().get_cache(l)
        ref = self._mid_ref.get(l)
        if ref is None:
            return k, v
        n_sink = self._sink[l][0].shape[2]
        n_mid = self._mid[l][0].shape[2]
        if n_mid == 0:
            return k, v
        # which positions are kept is found once a step, not once a layer:
        # the kept set only moves in `_update_keep` (it bumps `_keep_ver`),
        # and asking the GPU for it at every layer held the next step's work
        # back (2026-11-27). The same positions as before, the same K
        if self._kept_idx is None or self._kept_idx_ver != self._keep_ver \
                or n_mid != self._kept_idx_nmid:
            kept = None
            if self.refine_protect != "none":
                kept = self._protect_mask(n_sink, n_mid, self._mid[l][0].device)
            keep = self._keep_mask(l, k.shape[2])
            if keep is not None:
                part = keep[n_sink:n_sink + n_mid]
                kept = part if kept is None else kept | part
            self._kept_idx = kept.nonzero().flatten() if kept is not None else kept
            self._kept_idx_ver, self._kept_idx_nmid = self._keep_ver, n_mid
        idx = self._kept_idx
        if idx is None or idx.numel() == 0:
            return k, v
        self._keep_peak = max(self._keep_peak or 0, idx.numel())
        dense = self._mid_ref_dense.get(l) if self.seal_batch else None
        k[:, :, n_sink + idx] = (dense[:, :, idx] if dense is not None
                                 else self._refined_k(l, idx))
        if self.refine_scope == "kv" and ref.get("v") is not None:
            v[:, :, n_sink + idx] = ref["v"][:, :, idx]
        return k, v

    def set_protect(self, positions) -> None:
        """Fix the positions whose K is served from the refined copy.

        Called before the run starts, so the device is not known yet; the
        mask is built on the cache's device the first time it is needed.
        """
        if len(positions):
            self._fixed = torch.tensor(sorted(set(int(i) for i in positions)),
                                       dtype=torch.long)
            self._fixed_mask = None

    def _protect_mask(self, n_sink: int, n_mid: int, dev):
        if self._fixed is None:
            return None
        n = n_sink + n_mid
        m = self._fixed_mask
        if m is None or m.numel() < n or m.device != dev:
            new = torch.zeros(max(1024, n), dtype=torch.bool, device=dev)
            if m is not None and m.device == dev:
                new[:m.numel()] = m
            fixed = self._fixed.to(dev)
            new[fixed[fixed < new.numel()]] = True
            self._fixed_mask = m = new
        return m[n_sink:n]

    # -- write-side ladder ---------------------------------------------------
    def _keep_mask(self, l: int, t: int):
        """Which cached positions serve K from the refined copy.

        The state is brought up to date when a decode step's hot set is
        logged (`_update_keep`), never when the cache is read, so it does
        not depend on how often the cache is read; all layers of the next
        step see the same mask. None before the first decode step.
        """
        return self._keep_state

    def _update_keep(self, hot, lift, step, t, sig=None):
        if not self.profile:
            return self._update_keep_impl(hot, lift, step, t, sig)
        t_enter = time.perf_counter()
        try:
            return self._update_keep_impl(hot, lift, step, t, sig)
        finally:
            self._prof["keep"] += time.perf_counter() - t_enter
            self._prof["steps"] += 1

    def _update_keep_impl(self, hot: torch.Tensor, lift: torch.Tensor,
                          step: int, t: int, sig: torch.Tensor = None):
        """Fold the hot set of decode step `step` into the keep state.

        first: decided once, at the first step. every: once hot, kept for
        good. cool: kept while hot, back to the base bits after
        `refine_cool` quiet steps, served again if hot again. drop: the
        same, but a token quiet for `refine_cool` steps never comes back.
        topb: the `refine_budget` hottest tokens of the quantized part are
        kept, by `refine_score` (see the class comment). `sig` is the
        signal of `refine_signal_kind` when it is not the pooled attention;
        the decayed score sums it, the rest keeps `lift`.
        """
        mode = self.refine_keep
        if mode == "off" and not (self.refine_evict or self.refine_evict_pos
                                  or self.refine_evict_cap):
            return
        self._keep_ver += 1                  # the kept set may move below
        dev, n = hot.device, hot.numel()
        cap = max(1024, 1 << (t - 1).bit_length())

        def grown(old, fill, dtype):
            new = torch.full((cap,), fill, dtype=dtype, device=dev)
            if old is not None:
                new[:old.numel()] = old
            return new
        if self._keep_state is None or self._keep_state.numel() < t:
            self._keep_state = grown(self._keep_state, False, torch.bool)
            if mode in ("cool", "drop", "topb"):
                self._last_hot = grown(self._last_hot, -1, torch.int32)
            if mode == "drop" or mode == "price" \
                    or (mode == "topb" and self.refine_demote == "discard"):
                self._demoted = grown(self._demoted, False, torch.bool)
            if mode in ("topb", "price") and self.refine_score in ("ema", "mass"):
                self._ema = grown(self._ema, 0.0, torch.float32)
        if self.refine_evict or self.refine_evict_pos or self.refine_evict_cap:
            self._evict_alloc(t, dev)
        ev = self._evicted
        if ev is not None:
            self._born[self._t_seen:t] = step if self._t_seen else 0
            self._t_seen = t
            if self.refine_evict_rule != "signal" and self._rule is not None:
                if self._rule.numel() < t:
                    new_r = torch.zeros(cap, device=dev)
                    new_r[:self._rule.numel()] = self._rule
                    self._rule = new_r
                if self.refine_evict_rule == "h2o":
                    self._rule[:n] += lift      # every read counts, none decays
            # eviction comes first, so that nothing picked below goes in the
            # same step
            if self.refine_evict_pos:
                self._evict_window(t, dev)
            if self.refine_evict and self._tok is not None and t > 0:
                # quiet = steps since the last read, or since entry
                lo_, hi_ = self.n_sink, max(t - self.n_recent, self.n_sink)
                last = self._tok["last"][:t]
                quiet = step - torch.where(last >= 0, last, self._born[:t])
                new = torch.zeros(t, dtype=torch.bool, device=dev)
                new[lo_:hi_] = quiet[lo_:hi_] >= self.refine_evict
                self._evict_now(new)
            if mode != "price":              # price enforces the quota itself
                self._evict_cap(t, dev, step)
        keep = self._keep_state
        if mode == "first":
            if step == 0:
                keep[:n] |= hot
        elif mode == "every":
            keep[:n] |= hot                   # once hot, kept for good
        elif mode == "topb":
            last = self._last_hot
            last[:n] = torch.where(hot, step, last[:n])
            # hi is negative while the context is shorter than sink + window
            # (a prompt shorter than the window): arange and the slices below
            # need it at lo. Found 2026-12-09: with DARTKV_REFINE_EMA_ALWAYS=1
            # the first step raised and the run went on with the log switched
            # off (28 of 30 AIME items); with demote=discard the negative slice
            # marked nearly every position as discarded
            lo, hi = self.n_sink, max(t - self.n_recent, self.n_sink)   # the quantized part
            keep.zero_()                     # sink and recent window are raw
            n_keep = min(self.refine_budget, max(hi - lo, 0))
            if self.refine_total:
                # a total budget of L tokens at the base bits (see the class
                # comment); only K is refined. With eviction the tokens that
                # are gone give their memory back
                res = t - int(ev[:t].sum()) if ev is not None else t
                n_keep = min(n_keep, max(2 * (self.refine_total - res), 0))
                if self.refine_floor:            # see the class comment
                    n_keep = max(n_keep, min(self.refine_floor, max(hi - lo, 0)))
            dem = self._demoted
            gone = None                         # never takes a place again:
            if dem is not None:                 # a freed copy, or evicted
                gone = dem[lo:hi]
            if ev is not None:
                gone = ev[lo:hi] if gone is None else gone | ev[lo:hi]
            if n_keep or self.refine_ema_always:
                pos = torch.arange(lo, hi, device=dev)
                add = lift if sig is None else sig
                if self.refine_read_min_dist or self.refine_read_max_dist:
                    add = self._read_at_distance(add, t)
                if self.refine_score == "ema":
                    e = self._ema
                    e[:n] = self.refine_decay * e[:n] + add * hot
                    score = e[lo:hi]
                elif self.refine_score == "mass":
                    e = self._ema
                    e[:n] = self.refine_decay * e[:n] + add   # weak reads count too
                    score = e[lo:hi]
                elif self.refine_score == "pos":
                    score = pos                       # newest first
                else:
                    # by the step the token was last hot, newest first among
                    # those never hot (exact integers: no rounding ties)
                    score = last[lo:hi].long() * (t + 1) + pos
                if gone is not None:
                    low = -float("inf") if score.is_floating_point() \
                        else torch.iinfo(score.dtype).min
                    score = score.masked_fill(gone, low)
                if n_keep:
                    keep[lo + score.topk(n_keep).indices] = True
            if dem is not None:
                # whatever is not served now has lost its refined copy
                dem[lo:hi] |= ~keep[lo:hi]
            if ev is not None:
                keep[lo:hi] &= ~ev[lo:hi]         # all of the middle gone: none
        elif mode == "price":
            # The unit-price rule (the paper's third draft, section 4.3).
            # New tokens enter kept; past the quota the cheapest of the
            # three actions runs until the middle fits again: 4->2 demotes
            # for lam * s and frees 1 unit, 2->0 evicts for s / 2 and frees
            # 2, 4->0 evicts for s / 3 and frees 3. The quota is
            # `refine_evict_cap` C read as tokens at the base bits: 2 *
            # (C - sink - recent) units, a kept token costs 3 (K 4 + V 2),
            # a base token 2. `s` is the decayed signal; `refine_floor`, if
            # set, stops the 4-bit actions once n4 has fallen to it.
            dem = self._demoted
            add = lift if sig is None else sig
            if self.refine_read_min_dist or self.refine_read_max_dist:
                add = self._read_at_distance(add, t)
            e = self._ema
            e[:n] = self.refine_decay * e[:n] + add   # weak reads count too
            # hi is negative while the context is shorter than sink + window
            # (a prompt shorter than the window). It used to be the stop of
            # the slice here, counting from the end: with a seal batch the
            # tokens sealed ahead of the window were served quantized while
            # still inside it (found 2026-12-09 on AIME: the outputs left the
            # all-K@4 reference at 340 to 590 tokens). Until 2026-12-10 it
            # still was the stop of the live middle and of the loop bound
            # below. With a sink under 8 the loop already runs while hi is
            # negative, and on a small quota the middle it made, counting
            # from the end, was over the quota: tokens were dropped three
            # steps before the window overflowed (found on the small model;
            # every run so far has a sink of 64, where the loop starts only
            # once hi is positive, and nothing was dropped). At lo the
            # middle is empty
            lo, hi = self.n_sink, max(t - self.n_recent, self.n_sink)   # the quantized part
            if hi > lo:
                keep[max(lo, min(self._price_hi, hi)):hi] = True   # what just left the window enters kept
            self._price_hi = hi
            keep[:t] &= ~ev[:t]                       # the gone stay gone
            units_cap = 2 * (self.refine_evict_cap - self.n_sink - self.n_recent)
            live_mid = torch.zeros(t, dtype=torch.bool, device=dev)
            inf = float("inf")
            # DARTKV_REFINE_EVICT_SPAN=s with the unit-price rule (2026-12-09):
            # the neighbourhood constraint, the same switch as under a cap.
            # A token is priced by the hottest token within s on both sides,
            # so what is next to a token that is read stays as long as that
            # token does: its neighbourhood goes (one token at a time, ties
            # by position) only after every token s + 1 away from all that
            # is hot. The quota and the three actions are the same. 0: each
            # token by its own signal, the rule as it was
            span = self.refine_evict_span
            pe = e[:t] if span <= 0 else torch.nn.functional.max_pool1d(
                e[:t].view(1, 1, -1), 2 * span + 1, 1, span).view(-1)
            if self._pr is None:
                # The prompt's middle, counted only (2026-12-09): the step of
                # the first demotion and the first drop, over all tokens and
                # among the prompt's tokens, and what its tokens hold at the
                # end and at a few lengths of the context. Nothing here
                # feeds back into the rule.
                self._pr = {"dem": None, "drop": None, "any_dem": None,
                            "any_drop": None, "end": None, "at": {}}
            # DARTKV_REFINE_EVICT_GEN_FIRST=1 with the unit-price rule
            # (2026-12-10): what the prompt holds cannot be had again, so
            # while a generated token of the middle is still there 2 -> 0
            # and 4 -> 0 take generated tokens only; the prompt is demoted
            # like any other and so stays at the base bits, as under the
            # cap, where the generated tokens go before the prompt. Once
            # every generated token is gone the prompt is priced again, so
            # a prompt longer than the quota still fits; so is a middle
            # made of the prompt alone. The reason to ask: on AIME (cap
            # 4,096) the rule had dropped 80% of the prompt's middle by the
            # end of an item, and the groups that keep the prompt answer 5
            # more of the 30 than the window and the SnapKV rule, which
            # drop it
            gen = self._gen_first(torch.arange(t, device=dev))
            for _ in range(2 * (hi - lo) + 16):       # a step adds 3 units; hard stop
                live_mid[lo:hi] = True
                live_mid[:t] &= ~ev[:t]               # refresh: the loop evicts as it goes
                kept = keep[:t] & live_mid
                n4 = int(kept.sum())
                n2 = int(live_mid.sum()) - n4
                if 3 * n4 + 2 * n2 <= units_cap:
                    break
                can4 = self.refine_floor == 0 or n4 > self.refine_floor
                s4 = pe.masked_fill(~kept, inf)
                i4 = int(s4.argmin())
                v4 = float(s4[i4]) if can4 else inf
                s2 = pe.masked_fill(~(live_mid & ~keep[:t]), inf)
                gen_live = gen is not None and bool(live_mid[gen].any())
                if gen_live:
                    s2.masked_fill_(~gen, inf)        # the generated tokens go first
                i2 = int(s2.argmin())
                v2 = float(s2[i2])
                if v4 == inf and v2 == inf:
                    break                             # nothing live left to act on
                p42 = self.refine_lam * v4            # lam < 1/3: demote beats drop
                p40 = v4 / 3.0
                p20 = v2 / 2.0
                if (v4 < inf and p40 <= p20 and p40 <= p42
                        and (not gen_live or bool(gen[i4]))):
                    keep[i4] = False                  # 4 -> 0, 3 units, never back
                    if dem is not None:
                        dem[i4] = True
                    gone = torch.zeros(t, dtype=torch.bool, device=dev)
                    gone[i4] = True
                    self._evict_now(gone)
                    self._pr_mark("drop", i4, t)
                elif v4 < inf and p42 <= p20:
                    keep[i4] = False                  # 4 -> 2, 1 unit
                    if dem is not None:
                        dem[i4] = True
                    self._pr_mark("dem", i4, t)
                else:
                    gone = torch.zeros(t, dtype=torch.bool, device=dev)
                    gone[i2] = True
                    self._evict_now(gone)             # 2 -> 0, 2 units
                    self._pr_mark("drop", i2, t)
            live4 = keep[:t] & ~ev[:t]
            for L in _PR_AT:                          # the prompt's middle at a few lengths
                if t >= L and L not in self._pr["at"]:
                    self._pr["at"][L] = self._pr_counts(live4, ev[:t], lo, hi)
            self._pr["end"] = self._pr_counts(live4, ev[:t], lo, hi)
        elif mode in ("cool", "drop"):
            last = self._last_hot
            last[:n] = torch.where(hot, step, last[:n])
            active = (last[:t] >= 0) & (step - last[:t] < self.refine_cool)
            if mode == "drop":
                self._demoted[:t] |= (last[:t] >= 0) & ~active
                keep[:t] = active & ~self._demoted[:t]
            else:
                keep[:t] = active
            if ev is not None:
                keep[:t] &= ~ev[:t]
        if ev is not None:
            if mode in ("first", "every"):        # the other two fold it in above
                keep[:t] &= ~ev[:t]
            resident = 1.0 - ev[:t].float().sum() / t
            self._res_sum = resident if not torch.is_tensor(self._res_sum) \
                else self._res_sum + resident
            self._res_n += 1

    # -- reading log --------------------------------------------------------
    def _new_rec(self, h_kv: int, cap: int, device) -> dict:
        rec = {name: torch.zeros(h_kv, cap, dtype=torch.int32, device=device)
               for name in _COUNTERS}
        for name in ("first", "last", "first_thr", "last_thr"):
            rec[name].fill_(-1)
        rec["cap"], rec["t"] = cap, 0
        rec["revisit"] = torch.zeros(len(_GAPS), dtype=torch.int64,
                                     device=device)
        for name in ("age_cnt", "age_mass", "age_cnt_thr", "age_mass_thr"):
            dtype = torch.float32 if "mass" in name else torch.int64
            rec[name] = torch.zeros(_N_AGE_BINS, dtype=dtype, device=device)
        # token-level (any KV head) view: whether the token was in the
        # top-k set on the previous step, departures and returns
        rec["prev_any"] = torch.zeros(cap, dtype=torch.bool, device=device)
        rec["mass_sum"] = torch.zeros(h_kv, cap, device=device)   # cumulative
        rec["returns_any"] = torch.zeros(len(_GAPS), dtype=torch.int64,
                                         device=device)
        rec["departures_any"] = torch.zeros((), dtype=torch.int64, device=device)
        # one value a step per series, on the GPU, read when the run is reported
        rec["series"] = {name: torch.zeros(_SER_CAP, device=device) for name in _SERIES}
        rec["n_ser"], rec["ser_cap"] = 0, _SER_CAP
        return rec

    def _gaps_on(self, dev):
        if self._gaps is None or self._gaps.device != dev:
            self._gaps = torch.tensor(_GAPS, device=dev)
        return self._gaps

    def _record(self, l: int, idx, score, q_vec, t: int):
        self._log_token_mass(l, score, t)
        if not self.read_log:
            return
        rec = self._rec.get(l)
        if rec is None or rec["cap"] < t:
            cap = 1024 if rec is None else rec["cap"]
            while cap < t:
                cap *= 2
            new = self._new_rec(score.shape[0], cap, score.device)
            if rec is not None:                         # cache grew past cap
                for name in _COUNTERS:
                    new[name][:, :rec["t"]] = rec[name][:, :rec["t"]]
                new["t"] = rec["t"]
                new["prev_any"][:rec["t"]] = rec["prev_any"][:rec["t"]]
                new["mass_sum"][:, :rec["t"]] = rec["mass_sum"][:, :rec["t"]]
                for name in ("revisit", "age_cnt", "age_mass", "age_cnt_thr",
                             "age_mass_thr", "series", "returns_any",
                             "departures_any", "n_ser", "ser_cap"):
                    new[name] = rec[name]
            rec = new
            self._rec[l] = rec
        if rec["t"] < t:                                # new tokens arrived
            for name in ("first", "last", "first_thr", "last_thr"):
                rec[name][:, rec["t"]:t] = -1
            rec["t"] = t
        step = self._steps - 1
        gaps = self._gaps_on(score.device)

        rec["mass_sum"][:, :t] += score             # cumulative attention mass
        # token-level view (any KV head), taken before `last` moves
        in_any = torch.zeros(rec["cap"], dtype=torch.bool, device=score.device)
        in_any[idx.flatten()] = True
        last_any = rec["last"][:, :t].amax(0)          # [t]
        was_read = last_any >= 0
        gap_any = (step - last_any - 1).clamp_min(0)
        back = in_any[:t] & was_read & (gap_any >= 1)  # left, then returned
        # (2026-11-27: every count of this function was read off the GPU
        # here, with `int(...)` or `float(...)`: twenty-one waits a layer a
        # step, 756 at 36 layers. They were most of a decode step: the main
        # thread ran at 100 % and the GPU idled between the launches. They
        # are summed on the GPU and read when the run is reported)
        g_any = torch.where(back, gap_any, torch.zeros_like(gap_any))
        rec["returns_any"] += (g_any[:, None] >= gaps).sum(0)
        rec["departures_any"] = rec["departures_any"] + \
            (rec["prev_any"][:t] & ~in_any[:t]).sum()
        rec["prev_any"][:t] = in_any[:t]

        # top-k set
        n, first, last = rec["n"], rec["first"], rec["last"]
        prev = last.gather(1, idx)
        seen = prev >= 0
        gap = (step - prev - 1).clamp_min(0)
        rec["revisit"] += ((gap[:, None, :] >= gaps[None, :, None])
                           & seen[:, None, :]).sum(dim=(0, 2))
        was = first.gather(1, idx)
        first.scatter_(1, idx, torch.where(seen, was,
                                           torch.full_like(prev, step)))
        last.scatter_(1, idx, torch.full_like(prev, step))
        n.scatter_add_(1, idx, torch.ones_like(prev))
        mass = score.gather(1, idx)                     # [h_kv, n_sel]
        bins = _age_bins((t - 1) - idx)
        rec["age_cnt"] += torch.bincount(bins.flatten(),
                                         minlength=_N_AGE_BINS)
        rec["age_mass"] += torch.bincount(bins.flatten(),
                                          weights=mass.flatten(),
                                          minlength=_N_AGE_BINS)

        # hot set (attention mass above the threshold), every (head, token)
        # at once: `nonzero` and then `rows.numel()` each waited for the GPU
        hot = score > self.refine_hot_thr                 # [h_kv, t]
        thr = rec["last_thr"][:, :t]
        rec["first_thr"][:, :t] = torch.where(hot & (thr < 0), step,
                                              rec["first_thr"][:, :t])
        thr.copy_(torch.where(hot, step, thr))
        rec["n_thr"][:, :t] += hot
        if self._age_bin_t != t or self._age_bin.device != score.device:
            self._age_bin = _age_bins((t - 1) - torch.arange(t, device=score.device))
            self._age_bin_t = t                          # once a step, not once a layer
        rec["age_cnt_thr"].index_add_(0, self._age_bin, hot.sum(0))
        rec["age_mass_thr"].index_add_(0, self._age_bin, (score * hot).sum(0))

        # per-step concentration and query drift: one row a step, on the GPU
        ser, n_ser = rec["series"], rec["n_ser"]
        if n_ser >= rec["ser_cap"]:
            rec["ser_cap"] = cap = max(_SER_CAP, 2 * n_ser)
            for name in _SERIES:
                new = torch.zeros(cap, device=score.device)
                new[:n_ser] = ser[name]
                ser[name] = new
        ser["cover"][n_ser] = mass.sum(dim=1).mean()
        ser["top10"][n_ser] = score.topk(max(1, t // 10), dim=-1).values.sum(dim=1).mean()
        ser["hot_frac"][n_ser] = hot.float().mean()
        qn = torch.nn.functional.normalize(q_vec.float(), dim=-1)
        buf = self._qbuf[l]
        for lag in _Q_LAGS:
            ser[f"qsim{lag}"][n_ser] = (
                (qn * buf[-lag]).sum(-1).mean() if len(buf) >= lag
                else torch.full((), float("nan"), device=qn.device))
        rec["n_ser"] = n_ser + 1
        buf.append(qn.half())
        if len(buf) > max(_Q_LAGS):
            del buf[0]

    def _log_token_mass(self, l: int, score, t: int, logit=None):
        """Token-level hot set for one layer of the current decode step.

        A token's mean attention mass per (layer, KV head) is compared
        with the uniform level 1/t of the step (lift 1 = uniform). Every
        layer adds into one accumulator and the last layer closes the
        step, updating the token-level history in `self._tok`.

        "In the top-k of any layer and head" spans most of a context
        (32 layers x 8 heads x 256), so how long a token stays hot and
        whether it comes back are read off this set instead.
        """
        dev = score.device
        if self.signal_every and logit is not None:
            self._signal_layer(logit, t)
        if self._acc is None or self._acc.numel() < t:
            cap = max(1024, 1 << (t - 1).bit_length())
            new = torch.zeros(cap, device=dev)
            if self._acc is not None:
                new[:self._acc.numel()] = self._acc
            self._acc = new
        self._acc[:t] += score.sum(0)
        if self.refine_hot_mode == "heads":
            if self._hany is None or self._hany.numel() < t:
                cap = max(1024, 1 << (t - 1).bit_length())
                new = torch.zeros(cap, device=dev)
                if self._hany is not None:
                    new[:self._hany.numel()] = self._hany
                self._hany = new
            self._hany[:t] = torch.maximum(self._hany[:t],
                                           (score * t >= self.refine_hot_lift).any(0).float())
        if l != self.ctx.num_layers - 1:
            return
        lift = self._acc[:t] * (t / (self.ctx.num_layers * score.shape[0]))
        self._acc.zero_()
        sig = None
        if self.refine_signal_kind != "mass":
            # the signal's own "lift", the layers' contributions averaged; the
            # hot set, the counters and the log below stay on the mass lift
            sig = self._sacc[:t] / self.ctx.num_layers
            self._sacc.zero_()

        tk = self._tok
        if tk is None:
            i32 = torch.int32
            self._tok = tk = {
                "cap": 1024, "t": 0,
                "n": torch.zeros(1024, dtype=i32, device=dev),
                "first": torch.full((1024,), -1, dtype=i32, device=dev),
                "last": torch.full((1024,), -1, dtype=i32, device=dev),
                "prev": torch.zeros(1024, dtype=torch.bool, device=dev),
                "returns": torch.zeros(len(_GAPS), dtype=torch.int64,
                                       device=dev),
                "departures": torch.zeros((), dtype=torch.int64, device=dev),
                "_gaps": torch.tensor(_GAPS, device=dev),
                "age_cnt": torch.zeros(_N_AGE_BINS, dtype=torch.int64,
                                       device=dev),
                "age_mass": torch.zeros(_N_AGE_BINS, device=dev),
                "hot_frac": []}
        if tk["cap"] < t:
            cap = max(1024, 1 << (t - 1).bit_length())
            pad = lambda x, fill: torch.nn.functional.pad(  # noqa: E731
                x, (0, cap - x.numel()), value=fill)
            tk["first"], tk["last"] = pad(tk["first"], -1), pad(tk["last"], -1)
            tk["n"], tk["prev"] = pad(tk["n"], 0), pad(tk["prev"], False)
            tk["cap"] = cap
        old_t = tk["t"]
        tk["first"][old_t:t] = -1               # tokens that just arrived
        tk["last"][old_t:t] = -1
        tk["t"] = t

        step = self._steps - 1
        hot = lift >= self.refine_hot_lift
        if self.refine_hot_mode == "heads":
            hot = self._hany[:t].bool()          # read by any layer and head
            self._hany.zero_()        # [t]
        last, first, n = tk["last"][:t], tk["first"][:t], tk["n"][:t]
        was_read = last >= 0
        gap = (step - last - 1).clamp_min(0)
        back = hot & was_read & (gap >= 1)       # left, then came back
        # 2026-11-27: the counts of a step stay on the GPU and are read when
        # the run is reported; fetching each of them made the CPU wait for
        # the GPU about ten times a step, which held the next step's work back
        g_back = torch.where(back, gap, torch.zeros_like(gap))
        tk["returns"] += (g_back[:, None] >= tk["_gaps"]).sum(0)
        tk["departures"] += (tk["prev"][:t] & ~hot).sum()
        tk["prev"][:t] = hot                 # positions beyond t stay False

        first.copy_(torch.where(hot & ~was_read, torch.full_like(first, step), first))
        last.copy_(torch.where(hot, torch.full_like(last, step), last))
        n.add_(hot)
        b = _age_bins((t - 1) - torch.arange(t, device=dev))      # the age of every position
        hot_f = hot.float()
        zeros = torch.zeros(_N_AGE_BINS, device=dev)
        tk["age_cnt"] += zeros.index_add_(0, b, hot_f).long()
        tk["age_mass"] += zeros.index_add_(0, b, lift * hot_f)
        tk["hot_frac"].append(hot_f.mean())
        self._hot_step = hot            # consumed by get_cache of the next step
        if self.timeline:
            h = hot.nonzero(as_tuple=True)[0]
            if h.numel():
                self._tl_tok.append(h)
                self._tl_step.append(torch.full_like(h, step))
                self._tl_lift.append(lift[h].half())
        self._hot_seq += 1
        self._hot_idx = step
        if step == 0:
            self._first_hot = hot.clone()     # the "decide once" choice
        if self.signal_every:
            self._signal_step(step, t, lift, tk)
        self._update_keep(hot, lift, step, t, sig)

    # -- candidate signals ---------------------------------------------------
    def _kind_value(self, a, v, k, t: int):
        """One layer's contribution to the signal when the signal is not the
        pooled attention (`refine_signal_kind`): [t], the attention relative
        to the uniform 1 / t as the mass lift is. `a` is the attention of
        every query head of the step (at the prefill: of the last W prompt
        positions) over the t tokens, [b, h_kv, heads..., t]; `v`, `k` are
        the layer's values and keys, [b, h_kv, t, d]. None for mass."""
        kind = self.refine_signal_kind
        if kind == "mass":
            return None
        b, h_kv = a.shape[0], a.shape[1]
        af = a.float().reshape(b, h_kv, -1, t)           # [b, h_kv, heads, t]
        if kind == "hmax":
            return (af * t).amax(dim=(1, 2))[0]
        if kind == "knorm":
            return k.float().norm(dim=-1).mean(dim=1)[0] * t
        if v is None:
            raise ValueError("DARTKV_REFINE_SIGNAL_KIND=vdev needs the layer's values")
        # removing token j moves the head's output by a_j (v_j - o): the
        # attention-weighted mean o of the values loses j's share
        vf = v.float()                                    # [b, h_kv, t, d]
        o = af @ vf                                        # [b, h_kv, heads, d]
        v2 = vf.pow(2).sum(-1)                             # [b, h_kv, t]
        o2 = o.pow(2).sum(-1)                              # [b, h_kv, heads]
        vo = vf @ o.transpose(-1, -2)                      # [b, h_kv, t, heads]
        d2 = (v2[:, :, :, None] - 2.0 * vo + o2[:, :, None, :]).clamp_min(0)
        dev = d2.sqrt().transpose(-1, -2)                  # [b, h_kv, heads, t]
        return (af * dev).mean(dim=(1, 2))[0] * t

    def _read_at_distance(self, s, t: int):
        """The step's read `s` [t] of every token with the reads outside the
        chosen distances dropped (DARTKV_REFINE_READ_MIN_DIST / MAX_DIST):
        the query is at t - 1, so a token nearer than the least distance or
        farther than the most adds nothing. A copy; `s` is the log's."""
        lo = max(0, t - 1 - self.refine_read_max_dist) if self.refine_read_max_dist else 0
        hi = max(0, t - self.refine_read_min_dist)
        out = torch.zeros_like(s)
        if hi > lo:
            out[lo:hi] = s[lo:hi]
        return out

    def _kind_add(self, s, t: int, dev):
        if self._sacc is None or self._sacc.numel() < t:
            cap = max(1024, 1 << (t - 1).bit_length())
            new = torch.zeros(cap, device=dev)
            if self._sacc is not None:
                new[:self._sacc.numel()] = self._sacc
            self._sacc = new
        self._sacc[:t] += s
    def _signal_grow(self, t: int, dev):
        s = self._sig
        if s is None or s["born"].numel() < t:
            cap = max(1024, 1 << (t - 1).bit_length())
            new = {name: torch.zeros(cap, device=dev) for name in _SIG_NAMES[:1] + _SIG_NAMES[3:11]}
            new["lmax"] = torch.full((cap,), -float("inf"), device=dev)
            new["kt"] = torch.zeros(cap, device=dev)
            if s is not None:
                for k, v in s.items():
                    new[k][:v.numel()] = v
            s = self._sig = new
        return s

    def _signal_layer(self, logit, t: int):
        """One layer's attention logits [h_kv, t] of the step (a head's
        largest over its query heads): the largest so far over the layers
        and heads, and the number of heads with the token in their top 64."""
        s = self._signal_grow(t, logit.device)
        lg = logit.float()
        lg = torch.nan_to_num(lg, nan=-float("inf"))                          # evicted: lowest
        s["lmax"][:t] = torch.maximum(s["lmax"][:t], lg.amax(0))
        s["kt"][:t] += torch.bincount(
            lg.topk(min(64, t), dim=-1).indices.reshape(-1), minlength=t)

    def _signal_step(self, step: int, t: int, lift, tk):
        """The step is closed: fold it into the decayed signals and, every
        `signal_every` steps, keep a snapshot for every token."""
        s = self._signal_grow(t, lift.device)
        s["born"][self._sig_t:t] = step if self._sig_t else 0
        self._sig_t = t
        s["cum_lift"][:t] += lift[:t]
        for tau in _SIG_TAUS:
            a = math.exp(-1.0 / tau)
            s[f"ema_lift_{tau}"][:t] = a * s[f"ema_lift_{tau}"][:t] + lift[:t]
            s[f"ema_logit_{tau}"][:t] = a * s[f"ema_logit_{tau}"][:t] + s["lmax"][:t]
        s["ema_topk_256"][:t] = math.exp(-1.0 / 256) * s["ema_topk_256"][:t] + s["kt"][:t]
        if step % self.signal_every == 0:
            cols = [s["born"][:t], tk["n"][:t].float(), tk["last"][:t].float()]
            cols += [s[name][:t] for name in _SIG_NAMES[3:11]] + [lift[:t]]
            self._sig_snaps.append(torch.stack(cols).cpu())
            self._sig_steps.append(step)
        s["lmax"][:t] = -float("inf")
        s["kt"].zero_()

    @staticmethod
    def _quant(xs, qs) -> list[float]:
        # off the GPU: the series are summed there now, and quantile() wants
        # its q on the device of its input (the first run with the log on and
        # the new code, 2026-11-27 18:36, stopped at its first report)
        xs = torch.as_tensor(xs, dtype=torch.float64).cpu()
        xs = xs[torch.isfinite(xs)]
        if xs.numel() == 0:
            return [float("nan")] * len(qs)
        return [round(float(x), 1) for x in torch.quantile(
            xs, torch.tensor(qs, dtype=torch.float64))]

    def _reading_summary(self) -> dict:
        recs = list(self._rec.values())
        if self._steps == 0:
            return {}
        if not recs:                         # only the token-level log ran
            return {"steps": self._steps, **self._token_summary()}

        def per_step(name):
            return float(torch.stack([r["series"][name][:r["n_ser"]].double().mean()
                                      for r in recs]).mean())

        n = torch.cat([r["n"][:, :r["t"]].flatten() for r in recs])
        n_tok = torch.cat([r["n"][:, :r["t"]].amax(0) for r in recs])
        n_hot_tok = torch.cat([r["n_thr"][:, :r["t"]].amax(0) for r in recs])
        first = torch.cat([r["first"][:, :r["t"]].flatten() for r in recs])
        last = torch.cat([r["last"][:, :r["t"]].flatten() for r in recs])
        steps = self._steps
        ever = n > 0
        out = {
            "steps": steps,
            "q_per_kv": getattr(self, "_gqa", None),
            "topk_mass": per_step("cover"),
            "top10_mass": per_step("top10"),
            "hot_frac": per_step("hot_frac"),
            "read_ever": float(ever.float().mean()),           # (head, token)
            "read_ever_token": float((n_tok > 0).float().mean()),
            "hot_ever_token": float((n_hot_tok > 0).float().mean()),
            "read_every_step": float((n >= steps).float().mean()),
            "first_step_p10_p50_p90": self._quant(
                first[first >= 0].float().tolist(), (0.1, 0.5, 0.9)),
            "cooled_for_p10_p50_p90": self._quant(
                (steps - 1 - last[ever]).float().tolist(), (0.1, 0.5, 0.9)),
            "returns_after_gap": {str(g): int(sum(int(r["revisit"][gi])
                                                  for r in recs))
                                  for gi, g in enumerate(_GAPS)},
            "departures_pairs": int(sum(r["departures_any"] for r in recs)),
            # the same concentration measured on attention accumulated over
            # the whole run (what a cumulative usage statistic sees)
            "cumulative_top10_mass": float(torch.cat([
                (lambda m_: m_.topk(max(1, m_.shape[1] // 10), dim=-1)
                 .values.sum(-1) / m_.sum(-1).clamp_min(1e-12))(
                    r["mass_sum"][:, :r["t"]]) for r in recs]).mean()),
            "returns_token": {str(g): int(sum(int(r["returns_any"][gi])
                                              for r in recs))
                              for gi, g in enumerate(_GAPS)},
        }
        for name, cnt, mss in (("topk", "age_cnt", "age_mass"),
                               ("hot", "age_cnt_thr", "age_mass_thr")):
            cnt_t = sum(r[cnt] for r in recs).double()
            mass_t = sum(r[mss] for r in recs).double()
            tot_c, tot_m = float(cnt_t.sum()), float(mass_t.sum())
            out[f"{name}_reads_older_than_256"] = (
                float(cnt_t[_AGE_256:].sum()) / tot_c if tot_c else None)
            out[f"{name}_mass_older_than_256"] = (
                float(mass_t[_AGE_256:].sum()) / tot_m if tot_m else None)
        for lag in _Q_LAGS:
            sims = torch.cat([r["series"][f"qsim{lag}"][:r["n_ser"]] for r in recs])
            out[f"q_sim_lag{lag}"] = self._quant(sims, (0.1, 0.5, 0.9))
        # score is a max over the query heads of a KV head, so its sum
        # over tokens is bounded by g; the shares divide by it
        g = getattr(self, "_gqa", None)
        if g:
            out["topk_share"] = out["topk_mass"] / g
            out["top10_share"] = out["top10_mass"] / g
        out["hot_lift"] = self.refine_hot_lift
        out.update(self._token_summary())
        return out

    def _token_summary(self) -> dict:
        """Cool-downs and returns of the token-level hot set."""
        tk = self._tok
        if tk is None or tk["t"] == 0 or self._steps == 0:
            return {}
        t, steps = tk["t"], self._steps
        n, first, last = tk["n"][:t], tk["first"][:t], tk["last"][:t]
        ever = n > 0
        out = {"hot_ever": float(ever.float().mean()),
               "hot_every_step": float((n >= steps).float().mean()),
               "hot_step_share": (float(torch.stack(tk["hot_frac"]).double().sum())
                                  / max(len(tk["hot_frac"]), 1)),
               "departures": int(tk["departures"])}
        for gi, g in enumerate(_GAPS):
            came = int(tk["returns"][gi])
            still = int((ever & (steps - 1 - last >= g)).sum())
            out[f"risk@{g}"] = came / (came + still) if came + still else None
            out[f"cooled@{g}"] = still / t
        cnt, mss = tk["age_cnt"].double(), tk["age_mass"].double()
        out["hot_reads_older_than_256"] = (
            float(cnt[_AGE_256:].sum() / cnt.sum()) if float(cnt.sum()) else None)
        out["hot_mass_older_than_256"] = (
            float(mss[_AGE_256:].sum() / mss.sum()) if float(mss.sum()) else None)
        return out

    def dump(self, directory: str, name: str | None = None):
        """Save the per-token counters (pooled over the KV heads of a layer).

        With the lite log (topk 0) there are no per-layer counters: `layers`
        is empty and the token-level counters and the timeline are saved.
        """
        if not self._rec and self._tok is None:
            return None
        out = pathlib.Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        name = name or f"reads_{os.getpid()}_{type(self)._DUMPS:06d}"
        type(self)._DUMPS += 1
        layers = {}
        for l, rec in self._rec.items():
            t = rec["t"]
            d = {"t": t}
            for base in ("", "_thr"):
                f = rec["first" + base][:, :t]
                fi = torch.where(f >= 0, f, _INT_MAX).amin(0)
                d["n_any" + base] = rec["n" + base][:, :t].amax(0).cpu()
                d["first_any" + base] = torch.where(
                    fi == _INT_MAX, torch.full_like(fi, -1), fi).cpu()
                d["last_any" + base] = rec["last" + base][:, :t].amax(0).cpu()
            for k in ("revisit", "age_cnt", "age_mass", "age_cnt_thr",
                      "age_mass_thr", "returns_any"):
                d[k] = rec[k].cpu()
            d["departures_any"] = int(rec["departures_any"])
            d["mass_any"] = rec["mass_sum"][:, :t].amax(0).cpu()
            d["series"] = {k: v[:rec["n_ser"]].float().cpu()
                           for k, v in rec["series"].items()}
            layers[l] = d
        path = out / f"{name}.pt"
        tk = self._tok or {}
        token = {}
        for k, v in tk.items():
            if k in ("cap", "t", "prev", "_gaps"):
                continue
            if k in ("n", "first", "last"):
                token[k] = v[:tk["t"]].cpu()       # per position
            elif torch.is_tensor(v):
                token[k] = v.cpu()                 # histograms, per-gap counts
            elif isinstance(v, list):
                token[k] = (torch.stack(v).cpu() if v and torch.is_tensor(v[0])
                            else torch.tensor(v))  # per-step series
            else:
                token[k] = v
        # (2026-11-27 21:35) for the eviction, position by position: what the
        # end of the prefill read, and what is gone when the run ends. Whether
        # a needle sentence the model never found had a seed at all
        if self._prefill_lift is not None:
            token["prefill_lift"] = self._prefill_lift[:self._prefill_lift_t].cpu()
        if self._prefill_sig is not None:
            # (2026-11-30 05:58) with another signal kind, that signal too, so
            # what it ranks above the pooled attention can be read off
            token["prefill_signal"] = self._prefill_sig[:self._prefill_lift_t].cpu()
        if self._evicted is not None:
            token["evicted"] = self._evicted[:self._t_seen].cpu()
        d = {"steps": self._steps, "topk": self.refine_topk,
             "sink": self.n_sink, "recent": self.n_recent,
             "q_per_kv": getattr(self, "_gqa", None),
             "hot_thr": self.refine_hot_thr,
             "hot_lift": self.refine_hot_lift, "gaps": _GAPS,
             "token": token,
             "age_bins": _N_AGE_BINS, "q_lags": _Q_LAGS,
             "layers": layers}
        if self._tl_tok:
            d["tl"] = {"tok": torch.cat(self._tl_tok).cpu(),
                       "step": torch.cat(self._tl_step).cpu(),
                       "lift": torch.cat(self._tl_lift).cpu()}
        if self._sig_snaps:
            feat = torch.full((len(self._sig_snaps), len(_SIG_NAMES), self._sig_t), float("nan"))
            for i, snap in enumerate(self._sig_snaps):
                feat[i, :, :snap.shape[1]] = snap
            d["signal"] = {"every": self.signal_every, "names": _SIG_NAMES,
                           "steps": torch.tensor(self._sig_steps), "feat": feat}
        torch.save(d, path)
        return str(path)

    # -- reporting ----------------------------------------------------------
    def _kept_end(self):
        """(kept, shown, widest) at the end of the last sample: the middle
        tokens whose K is served from the refined copy and the middle tokens
        shown, each summed over the layers, and the most any layer shows."""

        def shown(l):     # sealed and outside the raw window: served from the middle
            m = self._mid[l][0].shape[2]
            if self.seal_batch:    # up to seal_batch - 1 are sealed ahead of it
                m = min(m, max(self._t[l] - self._sink[l][0].shape[2]
                               - self.n_recent, 0))
            return m

        total = kept = 0
        for l in self._mid:
            s, m = self._sink[l][0].shape[2], shown(l)
            sel = None
            if self._fixed_mask is not None:
                sel = self._fixed_mask[s:s + m]
            km = self._keep_state
            if km is not None:
                sel = km[s:s + m] if sel is None else sel | km[s:s + m]
            total += m
            kept += int(sel.sum()) if sel is not None else 0
        return kept, total, max((shown(l) for l in self._mid), default=0)

    def stats(self) -> dict:
        out = super().stats()
        out["quantized_tokens"] = len(self.events) * self.G // (
            2 if self.refine_apply else 1)       # base + refined pass
        out["refine"] = {"bits": self.refine_bits, "topk": self.refine_topk,
                         "scope": self.refine_scope,
                         "applied": self.refine_apply,
                         "hot_thr": self.refine_hot_thr,
                         "hot": self.refine_hot_mode,
                         "switched_off": self._broken,
                         "read_log": self.read_log,
                         **self._reading_summary()}
        if self.refine_keep != "off" or self.refine_protect != "none":
            # cost: share of the quantized middle whose K is served from the
            # refined copy, averaged over the layers at the end, and the
            # largest share any layer reached at any step
            kept, total, n_mid = self._kept_end()
            out["refine"]["keep"] = {
                "mode": self.refine_keep, "cool": self.refine_cool,
                "budget": self.refine_budget, "score": self.refine_score,
                "total": self.refine_total, "demote": self.refine_demote,
                "floor": self.refine_floor,
                "protect": self.refine_protect,
                "protect_tokens": 0 if self._fixed is None
                else int(self._fixed.numel()),
                "kept_frac_end": kept / total if total else None,
                "kept_frac_peak": (self._keep_peak / n_mid
                                   if self._keep_peak is not None and n_mid
                                   else None),
                **({"lam": self.refine_lam,
                    "units_cap": 2 * (self.refine_evict_cap - self.n_sink
                                      - self.n_recent)}
                   if self.refine_keep == "price" else {})}
        if self.profile:
            pr = self._prof
            n = max(self._prof_step["n"], 1)
            out["refine"]["profile"] = {
                "steps": pr["steps"],
                "attn_ms_per_step": 1000 * pr["attn"] / max(pr["steps"], 1),
                "keep_ms_per_step": 1000 * pr["keep"] / max(pr["steps"], 1),
                "cache_ms_per_step": 1000 * pr["cache"] / max(pr["steps"], 1),
                "attn_calls_per_step": pr["calls"] / max(pr["steps"], 1),
                # the write side and the whole step (2026-11-27 19:00)
                "ingest_ms_per_step": 1000 * self._prof_in["ingest"] / n,
                "ingest_calls_per_step": self._prof_in["calls"] / n,
                "step_ms": 1000 * self._prof_step["wall"] / n,
                "step_count": self._prof_step["n"]}
        if self._evicted is not None:
            t = self._tok["t"] if self._tok is not None else self._t_seen
            e = int(self._evicted[:t].sum()) if t else 0
            out["refine"]["evict"] = {
                "quiet": self.refine_evict,
                "prefill": self.refine_evict_prefill or None,
                "window": self.refine_evict_pos or None,
                "cap": self.refine_evict_cap or None,
                "span": self.refine_evict_span or None,
                "seeds": (self.refine_evict_seeds or None) if self.refine_evict_span else None,
                "seed_gap": (self.refine_evict_seed_gap or None) if self.refine_evict_span else None,
                "chunk": (self.refine_evict_chunk or None) if self.refine_evict_cap else None,
                "chunk_score": ((self.refine_evict_chunk_score if self.refine_evict_chunk_score != "sum"
                                 else None) if self.refine_evict_cap and self.refine_evict_chunk else None),
                "gen_first": self.refine_evict_gen_first or None,
                "gen_recent": self.refine_evict_gen_recent or None,
                "cool": (self.refine_cool
                         if self.refine_score in ("ema", "mass") else None),
                "signal_kind": (None if self.refine_signal_kind == "mass"
                                else self.refine_signal_kind),
                "sentence": self.refine_evict_sentence or None,
                "rule": self.refine_evict_rule if self.refine_evict_cap else None,
                "prefill_hot": self._prefill_hot_share,
                "evicted_end": e / t if t else None,
                "resident_avg": (float(self._res_sum) / self._res_n
                                 if self._res_n else None)}
            if self._pr is not None:
                # the unit-price rule: what became of the prompt's middle
                out["refine"]["evict"]["prompt"] = {   # mid: the prompt's tokens counted
                    "mid": sum(self._pr["end"]) if self._pr["end"] is not None else 0,
                    "end": self._pr["end"],
                    "first_demote": self._pr["dem"], "first_drop": self._pr["drop"],
                    "any_first_demote": self._pr["any_dem"],
                    "any_first_drop": self._pr["any_drop"],
                    "at": self._pr["at"]}
        dump_dir = os.environ.get("DARTKV_REFINE_DUMP")
        if dump_dir and (self._rec or self._tok is not None):
            out["refine"]["dump"] = self.dump(dump_dir)
        return out

    def bits_report(self):
        r = super().bits_report()
        r["official_config"] = False            # not an OSCAR configuration
        r["refine"] = {"bits": self.refine_bits, "topk": self.refine_topk,
                       "scope": self.refine_scope,
                       "applied": self.refine_apply, "offloaded": False}
        try:
            end = self._end_bits(r["bpe_k"])
        except (AttributeError, IndexError, KeyError, TypeError) as e:
            end = {"bpe_end": None, "report_error": repr(e)}   # a report must not end the run
        if end:
            r.update(end)
        return r

    def _end_bits(self, bpe_k):
        """What the cache holds at the end of the last sample (2026-11-27).
        The report of the base class charges the base bits to every token
        outside sink and window; here some are gone (0 bits) and the kept ones
        serve K (K and V with scope kv) from the refined copy. payload_bpw and
        metadata_bpw become the mean over all the tokens outside sink and
        window, the gone ones at zero, so that the effective_bpe of the bench
        is right; bpe_end is the mean over every K and V element of the cache,
        sink and window at 16 bits. None before the first sample."""
        t = self._tok["t"] if self._tok is not None else self._t_seen
        if not t:      # nothing logged (no ladder, no read log): count the tensors
            t = max((self._sink[l][0].shape[2] + self._mid[l][0].shape[2]
                      + self._recent[l][0].shape[2] for l in self._mid), default=0)
        if not t:
            return None
        ev = self._evicted
        gone = int(ev[:t].sum()) if ev is not None else 0
        n_p = min(self.n_sink + self.n_recent, t)
        n_mid = t - n_p
        live = max(n_mid - gone, 0)
        kept, shown, _ = self._kept_end()
        n_kept = min(round(kept / shown * n_mid), live) if shown else 0
        if self.refine_scope == "kv":
            extra = ((self.refine_bits - self.k_bits)
                     + (self.refine_bits - self.v_bits)) / 2
        else:
            extra = (self.refine_bits - self.k_bits) / 2
        base, meta = (self.k_bits + self.v_bits) / 2, bpe_k - self.k_bits
        payload = (live * base + n_kept * extra) / n_mid if n_mid else base
        metadata = meta * live / n_mid if n_mid else meta
        return {"payload_bpw": payload, "metadata_bpw": metadata,
                "bpe_end": (16 * n_p + n_mid * (payload + metadata)) / t,
                "evicted_end": gone / t, "kept_end": n_kept}
