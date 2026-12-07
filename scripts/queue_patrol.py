"""The patrol's list of work that is still open, in the order it should run.

The patrol keeps both cards busy from the queue (configs/gpu_watchdog.json).
When a card is idle and nothing is queued for it, the patrol runs

    python scripts/queue_patrol.py <gpu>

which appends the first entry below that is neither in the manifest nor
finished to the manifest for that card and prints its name, or prints
"后备清单已用完" when nothing is left. The list is kept here, in one place,
so that the patrol prompt carries no long command strings.

An entry is skipped when its name is in the manifest (queued, running or
done) or its done marker exists. `--dry` only shows what would be queued.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "gpu_watchdog.json"
PY = "/home/daodao/anaconda3/envs/dart312/bin/python"

# ("cot", task, arm): long-reasoning runs, greedy, paired by question; see
#   scripts/queue_cot.sh
# ("insight_lite", task): reading log of scripts/run_insight.sh in the lite
#   mode with the activation timeline, for the re-activation signal study
# ("ladder", cfg, seed): RULER ladder, raw completion; see queue_ladder.sh
# ("longbench", arm): summarisation on LongBench (gov_report, qmsum), the
#   reading pattern not yet covered at 2 bits; arms bf16 | oscar2 | oscar4 |
#   b1024_age (the budget-triggered keep, budget 1024 tokens, ranked by age)
OPEN = [
    # same setting twice under greedy decoding (2026-11-25): the run-to-run
    # difference is the floor for "2-bit makes the reasoning longer"
    ("cot", "math500", "g_bf16b"),
    ("cot", "math500", "g_oscar2b"),
    ("cot", "aime", "g_bf16b"),
    # the second long-reasoning task: is the 2-bit lengthening seen on
    # MATH500 there too, and does K@4 on the activated tokens pull it back
    # (2026-11-25, MATH500: 2-bit +11%, cool256 +2.5%, drop256 +10%)
    ("cot", "aime", "g_k16v2"),
    ("cot", "aime", "k_cool256"),
    ("cot", "aime", "k_drop256"),
    # activation timelines for the signal study, one task per reading pattern
    ("insight_lite", "aime"),
    ("insight_lite", "ruler32k_think"),
    ("insight_lite", "factcover"),
    # the rest of the lengthening on MATH500: cool256 is still +10% against
    # K@16 everywhere. K@16 on the activated tokens tells whether that is
    # the 4 bits or the tokens that are not kept; the other windows trace
    # the trade-off between tokens kept and length pulled back
    ("cot", "math500", "k_cool256_k16"),
    ("cot", "math500", "k_cool16"),
    ("cot", "math500", "k_cool1024"),
    # the budget-triggered keep on the second long-reasoning task
    ("cot", "aime", "k_b1024_age"),
    ("cot", "aime", "k_b4096_age"),
    # summarisation: is anything lost at 2 bits there, and does it matter
    # which tokens keep the refined copy
    ("longbench", "bf16"),
    ("longbench", "oscar2"),
    ("longbench", "oscar4"),
    ("longbench", "b1024_age"),
    # the raw-completion RULER ladder on a second sampling seed
    ("ladder", "Lr_bf16", 1),
    ("ladder", "Lr_base", 1),
    ("ladder", "Lr_k4", 1),
    ("ladder", "Lr_all", 1),
    ("ladder", "Lr_read64", 1),
    ("ladder", "Lr_every", 1),
    ("ladder", "Lr_cool8", 1),
    ("ladder", "Lr_first", 1),
    # the total-budget form of the proposition (2026-11-26): the memory of L
    # tokens at 2 bits, all K@4 up to 2L/3, then 2 (L - t) stay refined;
    # ranked by reads or by position, the freed copy gone for good or not.
    # L = 8192 is queued by hand; this is the same at a second length
    ("cot", "math500", "k_t12288_age_d"),
    ("cot", "math500", "k_t12288_pos_d"),
    # the same two on the second long-reasoning task (10 problems, 32768 cap):
    # the budget binds from 10923 tokens, which 5 of the 10 traces pass
    ("cot", "aime", "k_t16384_age_d"),
    ("cot", "aime", "k_t16384_pos_d"),
    # the same fixed count (2048) as the group that matched K@4 on MATH500:
    # by position instead of by reads, and by reads with the copy freed
    # (2026-11-26, added by the patrol: rows 8 and 12 of the evidence table)
    ("cot", "math500", "k_b2048_pos"),
    ("cot", "math500", "k_bd2048_age"),
    # the K@4 ceiling on the second task (AIME has BF16, 2-bit and K@16 only)
    ("cot", "aime", "g_oscar4"),
    # a third long-reasoning task for the inflation itself (GPQA-Diamond,
    # 20 questions, greedy): BF16, 2-bit, K@4 everywhere. Not smoke-tested.
    ("cot", "gpqa", "g_bf16"),
    ("cot", "gpqa", "g_oscar2"),
    ("cot", "gpqa", "g_oscar4"),
    # the same at lengths where most traces are compressed: with L = 8192
    # the kept share at the end is 88% and 12 of 20 traces are identical
    # between the two variants, so "discard" was rarely exercised (rows 11
    # and 12 of the evidence table, 2026-11-26 added by the patrol)
    ("cot", "math500", "k_t6144_age"),
    ("cot", "math500", "k_t6144_age_d"),
    ("cot", "math500", "k_t6144_pos_d"),
    ("cot", "math500", "k_t4096_age_d"),
    ("cot", "math500", "k_t4096_pos_d"),
    # uniform K@3, V@2 (2026-11-26) costs 25 % more than the 2-bit middle,
    # which at a 6k context is about as much extra memory as keeping 4096
    # tokens at K@4: the equal-memory comparison of row 13
    ("cot", "math500", "k_b4096_age"),
    # AIME with a total budget of 8192 (2026-11-26): no trace is all K@4
    # there and the median share generated under K@4 is 57 %, so it is the
    # setting on the second task where "discard" and "position vs reads"
    # actually bite (rows 11 and 12)
    ("cot", "aime", "k_t8192_age"),
    ("cot", "aime", "k_t8192_age_d"),
    ("cot", "aime", "k_t8192_pos_d"),
    # a fixed pool of 512 keeps about 8 % of the middle, where the choice
    # of tokens matters: by position instead of by reads, and by reads with
    # the copy freed (rows 11 and 12 at a fixed count; k_b512_age exists)
    ("cot", "math500", "k_b512_pos"),
    ("cot", "math500", "k_bd512_age"),
    # the total budget on the second model (2026-11-26): its BF16 traces are
    # about half as long, so L = 6144 would compress 11 of 50 questions and
    # leave one compressed inside the budget; L = 4096 is 21 / 10 / 11
    # (compressed / compressed inside the budget / over it). r1d7bo: the model
    # with the rotation of the official pipeline (see queue_cot.sh); the old
    # rotation's 2-bit run broke down on it. Hold until cot_r1d7bo_g_oscar2
    # shows the 2-bit run terminates; then set against cot_r1d7b_g_bf16 and
    # it on the same 50 questions (row 14)
    # HELD (2026-11-27 06:15): on R1-Distill even 4-bit is 27/50 against 41/50
    # for BF16 (cot_r1d7bo_g_oscar4), so nothing is stacked on it until the
    # quantization itself works for that model (recalibrate the rotation on
    # more and longer data; a per-channel control)
    # ("cotm", "r1d7bo", "k_t4096_age_d"),
    # the fallback past the budget (2026-11-26, raised by the user): at t = L
    # every refined place is gone and 11 of the 20 traces at L = 6144 run on
    # past it in the base layout. With a floor of 1024 places, 1024 stay
    # refined at the end of the budget and past it, for about 8 % more memory
    # than the budget. Set against cot_k_t6144_age_d on the questions that end
    # near or past L (row 18). Queued on GPU0 at 18:17; stays listed like the
    # rest, main() skips what is in the manifest
    # the floor is 512 by the user's decision (22:20): the 1024 variant was
    # withdrawn before it ran
    ("cot", "math500", "k_t6144b512_age_d"),
    # by position on a long input (2026-11-26, row 19): on MATH500 the two
    # rankings could not be told apart at L = 8192 or 6144, so the reads have
    # to show their worth where the tokens to keep sit anywhere in the prompt.
    # Lr_pos450 keeps what "every" keeps (about 1.4 % of the middle), pos1024
    # 3 %; two seeds each. Queued on GPU1 at 18:46, after the r1d7bo runs
    ("ladder", "Lr_pos450", 0),
    ("ladder", "Lr_pos450", 1),
    ("ladder", "Lr_pos1024", 0),
    ("ladder", "Lr_pos1024", 1),
    # eviction, a third tier at 0 bits (2026-11-26, row 21): the user does not
    # take 0-bit as a side line, and the read timelines agree for long inputs
    # (98 % of a RULER 32k input is never activated). Lr_e32p_<arm>: the
    # middle that the last 64 positions of the prompt did not read is evicted
    # at the end of the prefill, then a token not read for 32 steps goes; base
    # is 2-bit, k4 K@4 on what is left, every K@4 on what the decoding reads.
    # The first design (e32_/e8_ without the p) was withdrawn before it ran:
    # the answer of NIAH starts at the third generated token, so eviction
    # during decoding alone would have come after it. Queued 20:58 on GPU1
    # after the r1d7bo runs; stays listed, main() skips what is in the manifest
    # HELD (2026-11-27 00:10, the user: eviction has to be built on the new read
    # signal, not on "quiet for R steps"): taken out of the manifest before any
    # of them ran. They come back, with the chosen signal, once the signal log
    # (insight_sig) has been read. Kept here as comments so that main()
    # does not put them back
    # ("ladder", "Lr_e32p_base", 0),
    # ("ladder", "Lr_e32p_base", 1),
    # ("ladder", "Lr_e32p_k4", 0),
    # ("ladder", "Lr_e32p_k4", 1),
    # ("ladder", "Lr_e32p_every", 0),
    # ("ladder", "Lr_e32p_every", 1),
    # MATH500 (queued 20:07 on GPU0, right after the speed-up check; one
    # token per step, so that they stand with cot_g_oscar2 and cot_g_oscar4):
    # e1024_g_log2 is 2-bit with eviction, e1024_k_all K@4 on what is left
    ("cot", "math500", "e1024_g_log2"),
    ("cot", "math500", "e1024_k_all"),
    # the control that uses no read record, a sliding window (2026-11-26,
    # row 21: who to drop, by reads or by position). w<W>_<arm>: the newest W
    # middle tokens stay, what is older goes. 450 on the ladder is at least
    # as much room as the prefill eviction leaves; 1400 on MATH500 is what
    # e1024 leaves at the end (21.7 % of a 6452-token trace). Queued 21:20
    # ("ladder", "Lr_w450_base", 0),
    # ("ladder", "Lr_w450_k4", 0),
    # ("cot", "math500", "w1400_g_log2"),
    # the same on summarisation (gov_report, qmsum; 20 questions, about 3
    # minutes a run), where the generation is long and has to use the whole
    # document: e64 during decoding, e32p64 decided at the prefill
    # ("longbench", "e64_oscar2"),
    # ("longbench", "e64_k_all"),
    # ("longbench", "e32p64_oscar2"),
    # the user's small experiment (2026-11-26 21:40): past the budget evict by
    # reads and hold it. Total budget 6144, floor 1024, a hard cap of 5632
    # tokens left, against cot_k_t6144_age_d and cot_k_tf6144_age_d. Queued
    # 21:50 on GPU0 right after the floor run
    # ("cot", "math500", "c5888_k_t6144b512_age_d"),
    # after the first eviction run lost 6 of 20 questions at R = 1024
    # (2026-11-26 22:08): the same with R = 4096 (0.07 % of the reads lost),
    # and the read decided per head (DARTKV_REFINE_HOT=heads) against
    # cot_fast_k_b512_age; both on the batched cache, each with its twin
    ("cot", "math500", "fast_e4096_g_log2"),
    ("cot", "math500", "fast_h_k_b512_age"),
    # the signal log (2026-11-26, the user's point that the read signal has to
    # be a function of attention outcomes combined with distance): the lite
    # log of MATH500 with a snapshot every 256 steps of what each token got,
    # attention and logits decayed over 64, 256 and 1024 steps, to choose the
    # signal offline. Queued 11-27 00:05 on GPU0 after the per-head A/B
    ("insight_sig", "math500"),
    # eviction on the chosen signal (2026-11-27 06:12; the signal log said:
    # attention decayed over 256 steps, weak reads included). Queued on GPU0
    # after cot_k_t6144b512_age_d and on GPU1 after cot_k_b4096_age. At 2-bit
    # a hard cap of 5888 tokens left, evicted by the signal, against a sliding
    # window of the same size and against no eviction (cot_fast_g_oscar2);
    # the K@4 pool of 512 by the signal against cot_fast_k_b512_age; the
    # total budget 6144 with the floor of 512 and the cap, one token per step;
    # on the ladder 2048 tokens left by the signal against the newest 2048
    # (ran into the two start-up failures of 2026-11-27 06:20 and is queued again under the name with _r)
    # ("cot", "math500", "fast_c5888_g_log2m") -> queued as cot_fast_c5888_g_log2m_r (same arm)
    ("cot", "math500", "fast_w5888_g_log2"),
    ("cot", "math500", "fast_k_b512_mass"),
    ("cot", "math500", "c5888_k_t6144b512_mass_d"),
    # (ran into the two start-up failures of 2026-11-27 06:20 and is queued again under the name with _r)
    # ("ladder", "Lr_c2048_cbase", 0) -> queued as lad_Lr_c2048_cbase_r (same arm)
    # (ran into the two start-up failures of 2026-11-27 06:20 and is queued again under the name with _r)
    # ("ladder", "Lr_c2048_ck4", 0) -> queued as lad_Lr_c2048_ck4_r (same arm)
    ("ladder", "Lr_w2048_base", 0),
    ("ladder", "Lr_w2048_k4", 0),
    # the data made with NVIDIA/RULER's own generator (2026-11-27 06:40; the
    # bench reads it with RULER_OFFICIAL, prefix o_): the three references of
    # the ladder again on it, to see whether the third-party set gave the same
    # numbers (row 23). Queued on GPU1 after the four runs above
    ("ladder", "Lr_o_base", 0),
    ("ladder", "Lr_o_bf16", 0),
    ("ladder", "Lr_o_k4", 0),
    # with the cap by the signal, every kept token brings its neighbours
    # (2026-11-27 08:35): on the ladder the uuid values were lost (single_3
    # 0/10 with the cap, 9/10 without; the first groups came out right, the
    # rest was gone), K@4 on the kept tokens did not help (ck4 0.738 as cbase):
    # the attention of the question finds the key, not the tokens carrying
    # the value. Spans of 7, 15, 31. Queued on GPU1 after lad_Lr_o_bf16
    ("ladder", "Lr_c2048_s7_ck4", 0),
    ("ladder", "Lr_c2048_s15_ck4", 0),
    ("ladder", "Lr_c2048_s31_ck4", 0),
    # span 15 with the cap by the signal gave 80/80 (2026-11-27 09:25: about
    # 3 % of the middle left; the same cap without the span 0.738, the sliding
    # window 0.075). Three follow-ups of about 21 minutes each (row 21):
    #   Lr_c2048_s15_cbase   the same without K@4 on what is left. Without
    #                        the span K@4 made no difference (0.738 = 0.738);
    #                        does it still not, once the chaff is gone?
    #   Lr_c2048_s15_ck4, seed 1   80/80 was one seed (BF16 missed an item on
    #                        this seed and none on the other)
    #   Lr_c1024_s15_ck4     half the cap: where does what is left stop being enough
    ("ladder", "Lr_c2048_s15_cbase", 0),
    ("ladder", "Lr_c2048_s15_ck4", 1),
    ("ladder", "Lr_c1024_s15_ck4", 0),
    # retrieval inside a long <think> (2026-11-27; rows 19, 21 and 22): the
    # setting in which the old context is needed while the generation runs.
    # MATH500 never asks that of the cache (a sliding window of 5888 and the
    # cap by the signal came out equal there, 18/20 each). Qwen3-4B-Thinking,
    # RULER 32k, 80 items, 4096 new tokens; the references are there from
    # 2026-11-23: BF16 80/80 and 2-bit 74/80 (ruler32k_qwen3think_*_s4k).
    # Qt_ is defined in queue_ladder.sh. About half an hour each.
    #   w2048_base          the newest 2048 middle tokens stay, the rest goes
    #   c2048_g_log2m       the cap by the signal, no span, 2-bit on what is left
    #   s15_c2048_g_log2m   the same with 15 neighbours on both sides
    #   s15_c2048_k_allm    the same with K@4 on what is left
    ("ladder", "Qt_w2048_base_s0", 0),
    ("ladder", "Qt_c2048_g_log2m_s0", 0),
    ("ladder", "Qt_s15_c2048_g_log2m_s0", 0),
    ("ladder", "Qt_s15_c2048_k_allm_s0", 0),
    # eviction on the longer traces of AIME (2026-11-27; rows 21 and 24): the
    # greedy traces run 7k-29k tokens, so a window of 5888 throws away much
    # more than on MATH500, and the reasoning refers back to earlier results.
    # On the batched cache, each with its twin: set against cot_aime_fast_g_oscar2
    # (cot_aime_g_bf16 8/10 and cot_aime_g_oscar2 7/10 one token per step).
    # About 70-90 minutes each; 10 questions tell apart 15 % or more (row 17)
    ("cot", "aime", "fast_g_oscar2"),
    ("cot", "aime", "fast_w5888_g_log2"),
    ("cot", "aime", "fast_c5888_g_log2m"),
    # the cap by the signal against the sliding window at smaller caps
    # (2026-11-27; rows 21 and 24). At 5888 the two came out equal on MATH500
    # (18/20 each, -0.2% [-2.7, +2.3]). A smaller cap takes more away: the
    # window loses the question itself after about 1.8k generated tokens, the
    # signal keeps what was read. 2048 first (16-17 of the 20 questions pass
    # it), then 1024. Batched cache, about an hour each; set against
    # cot_fast_g_oscar2 and cot_g_bf16
    ("cot", "math500", "fast_w2048_g_log2"),
    ("cot", "math500", "fast_c2048_g_log2m"),
    ("cot", "math500", "fast_w1024_g_log2"),
    ("cot", "math500", "fast_c1024_g_log2m"),
    # span 15 with K@4 on the official data (2026-11-27; row 21): it was 80/80
    # on the third-party set, and the three references are there on the
    # official set (2-bit 0.838, K@4 0.988, BF16 0.988). About 21 minutes
    ("ladder", "Lr_o_c2048_s15_ck4", 0),
    # K@4 on a fixed pool ranked by the mass signal, nothing evicted
    # (2026-11-27; rows 19 and 22): by position a pool of 450 or 1024 was
    # worth no more than 2-bit on the ladder (0.850 and 0.850); the signal has
    # only been tried with a cap so far. The same pool sizes as pos<W>, to set
    # against Lr_pos450 / Lr_pos1024 (0.850) and Lr_every (0.912). The cap
    # prefix only turns the prefill read on, nothing reaches 10^9 (checked on
    # the CPU: 0 tokens evicted). About 21 minutes each
    ("ladder", "Lr_c1000000000_mb450", 0),
    ("ladder", "Lr_c1000000000_mb1024", 0),
    # RULER's other five tasks on Llama (2026-11-27; row 25): vt, cwe, fwe, qa_1,
    # qa_2 made with NVIDIA/RULER's own generator for the Llama tokenizer (the
    # word list and essays local; SQuAD 2.0 dev and HotpotQA dev distractor
    # from ModelScope), 100 items each. Rall_ takes all five, 20 each, raw
    # completion as Lr_. The question of row 25: where a cap holds (vt and qa
    # read a few passages) and where it fails by design (cwe and fwe count
    # words over the whole input). About 25 minutes each
    ("ladder", "Lr_Rall_bf16", 0),
    ("ladder", "Lr_Rall_base", 0),
    ("ladder", "Lr_Rall_c2048_s15_ck4", 0),
    ("ladder", "Lr_Rall_w2048_k4", 0),
    ("ladder", "Lr_Rall_c8192_s15_ck4", 0),
    ("ladder", "Lr_Rall_c2048_rsnapkv_ck4", 0),
    ("ladder", "Lr_Rall_c2048_rh2o_ck4", 0),
    ("ladder", "Lr_Rall_c2048_s15_rsnapkv_ck4", 0),
    ("ladder", "Lr_Rall_k4", 0),
    # H2O's and SnapKV's rules on NIAH (2026-11-27; row 15), against the
    # signal's 0.738 without a span and 1.000 with 15 neighbours
    ("ladder", "Lr_c2048_rsnapkv_ck4", 0),
    ("ladder", "Lr_c2048_rh2o_ck4", 0),
    ("ladder", "Lr_c2048_s15_rsnapkv_ck4", 0),
    # K@4 with V@2 on the thinking model, nothing evicted (2026-11-27; rows 21
    # and 26). There 4-bit (K@4, V@4) and K@16 V@2 reason shortly and the 2-bit
    # runs long on the uuid items; so does the recipe that keeps the needles at
    # K@4 with V@2. This one tells whether V@2 next to K@4 is the trigger, or
    # the eviction is. About an hour if the reasoning stays short
    ("ladder", "Qt_k42_s0", 0),
    # H2O's and SnapKV's rules where the generation is long (2026-11-27; row
    # 15). There the rules differ in kind: SnapKV's score is frozen at the
    # prefill and what is generated outranks the prompt, H2O's never forgets
    # a read and gives a fifth of the cap to the newest tokens, the signal is
    # re-ranked every step. MATH500 with the cap of 2048 and no span, against
    # cot_fast_c2048_g_log2m (the two cot arms) and cot_fast_w2048_g_log2; the
    # thinking retrieval with the full recipe (span 15, K@4), against
    # lad_Qt_s15_c2048_k_allm_s0 (the two Qt arms)
    ("cot", "math500", "fast_c2048_rsnapkv_g_log2m"),
    ("cot", "math500", "fast_c2048_rh2o_g_log2m"),
    ("ladder", "Qt_rsnapkv_s15_c2048_k_allm_s0", 0),
    ("ladder", "Qt_rh2o_s15_c2048_k_allm_s0", 0),
    # the same K@4 V@2 question on the two hard subtasks only (2026-11-27):
    # Rhard_ takes single_3 (uuid values) and multikey_3 (four chained keys),
    # ten each on the official data, where the 2-bit and the full recipe
    # reason to the cap. Fifteen minutes if the reasoning stays short, two
    # and a half hours if it does not; the 80-item Qt_k42_s0 comes later
    ("ladder", "Qt_Rhard_k42_s0", 0),
    # and the fix that follows if it does (2026-11-27): the full recipe with
    # V@4 on what is left as well as K@4 (k_allmkv), on the same hard subset,
    # then on all 80 items. The K@16 V@2 and the K@4 V@4 runs reason shortly
    # there; if V@2 next to K@4 is what keeps the model checking, this one
    # should stop it
    ("ladder", "Qt_Rhard_s15_c2048_k_allmkv_s0", 0),
    ("ladder", "Qt_s15_c2048_k_allmkv_s0", 0),
    # the span branch, run again on the fixed code (2026-11-27 15:45). It used
    # to evict every live token outside the seed neighbourhoods whenever the
    # cap asked for anything, so that on a long generation the selection made
    # at the prefill collapsed at the first step past the window (the thinking
    # recipe: 1700 tokens kept after the prefill, 600 after 500 generated,
    # multi-value 1/10); at the prefill it had left the cap unfilled (Llama
    # kept about 950 of the 1728 it may). The three runs that measured it,
    # again; the tags carry _r1 so the earlier results stay
    ("ladder", "Qt_s15_c2048_k_allm_s0_r1", 0),
    ("ladder", "Qt_s15_c2048_g_log2m_s0_r1", 0),
    ("ladder", "Lr_c2048_s15_ck4_r1", 0),
]



def entry(spec: tuple) -> dict:
    kind = spec[0]
    if kind == "cot":
        name = f"cot_{spec[2]}" if spec[1] == "math500" else f"cot_{spec[1]}_{spec[2]}"
        return {"name": name, "done": f"results/a_phase/.done_{name}",
                "log": f"logs/{name}.log", "kind": spec}
    if kind == "cotm":                        # ("cotm", model, arm): cot on
        name = f"cot_{spec[1]}_{spec[2]}"     # another reasoning model
        return {"name": name, "done": f"results/a_phase/.done_{name}",
                "log": f"logs/{name}.log", "kind": spec}
    if kind == "insight_lite":
        task = spec[1]
        name = f"insight_lite_{task}"
        return {"name": name, "done": f"results/insight_reads/.done_{task}_lite",
                "log": f"logs/insight_{task}_lite.log", "kind": spec}
    if kind == "insight_sig":
        # ("insight_sig", task): the lite log with, every 256 steps, a snapshot
        # of the candidate read signals for every token (DARTKV_REFINE_SIGNAL),
        # a token being read when any layer and head reads it
        task = spec[1]
        name = f"insight_sig_{task}"
        return {"name": name, "done": f"results/insight_reads/.done_{task}_sig",
                "log": f"logs/{name}.log", "kind": spec}
    if kind == "longbench":
        name = f"lb_{spec[1]}"
        return {"name": name, "done": f"results/longbench_q/.done_{name}",
                "log": f"logs/{name}.log", "kind": spec}
    kind, cfg, seed = spec
    name = f"lad_{cfg}" + (f"_seed{seed}" if seed else "")
    return {"name": name, "done": f"results/diag_oscar/.done_{name}",
            "log": f"logs/{name}.log", "kind": spec}


def queue(e: dict, gpu: int) -> None:
    kind, spec = e["kind"][0], e["kind"]
    env = dict(os.environ)
    if kind == "cot":
        env["COT_TASK"] = spec[1]
        subprocess.run(["bash", "scripts/queue_cot.sh", str(gpu), spec[2]],
                       cwd=ROOT, env=env, check=True, capture_output=True)
        return
    if kind == "cotm":
        env["COT_MODEL"] = spec[1]
        env["COT_N"] = env.get("COT_N", "50")   # the premise check wants 50 questions
        subprocess.run(["bash", "scripts/queue_cot.sh", str(gpu), spec[2]],
                       cwd=ROOT, env=env, check=True, capture_output=True)
        return
    if kind == "longbench":
        rot = "configs/oscar/llama31_8b_wikitext_official.pt"
        base = (f"{PY} -u -I scripts/run_bench.py --model /mnt/new1t/models/Meta-Llama-3.1-8B-Instruct "
                "--task longbench --datasets gov_report qmsum --n 20 --seed 0 --greedy "
                f"--param-dtype bf16 --phase A --out results/longbench_q --oscar-k-rot {rot} --oscar-v-rot {rot}")
        o2 = ("--method oscar_refine --bits 2 --official-config --oscar-sink 64 --oscar-recent 256 "
              "--oscar-refine-topk 0")
        arms = {"bf16": "--method full",
                "oscar2": o2,
                "oscar4": "--method oscar_recent --bits 4 --official-config --oscar-sink 64 --oscar-recent 256",
                "b1024_age": o2 + " --oscar-refine-bits 4 --oscar-refine-scope k --oscar-refine-keep topb "
                               "--oscar-refine-budget 1024 --oscar-refine-score age"}
        # 0-bit (2026-11-26, row 21), named as in the cot and ladder queues:
        # e<R>_<arm> drops a middle token not read for R steps; e<R>p<W>_<arm>
        # also decides at the end of the prefill, from what the last W
        # positions of the prompt read. The name's prefix is taken off and its
        # switches go in front of the command, with the rest of the
        # environment. k_all: K@4 on every token that is still there
        arms["k_all"] = (o2 + " --oscar-refine-bits 4 --oscar-refine-scope k --oscar-refine-keep topb "
                         "--oscar-refine-budget 1000000000 --oscar-refine-score age")
        arm, pre = spec[1], ""
        head, sep, tail = spec[1].partition("_")
        if sep and head.startswith("e") and head[1:].partition("p")[0].isdigit():
            r, has_p, w = head[1:].partition("p")
            pre = f"DARTKV_REFINE_EVICT={r} "
            if has_p:
                pre += f"DARTKV_REFINE_EVICT_PREFILL={w or 64} "
            arm = tail
        m = json.loads(MANIFEST.read_text())
        m["tasks"].append({
            "name": e["name"], "gpu": int(gpu),
            "command": ("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DARTKV_TMAX=85 DARTKV_TRESUME=78 "
                        "DARTKV_TINTRA=86 DARTKV_TINTRA_RESUME=84 DARTKV_COOLDOWN=0 " + pre + base + " "
                        + arms[arm] + f" --tag {e['name']}"),
            "log": e["log"], "done": e["done"]})
        tmp = MANIFEST.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, MANIFEST)
        return
    if kind == "ladder":
        env["SEED"] = str(spec[2])
        subprocess.run(["bash", "scripts/queue_ladder.sh", str(gpu), spec[1]],
                       cwd=ROOT, env=env, check=True, capture_output=True)
        return
    if kind == "insight_sig":
        task = spec[1]
        m = json.loads(MANIFEST.read_text())
        m["tasks"].append({
            "name": e["name"], "gpu": int(gpu),
            "command": ("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DARTKV_TMAX=85 DARTKV_TRESUME=78 "
                        "DARTKV_TINTRA=86 DARTKV_TINTRA_RESUME=84 DARTKV_COOLDOWN=0 "
                        "DARTKV_REFINE_SIGNAL=256 DARTKV_REFINE_HOT=heads "
                        "INSIGHT_LITE=1 INSIGHT_TAG=_sig INSIGHT_SEED=0 "
                        f"bash scripts/run_insight.sh {task}"),
            "log": e["log"], "done": e["done"]})
        tmp = MANIFEST.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, MANIFEST)
        return
    task = spec[1]
    m = json.loads(MANIFEST.read_text())
    m["tasks"].append({
        "name": e["name"], "gpu": int(gpu),
        "command": ("DARTKV_TMAX=85 DARTKV_TRESUME=78 DARTKV_TINTRA=86 DARTKV_TINTRA_RESUME=84 "
                    "INSIGHT_LITE=1 INSIGHT_TAG=_lite INSIGHT_SEED=0 "
                    f"bash scripts/run_insight.sh {task}"),
        "log": e["log"], "done": e["done"]})
    tmp = MANIFEST.with_suffix(".json.tmp")     # the watchdog re-reads the file
    tmp.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, MANIFEST)                   # swap it in whole


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gpu", type=int)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    # one writer at a time: the patrol and (if it refills itself) the
    # scheduler both come here, and each does read-modify-write
    lock = (ROOT / "configs" / ".queue_patrol.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    names = {t["name"] for t in json.loads(MANIFEST.read_text())["tasks"]}
    for spec in OPEN:
        e = entry(spec)
        if e["name"] in names or (ROOT / e["done"]).exists():
            continue
        if args.dry:
            print(f"would queue {e['name']} on GPU{args.gpu}")
        else:
            queue(e, args.gpu)
            print(f"queued {e['name']} on GPU{args.gpu}")
        return
    print("后备清单已用完")


if __name__ == "__main__":
    sys.exit(main())
