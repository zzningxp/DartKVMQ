"""Unified benchmark runner: model x method x task -> JSON in results/.

Design:
  - model loaded once (bf16, cuda1 via CUDA_VISIBLE_DEVICES from caller)
  - per sample: FRESH method instance + CompressedCache (methods own per-run
    state), chat-templated prompt, model.generate, task.score
  - sampling presets per model family (paper-recommended decoding), CLI
    overrides win
"""
from __future__ import annotations

import gc
import json
import os
import pathlib
import signal
import sys
import time

import torch

from .cache.compressed import CompressedCache
from .methods.full import FullMethod
from .methods.kivi import KiviMethod
from .methods.kvarn import KvarnMethod
from .methods.pmkvq import PmKvqMethod
from .methods.pmkvq_seg import PmKvqSegMethod
from .methods.pmkvq_read import ReadAwareSegMethod
from .methods.pmkvq_official import PmKvqOfficialMethod
from .methods.tq_kivi import TqKiviMethod
from .methods.oscar import OscarMethod
from .methods.oscar_recent import OscarRecentMethod
from .methods.oscar_refine import OscarRefineMethod
from .methods.rdkv import RdkvMethod
from .methods.skvq import SkvqMethod
from .tasks.line_retrieval import LineRetrievalTask

# paper-recommended decoding per model family (KVarN App. D).
# key 'llama-3' (not 'llama-3.1') so local snapshot dirs like
# Meta-Llama-3___1-8B match too.
GEN_PRESETS: dict[str, dict] = {
    # r1 first: "deepseek-r1-distill-qwen-7b" must not fall through to
    # greedy default (the 2026-11-16 sampled run silently ran greedy
    # because no key matched — found via gen_kwargs in results)
    "deepseek-r1": dict(do_sample=True, temperature=0.6, top_p=0.95),
    "qwen3": dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20),
    "llama-3": dict(do_sample=True, temperature=0.6, top_p=0.9),
    "phi-4": dict(do_sample=False),
}

_TEMPLATE_DIR = pathlib.Path(__file__).parent / "chat_templates"


def ensure_chat_template(tokenizer):
    """Fill in the official chat template for snapshots that ship without
    one (our local ModelScope copy of Meta-Llama-3.1-8B-Instruct has a
    tokenizer_config.json stripped of chat_template; upstream has it).
    Keeps prompts byte-identical to HF/vLLM stacks."""
    if getattr(tokenizer, "chat_template", None) is not None:
        return
    name = (getattr(tokenizer, "name_or_path", "") or "").lower()
    if "llama-3" in name:
        tokenizer.chat_template = (_TEMPLATE_DIR
                                   / "llama-3.1.jinja").read_text()


def make_method(spec: str, bits: int = 2, group: int = 128, sink: int = 128,
                varn_iters: int = 8, bits_k: int | None = None,
                bits_v: int | None = None, rtn_quantile: float = 0.0,
                budget: int = 1024, window: int = 128, skvq_clip: float = 0.92,
                skvq_fp8: bool = False, reorder_file: str | None = None,
                requant_mode: str = "cascade", init_bits: int = 16,
                min_bits: int = 2, shrink: str = "layer",
                kv_split: bool = False, min_bits_k: int = 4,
                min_bits_v: int = 2, v_codec: str = "rtn",
                v_oneshot: bool = False,
                shrink_frac: float = 0.25, k_axis: str = "token",
                oscar_rot: str = "configs/oscar/oscar_rot.pt",
                oscar_clip: float = 0.999, oscar_codec: str = "int2",
                oscar_k_clip: float = 0.96, oscar_v_clip: float = 0.92,
                oscar_k_bits: int | None = None,
                oscar_v_bits: int | None = None,
                oscar_refine_bits: int = 3, oscar_refine_topk: int = 256,
                oscar_refine_scope: str = "kv",
                oscar_refine_apply: bool = False,
                oscar_refine_hot_thr: float = 1e-3,
                oscar_refine_hot_lift: float = 32.0,
                oscar_refine_keep: str = "off", oscar_refine_cool: int = 256,
                oscar_refine_budget: int = 1024, oscar_refine_score: str = "age",
                oscar_refine_total: int = 0, oscar_refine_demote: str = "recover",
                oscar_refine_protect: str = "none",
                oscar_k_rot: str = "", oscar_v_rot: str = "",
                oscar_sink: int = 64, oscar_recent: int = 256,
                tq_k_rot: str = "d", tq_levels: str = "lm",
                kv_budget_mb: float = 8.0, pmkvq_sink: int = 1,
                pmkvq_window: int = 128,
                seg_g: int = 128, read_half_life: float = 0.0,
                read_damage: bool = False, read_invert: bool = False,
                uniform_depth: bool = False,
                beta: float = 1.0, evict: bool = False):
    """spec: full | kivi | kvarn | kvarn_h | skvq | rdkv
    (kvarn_h = Hadamard-only = KVarN w/o VarN, i.e. varn_iters=0 → scales
    collapse to 1; paper Tab.4 'Hadamard' row).
    bits_k/bits_v: K/V-only ablation overrides (default to bits).
    sink applies to kivi too (paper App. D: all quantized methods run the
    unified three-region layout S=128/G=128/R=128).
    rtn_quantile: KVarN percentile-range RTN (official KVARN_RTN_QUANTILE).
    budget: RDKV n — FP16-equivalent tokens per layer (paper budget axis).
    skvq extras: window W (sliding FP16 window; `group` doubles as the
    channel gsize), skvq_clip (unified clipping 0.91-0.97, official
    default 0.92), skvq_fp8 (e4m3 scale/zp storage), reorder_file
    (calibration reorder indices, see scripts/calibrate_skvq.py)."""
    bk = bits if bits_k is None else bits_k
    bv = bits if bits_v is None else bits_v
    if isinstance(bk, float) and bk == int(bk):
        bk = int(bk)
    if isinstance(bv, float) and bv == int(bv):
        bv = int(bv)
    if spec == "full":
        return FullMethod()
    if spec == "kivi":
        return KiviMethod(bits_k=bk, bits_v=bv, group_size=group,
                          sink_tokens=sink)
    if spec == "oscar_recent":
        # official-layout approximation (sink64/recent256, G=128, INT2,
        # token-wise clip 0.96/0.92, official RotationZoo files)
        return OscarRecentMethod(bits=int(bits), n_sink=oscar_sink,
                                 n_recent=oscar_recent, group=group,
                                 k_clip=oscar_k_clip, v_clip=oscar_v_clip,
                                 k_bits=oscar_k_bits, v_bits=oscar_v_bits,
                                 k_rot_path=oscar_k_rot,
                                 v_rot_path=oscar_v_rot)
    if spec == "oscar_refine":
        # OSCAR base plus a per-step log of what attention reads. With
        # refine_apply it is the StrataFlux-KV accuracy path (arXiv
        # 2611.08363 Sec. 3.3): the top-scoring tokens are re-scored and
        # re-weighted with a higher-bit copy; nothing is offloaded
        return OscarRefineMethod(bits=int(bits), n_sink=oscar_sink,
                                 n_recent=oscar_recent, group=group,
                                 k_clip=oscar_k_clip, v_clip=oscar_v_clip,
                                 k_bits=oscar_k_bits, v_bits=oscar_v_bits,
                                 k_rot_path=oscar_k_rot,
                                 v_rot_path=oscar_v_rot,
                                 refine_bits=oscar_refine_bits,
                                 refine_topk=oscar_refine_topk,
                                 refine_scope=oscar_refine_scope,
                                 refine_apply=oscar_refine_apply,
                                 refine_hot_thr=oscar_refine_hot_thr,
                                 refine_hot_lift=oscar_refine_hot_lift,
                                 refine_keep=oscar_refine_keep,
                                 refine_cool=oscar_refine_cool,
                                 refine_budget=oscar_refine_budget,
                                 refine_score=oscar_refine_score,
                                 refine_total=oscar_refine_total,
                                 refine_demote=oscar_refine_demote,
                                 refine_protect=oscar_refine_protect)
    if spec == "oscar":
        # faithful OSCAR reimpl (arXiv 2605.17757): data-driven rotations
        # from calibrate_oscar.py + per-token INT2 + percentile clip.
        # rot_file / clip via method_kw passthrough.
        return OscarMethod(bits=int(bits), group_size=group,
                           sink_tokens=sink, rot_file=oscar_rot,
                           clip_pct=oscar_clip, codec=oscar_codec)
    if spec == "tqkivi":
        # KIVI layout, TurboQuant codec (rotation+Lloyd-Max instead of
        # RTN) — quantizer-layer A/B (user request 2026-11-16). k_rot:
        # 'd' per-token K + head_dim rotation (default, QuaRot direction),
        # 'none' per-channel K + LM w/o rotation, 'token' = collapsed
        # negative control (mixes tokens, factcover 0.0)
        return TqKiviMethod(bits_k=bk, bits_v=bv, group_size=group,
                            sink_tokens=sink, k_rot=tq_k_rot, tq_levels=tq_levels)
    if spec == "kvarn":
        return KvarnMethod(bits_k=bk, bits_v=bv, group_size=group,
                           sink_tokens=sink, varn_iters=varn_iters,
                           rtn_quantile=rtn_quantile)
    if spec == "kvarn_h":
        return KvarnMethod(bits_k=bk, bits_v=bv, group_size=group,
                           sink_tokens=sink, varn_iters=0,
                           rtn_quantile=rtn_quantile)
    if spec == "skvq":
        return SkvqMethod(bits_k=bk, bits_v=bv, group_size=group,
                          window=window, sink_tokens=sink, clip=skvq_clip,
                          fp8_scales=skvq_fp8, reorder_file=reorder_file)
    if spec == "rdkv":
        return RdkvMethod(budget_tokens=budget)
    if spec == "pmkvq_official":
        # official runtime semantics: progressive fake-quant dense cache,
        # per-layer MB budget, window/sink policy (Phase A)
        return PmKvqOfficialMethod(budget_mb=kv_budget_mb,
                                   n_sink=pmkvq_sink,
                                   n_window=pmkvq_window,
                                   init_bits=init_bits,
                                   min_bits=min_bits, group=group)
    if spec == "pmkvq":
        # budget shares the RDKV n axis (fp16-equivalent tokens per
        # (layer,head)); requant_mode: cascade (official) | direct (E1);
        # init_bits: pin the middle at N bits from the start (E1 arm:
        # 'never enjoyed precision' control); min_bits: floor — paper
        # uses 2 for Qwen ({2,4}) and 4 for Llama ({4,8})
        return PmKvqMethod(budget_tokens=budget, requant_mode=requant_mode,
                           init_bits=init_bits, min_bits=min_bits)
    if spec in ("pmkvq_read", "pmkvq_input"):
        # input-aware schedule (user-named 2026-11-16; code id
        # pmkvq_read kept for result compatibility) + design-round-1
        # knobs: half_life (decayed use counts), damage (value x
        # quant-error ordering), invert (least-used first, CoT-direction
        # control), beta (early trigger), evict (0-bit rung unifying
        # RDKV eviction with the quant ladder)
        return ReadAwareSegMethod(budget_tokens=budget, init_bits=init_bits,
                                  min_bits=min_bits, shrink_frac=shrink_frac,
                                  k_axis=k_axis, seg_g=seg_g,
                                  n_window=window, half_life=read_half_life,
                                  damage=read_damage, invert=read_invert,
                                  uniform_depth=uniform_depth,
                                  beta=beta, evict=evict)
    if spec == "pmkvq_seg":
        # research variant: gradual (oldest/newest-first, shrink_frac)
        # degradation schedule + optional KIVI-style per-channel K axis
        return PmKvqSegMethod(budget_tokens=budget, init_bits=init_bits,
                              min_bits=min_bits, shrink=shrink,
                              shrink_frac=shrink_frac, k_axis=k_axis,
                              n_window=window, beta=beta, evict=evict,
                              kv_split=kv_split, min_bits_k=min_bits_k,
                              min_bits_v=min_bits_v, v_codec=v_codec,
                              v_oneshot=v_oneshot)
    raise ValueError(spec)


def gen_kwargs_for(model_id: str, overrides: dict | None = None):
    for key, kw in GEN_PRESETS.items():
        if key in model_id.lower():
            out = dict(kw)
            break
    else:
        out = dict(do_sample=False)
    if overrides:
        if overrides.get("greedy"):
            out = {"do_sample": False}
        else:
            out.update({k: v for k, v in overrides.items() if v is not None})
            if any(v is not None for v in overrides.values()):
                out["do_sample"] = True
    return out


def build_prompt(tokenizer, user_text: str,
                 enable_thinking: bool = False) -> str:
    """Chat-template the prompt. enable_thinking=False for Qwen3
    non-thinking evals (template inserts an empty <think> block); True
    for thinking-mode tasks (MATH500 on Qwen3). Other templates ignore
    the extra jinja variable."""
    ensure_chat_template(tokenizer)
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking)
    except TypeError:  # template signature without the kwarg
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True)


# chat-templated text already carries bos ({{- bos_token }} in the
# template); tokenizing with add_special_tokens=True would double it on
# Llama (Qwen adds no bos, hence unnoticed until Llama runs)
build_prompt.add_special_tokens = False


def _sentence_ends(tokenizer, ids: list) -> list:
    """Which tokens end a sentence: their text ends with . ? ! or a newline
    (2026-11-27). Read off the decoded text, not the vocabulary's symbols:
    a newline is "Ċ" there, and on the thinking model's multikey_3 items,
    where every needle ends in ".\n", the whole prompt then came out as one
    sentence of 32,567 tokens that could not go under any cap (found by a
    dump the same night). Rough on purpose (3.14 and Mr. split too); the
    method only needs to know where one sentence ends and the next begins."""
    toks = tokenizer.batch_decode([[i] for i in ids])
    return [t.endswith("\n") or t.rstrip()[-1:] in (".", "?", "!") for t in toks]


def _checkpoint_path(argv: list | None = None) -> str | None:
    """<out>/<tag>.partial.json of the run_bench.py process we are in: its
    --out and --tag are read off sys.argv (2026-11-27). None without them."""
    argv = sys.argv if argv is None else argv

    def opt(name):
        for i, a in enumerate(argv):
            if a == name and i + 1 < len(argv):
                return argv[i + 1]
            if a.startswith(name + "="):
                return a[len(name) + 1:]
        return None
    out, tag = opt("--out"), opt("--tag")
    return os.path.join(out, f"{tag}.partial.json") if out and tag else None


def _write_checkpoint(path: str, records: list, info: dict) -> None:
    """What a run has done so far, for one that is stopped before the end
    (the user's rule of 2026-11-27: a run whose result can be predicted is
    stopped, and what it did until then is kept). Over the same file, whole."""
    if not records:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    info = dict({"stopped": None}, **info, done=len(records),
                acc=sum(bool(r["correct"]) for r in records) / len(records),
                gen_len=[int(r["n_gen_tokens"]) for r in records])
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump({"summary": info, "records": records}, f, indent=1, default=str)
    os.replace(tmp, path)


def _stop_on_sigterm(path: str, state) -> None:
    """SIGTERM keeps what is done (path, from state()) and exits with 128 +
    the signal, as a process that is simply terminated would."""
    def on_term(signum, frame):
        try:
            records, info = state()
            _write_checkpoint(path, records, dict(info, stopped={
                "signal": signum, "at": time.strftime("%Y-%m-%d %H:%M:%S")}))
            print(f"  stopped by signal {signum} after {len(records)} items; "
                  f"kept in {path}", flush=True)
        finally:
            os._exit(128 + signum)
    signal.signal(signal.SIGTERM, on_term)


def run_task(model, tokenizer, task, method_spec: str, n: int,
             max_new: int, gen_over: dict | None = None, seed: int = 0,
             method_kw: dict | None = None, log_every: int = 10,
             prompter=None, skip_layers: int = 0,
             prefill_raw: bool = True, phase: str = "B",
             official_config: bool = False, param_dtype: str = "fp32",
             repeats: int = 1, protect: str = "none"):
    device = model.device
    gen_kw = gen_kwargs_for(model.config._name_or_path, gen_over)
    method_kw = method_kw or {}
    prompter = prompter or build_prompt
    samples = task.samples(n)
    if repeats and repeats > 1:
        # official AIME protocol: `repeats` responses per problem with
        # seed = seed + rep (paper: 16 responses)
        samples = [{**s, "_rep": r} for r in range(repeats) for s in samples]
    records = []
    n_oom = 0
    n_protect: list[int] = []
    t0 = time.time()
    ckpt = _checkpoint_path()
    if ckpt:
        _stop_on_sigterm(ckpt, lambda: (records, {
            "task": task.name, "method": method_spec, "of": len(samples),
            "wall_s": time.time() - t0}))

    def checkpoint() -> None:
        if ckpt:
            _write_checkpoint(ckpt, records, {
                "task": task.name, "method": method_spec, "of": len(samples),
                "wall_s": time.time() - t0})
    last_bits = None
    for i, s in enumerate(samples):
        rep = s.get("_rep", 0)
        torch.manual_seed(seed + rep)
        method = make_method(method_spec, **method_kw)
        cache = CompressedCache(method, model_config=model.config,
                                skip_layers=skip_layers,
                                prefill_raw=prefill_raw)
        text = prompter(tokenizer, s["prompt"])
        # let a task's scorer know whether the template opened a <think>
        # block (RULER: an unclosed block at the cap is an unfinished answer)
        s["_prompt_tail"] = text[-32:]
        special = getattr(prompter, "add_special_tokens", True)
        if protect != "none" and hasattr(task, "protect_spans") \
                and hasattr(method, "set_protect"):
            # dataset oracle: the task names the spans whose tokens get the
            # finer copy; token indices come from the tokenizer's offsets
            spans = task.protect_spans(s, text, protect)
            if spans:
                offs = tokenizer(text, return_offsets_mapping=True,
                                 add_special_tokens=special)["offset_mapping"]
                method.set_protect([
                    i for i, (a, b) in enumerate(offs)
                    if any(a < e and st < b for st, e in spans)])
                n_protect.append(sum(1 for a, b in offs
                                     if any(a < e and st < b
                                            for st, e in spans)))
        enc = tokenizer(text, return_tensors="pt",
                        add_special_tokens=special).to(device)
        if getattr(method, "refine_evict_sentence", False) \
                and hasattr(method, "set_sentence_ends"):
            # which tokens end a sentence: for keeping whole sentences under
            # the cap (DARTKV_REFINE_EVICT_SENTENCE, 2026-11-27)
            method.set_sentence_ends(_sentence_ends(tokenizer, enc.input_ids[0].tolist()))
        n_in = enc.input_ids.shape[1]
        try:
            with torch.no_grad():
                gkw = dict(gen_kw)
                out = model.generate(**enc, past_key_values=cache,
                                     max_new_tokens=max_new, **gkw)
        except torch.OutOfMemoryError as e:
            n_oom += 1
            print(f"  [{i + 1}/{n}] CUDA OOM — sample skipped "
                  f"({n_oom} so far); peak {torch.cuda.max_memory_allocated()
                                          / 2**30:.1f} GiB, reserved "
                  f"{torch.cuda.memory_reserved() / 2**30:.1f} GiB; "
                  f"{str(e).splitlines()[0][:160] if str(e) else e}",
                  flush=True)
            # `method` owns the dense K/V buffers, so dropping only `cache`
            # leaves them alive and empty_cache() cannot reclaim them
            # (2026-11-23: Llama-8B 32k OOM'd on every sample after the
            # first because the failed sample's cache stayed resident).
            del cache, method
            gc.collect()
            torch.cuda.empty_cache()
            continue
        except RuntimeError as e:  # cublas/SDPA surface OOM as RuntimeError
            if "out of memory" not in str(e).lower():
                raise
            n_oom += 1
            print(f"  [{i + 1}/{n}] CUDA OOM (RuntimeError) — sample skipped "
                  f"({n_oom} so far)", flush=True)
            del cache, method
            gc.collect()
            torch.cuda.empty_cache()
            continue
        gen = tokenizer.decode(out[0][n_in:], skip_special_tokens=True)
        sc = task.score(s, gen)
        prefill_attention = ("raw" if (cache.prefill_raw
                                       and not cache.chunked_prefill)
                             else "dequant")
        records.append({"i": i, "rep": s.get("_rep", 0),
                        "meta": s["meta"], "answer": s["answer"],
                        "pred": sc["pred"], "correct": sc["correct"],
                        "n_prompt_tokens": n_in,
                        "n_gen_tokens": int(out.shape[1] - n_in),
                        "method_stats": method.stats(),
                        # full text: enables offline re-judging with the
                        # paper's scorer without re-running (2026-11-16;
                        # the old 80-char cap made saved runs unjudgeable)
                        "gen_text": gen,
                        "prefill_attention": prefill_attention,
                        "chunked_prefill": bool(cache.chunked_prefill), **sc})
        last_bits = method.bits_report()
        # Drop every reference to this sample's cache before the next one:
        # `out.past_key_values` points at the same cache object and `method`
        # owns the dense K/V buffers, so either reference alone keeps the
        # whole 32k cache resident through the next prefill (2026-11-23).
        del out, cache, method
        gc.collect()
        torch.cuda.empty_cache()
        if (i + 1) % log_every == 0:
            acc = sum(r["correct"] for r in records) / len(records)
            print(f"  [{i + 1}/{n}] acc={acc:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            checkpoint()                         # kept if the run is stopped here
    if ckpt and os.path.exists(ckpt):
        os.remove(ckpt)                          # the whole run is saved below
    acc = sum(r["correct"] for r in records) / max(1, len(records))
    summary = {"task": task.name, "method": method_spec,
               "method_kw": method_kw, "n": n, "max_new": max_new,
               "skip_layers": skip_layers,
               "phase": phase, "official_config": official_config,
               "evaluation_framework": "hf_sdpa",
               "param_dtype": param_dtype,
               "prefill_attention": (records[-1].get("prefill_attention")
                                     if records else None),
               "chunked_prefill": any(r.get("chunked_prefill")
                                      for r in records),
               "gen_kwargs": {k: v for k, v in gen_kw.items()},
               "acc": acc, "n_oom": n_oom, "n_scored": len(records),
               "wall_s": time.time() - t0}
    if records and "loose" in records[0]:  # IFEval: loose prompt-level acc
        summary["acc_loose"] = (sum(r["loose"] for r in records)
                                / max(1, len(records)))
    if records and "finished" in records[0]:
        # RULER with a thinking model: acc above is strict (answer after
        # </think>); finish_rate and gen length show the cost that accuracy
        # hides when the cap cuts the think block (2026-11-23)
        gl = sorted(r["n_gen_tokens"] for r in records)
        summary["acc_loose"] = (sum(r.get("correct_loose", r["correct"])
                                    for r in records) / len(records))
        if "partial" in records[0]:
            # RULER's own score: multi-answer items count by the fraction
            # of references found; `acc` above is the all-references rate
            summary["acc_partial"] = (sum(r["partial"] for r in records)
                                      / len(records))
        summary["finish_rate"] = sum(r["finished"] for r in records) / len(records)
        summary["gen_len_median"] = gl[len(gl) // 2]
        summary["gen_len_p90"] = gl[min(len(gl) - 1, int(0.9 * len(gl)))]
        summary["n_hit_cap"] = sum(r["n_gen_tokens"] >= max_new
                                   for r in records)
        keeps = [k for k in (((r.get("method_stats") or {}).get("refine")
                             or {}).get("keep") for r in records) if k]
        if keeps:
            # cost of the keep ladder / the oracle over the run: what share
            # of the quantized middle served its K from the refined copy
            ends = [k["kept_frac_end"] for k in keeps
                    if k.get("kept_frac_end") is not None]
            peaks = [k["kept_frac_peak"] for k in keeps
                     if k.get("kept_frac_peak") is not None]
            summary["keep"] = {
                "mode": keeps[-1].get("mode"), "protect": keeps[-1].get("protect"),
                "protect_tokens_mean": (sum(n_protect) / len(n_protect)
                                        if n_protect else None),
                "kept_frac_end": sum(ends) / len(ends) if ends else None,
                "kept_frac_peak": max(peaks) if peaks else None}
    # last sample's method instance holds the actual run stats (e.g. RDKV
    # retention/bpe are only known after compression); captured per sample
    # because the method is now released right after use (2026-11-23).
    bits = last_bits or {"bpe_k": None, "bpe_v": None,
                         "fp16_eq_tokens_per_head": None}
    # per-run aggregate bpe from per-sample middle hists (the method is
    # rebuilt per sample, so bits_report() alone reflects ONLY the last
    # sample — a short last sample masks real degradation; found while
    # auditing the ud arms 2026-11-17)
    tot_b = tot_t = 0
    for r in records:
        h = (r.get("method_stats") or {}).get("middle_tokens_by_bits") or {}
        for b, n in h.items():
            tot_b += int(b) * n
            tot_t += n
    if tot_t:
        bits = dict(bits, bpe_k_avg_middle=tot_b / tot_t)
    # effective BPE at the run's actual mean context length (audit 2026-11-20)
    from .quant.accounting import effective_bpe
    if records:
        mean_t = sum(r["n_prompt_tokens"] + r["n_gen_tokens"]
                     for r in records) / len(records)
        bits = dict(bits, mean_total_tokens=mean_t,
                    effective_bpe=effective_bpe(
                        bits.get("payload_bpw"), bits.get("metadata_bpw"),
                        bits.get("protection_tokens"), mean_t))
    return {"summary": summary, "bits_report": bits, "records": records}


def save_report(report, model_id: str, out_dir: str, tag: str | None = None):
    os.makedirs(out_dir, exist_ok=True)
    if tag:
        name = tag
    else:
        m = model_id.split("/")[-1]
        name = f"{m}__{report['summary']['method']}__{report['summary']['task']}"
        mk = report["summary"].get("method_kw") or {}
        if mk.get("bits"):
            name += f"__k{mk['bits']}v{mk['bits']}"
    path = os.path.join(out_dir, f"{name}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(f"saved {path}")
    return path
