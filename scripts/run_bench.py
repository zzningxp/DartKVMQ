"""Benchmark CLI.

Examples (always run with CUDA_VISIBLE_DEVICES=1, HF mirror):
  python scripts/run_bench.py --model Qwen/Qwen3-4B --method kvarn \
      --task line_retrieval --lines 100 200 300 400 500 600 --n 100
  python scripts/run_bench.py --model Qwen/Qwen3-4B --method full \
      --task line_retrieval --lines 100 200 --n 20 --tag pilot
"""
import argparse
import os
import pathlib
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # never Hugging Face: local files only, or ModelScope by hand
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
# eager attention at long contexts needs the fp32 softmax tile + weights to
# coexist; expandable segments avoids fragmentation OOM
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from dartkv.bench import run_task, save_report, build_prompt  # noqa: E402
from dartkv.tasks.ifeval import IFEvalTask  # noqa: E402
from dartkv.tasks.line_retrieval import LineRetrievalTask  # noqa: E402


class RawPrompter:
    """Bypass the chat template (paper prompts may be raw completions)."""

    add_special_tokens = True  # raw text: let the tokenizer add bos

    def __call__(self, tokenizer, user_text):
        return user_text


class ChatPrompter:

    add_special_tokens = False  # template already emits bos_token

    def __init__(self, enable_thinking: bool = False,
                 close_think: bool = False):
        self.enable_thinking = enable_thinking
        # a thinking model answering without thinking: the template opens a
        # <think> block, close it at once so the answer starts here
        self.close_think = close_think

    def __call__(self, tokenizer, user_text):
        text = build_prompt(tokenizer, user_text,
                            enable_thinking=self.enable_thinking)
        if self.close_think and not text.rstrip().endswith("</think>"):
            text = text.rstrip()
            if not text.endswith("<think>"):
                text += "<think>"
            text += "</think>\n\n"
        return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", default="full",
                    choices=["full", "kivi", "kvarn", "kvarn_h", "skvq",
                             "rdkv", "pmkvq", "pmkvq_seg", "pmkvq_read", "pmkvq_input",
                             "tqkivi", "oscar", "oscar_recent",
                             "oscar_refine",
                             "pmkvq_official"])
    ap.add_argument("--requant-mode", default="cascade",
                    choices=["cascade", "direct"],
                    help="pmkvq only: official code-domain halving ladder "
                         "vs direct re-quantize from kept fp16 source (E1)")
    ap.add_argument("--init-bits", type=int, default=16,
                    help="pmkvq only: pin middle bits from the start "
                         "(E1 'never enjoyed precision' arm)")
    ap.add_argument("--min-bits", type=int, default=2,
                    help="pmkvq only: bit floor (paper: 2 for Qwen, "
                         "4 for Llama)")
    ap.add_argument("--shrink", default="layer",
                    choices=["layer", "oldest", "newest"],
                    help="pmkvq_seg only: degradation schedule (F3)")
    ap.add_argument("--shrink-frac", type=float, default=0.25,
                    help="pmkvq_seg only: fraction of middle tokens halved "
                         "per trigger event")
    ap.add_argument("--k-axis", default="token",
                    choices=["token", "channel"],
                    help="pmkvq_seg only: K quantization axis (F1)")
    ap.add_argument("--seg-g", type=int, default=128,
                    help="pmkvq_seg/read: segment size cap (finer = finer "
                         "degradation granularity)")
    ap.add_argument("--oscar-rot", default="configs/oscar/oscar_rot.pt",
                    help="oscar: rotation .pt from calibrate_oscar.py")
    ap.add_argument("--oscar-k-rot", default="", help="oscar_recent: K rotation")
    ap.add_argument("--oscar-v-rot", default="", help="oscar_recent: V rotation")
    ap.add_argument("--oscar-sink", type=int, default=64,
                    help="oscar_recent: raw prefix tokens (official 64)")
    ap.add_argument("--oscar-recent", type=int, default=256,
                    help="oscar_recent: raw recent tokens (official 256)")
    ap.add_argument("--oscar-codec", default="int2", choices=["int2", "tq"],
                    help="oscar: backend after the rotation — 'int2' paper "
                         "backend or 'tq' (norm+Lloyd-Max, our law)")
    ap.add_argument("--oscar-clip", type=float, default=0.999,
                    help="oscar: percentile clip")
    ap.add_argument("--oscar-k-clip", type=float, default=0.96,
                    help="oscar_recent: K token-wise clip (official 0.96)")
    ap.add_argument("--oscar-v-clip", type=float, default=0.92,
                    help="oscar_recent: V token-wise clip (official 0.92)")
    ap.add_argument("--oscar-k-bits", type=int, default=None,
                    help="oscar_recent: K middle bit width (default: --bits)")
    ap.add_argument("--oscar-v-bits", type=int, default=None,
                    help="oscar_recent: V middle bit width (default: --bits)")
    ap.add_argument("--oscar-refine-bits", type=int, default=3,
                    help="oscar_refine (StrataFlux-KV accuracy path): bit width of "
                         "the refined copy; 0 turns refinement off")
    ap.add_argument("--oscar-refine-topk", type=int, default=256,
                    help="oscar_refine: tokens re-scored per layer and KV head "
                         "at each decode step; 0 keeps only the token-level hot "
                         "set (no per-layer log) for the keep ladder")
    ap.add_argument("--oscar-refine-scope", default="kv", choices=["kv", "k"],
                    help="oscar_refine: refine K and V or only K")
    ap.add_argument("--oscar-refine-apply", action="store_true",
                    help="oscar_refine: actually refine the top-k tokens (StrataFlux "
                         "path). Off by default: the run only logs what attention reads "
                         "and is identical to plain oscar_recent")
    ap.add_argument("--oscar-refine-hot-thr", type=float, default=1e-3,
                    help="oscar_refine: a token is hot in a step when its attention mass "
                         "(max over the query heads of its KV head) exceeds this")
    ap.add_argument("--oscar-refine-hot-lift", type=float, default=32.0,
                    help="oscar_refine: token-level hot set: a token is hot when its mean "
                         "attention mass per (layer, KV head) is this many times the "
                         "uniform level of the step")
    ap.add_argument("--oscar-refine-keep", default="off",
                    choices=["off", "first", "every", "cool", "drop", "topb", "price"],
                    help="oscar_refine write-side ladder: the K of the hot tokens is "
                         "served from the refined copy. first: decided once at the "
                         "first decode step; every: once hot, kept for good; cool: "
                         "kept while hot, back to the base bits after --oscar-refine-cool "
                         "quiet steps and served again if hot again; drop: the same but "
                         "irreversible, as when the finer copy has been freed; topb: the "
                         "--oscar-refine-budget hottest of the quantized part, by "
                         "--oscar-refine-score; price: the unit-price rule, every token "
                         "enters kept and past the quota (DARTKV_REFINE_EVICT_CAP) the "
                         "cheapest of 4->2, 2->0, 4->0 goes (DARTKV_REFINE_LAM)")
    ap.add_argument("--oscar-refine-protect", default="none",
                    choices=["none", "target", "all"],
                    help="oscar_refine dataset oracle: the K of the tokens the task "
                         "names comes from the refined copy. RULER: target = the "
                         "needle holding the answer, all = every needle")
    ap.add_argument("--oscar-refine-budget", type=int, default=1024,
                    help="oscar_refine keep=topb: how many tokens the budget holds at the "
                         "refined width. Nothing is compressed until the quantized part is "
                         "longer than this; past it the coldest tokens by --oscar-refine-score "
                         "go to the base bits and a token that heats up again comes back")
    ap.add_argument("--oscar-refine-score", default="age", choices=["age", "ema", "mass", "pos"],
                    help="oscar_refine keep=topb: what ranks the tokens once the budget is "
                         "full. age: time since the token was last hot; ema: its attention "
                         "mass with an exponential decay whose time scale is "
                         "--oscar-refine-cool steps (no threshold); pos: the newest "
                         "positions first, by position and not by reads")
    ap.add_argument("--oscar-refine-total", type=int, default=0,
                    help="oscar_refine keep=topb: a total budget instead of a token count: "
                         "the memory of this many tokens at the base bits (K alone refined). "
                         "Nothing is compressed up to two thirds of it; past that "
                         "2 x (total - length) tokens stay refined. 0: off")
    ap.add_argument("--oscar-refine-demote", default="recover",
                    choices=["recover", "discard"],
                    help="oscar_refine keep=topb: discard = a token that lost its place "
                         "never comes back, as when its refined copy has been freed; "
                         "recover = it comes back as soon as it is hot again")
    ap.add_argument("--oscar-refine-cool", type=int, default=256,
                    help="oscar_refine: quiet steps after which a kept token goes back "
                         "to the base bits (keep=cool)")
    ap.add_argument("--tq-k-rot", default="d", choices=["d", "none", "token", "channel-rtn"],
                    help="tqkivi K axis: 'd' per-token + head_dim rotation, "
                         "'none' per-channel + LM no rotation, 'token' "
                         "per-channel + token-axis rotation (negative ctrl)")
    ap.add_argument("--tq-levels", default="lm", choices=["lm", "uniform"],
                    help="tqkivi: lm codebook or uniform RTN levels after rotation")
    ap.add_argument("--read-half-life", type=float, default=0.0,
                    help="pmkvq_read: decay half-life in decode steps for "
                         "the read counter (0 = raw cumulative reads)")
    ap.add_argument("--read-damage", action="store_true",
                    help="pmkvq_read: order by remaining-value x quant-"
                         "error instead of raw reads")
    ap.add_argument("--read-invert", action="store_true",
                    help="pmkvq_read: degrade LEAST-read first (protect "
                         "re-read anchors; CoT-direction control)")
    ap.add_argument("--uniform-depth", action="store_true",
                    help="pmkvq_input: spread before deepening — within a "
                         "bits tier degrade most-used first, but no segment "
                         "drops a second rung until all dropped one")
    ap.add_argument("--kv-split", action="store_true",
                    help="pmkvq_seg: K/V differentiated degradation — "
                         "spend V's width first, K only after V hits its "
                         "floor (2026-11-17 attribution-driven design)")
    ap.add_argument("--min-bits-k", type=int, default=4,
                    help="pmkvq_seg kv-split: K's minimum width")
    ap.add_argument("--min-bits-v", type=int, default=2,
                    help="pmkvq_seg kv-split: V's minimum width")
    ap.add_argument("--v-oneshot", action="store_true",
                    help="pmkvq_seg kv-split tq: V rides fp16 and jumps "
                         "directly to its floor on first trigger (avoids "
                         "the non-nested-levels chained requant tax)")
    ap.add_argument("--v-codec", default="rtn", choices=["rtn", "tq"],
                    help="pmkvq_seg kv-split: V quantizer — rtn uniform or "
                         "tq (rotation+Lloyd-Max; the 2-bit codebook law)")
    ap.add_argument("--beta", type=float, default=1.0,
                    help="pmkvq_seg/read: trigger at beta*budget "
                         "(proactive scheduling; 1.0 = reactive)")
    ap.add_argument("--evict", action="store_true",
                    help="pmkvq_seg/read: 0-bit rung (drop segments) when "
                         "the ladder floor still exceeds budget")
    ap.add_argument("--pmkvq-lam", default=None,
                    help="lambda scales .pt from calibrate_pmkvq_lam.py; "
                         "applies official smooth-attention weight surgery "
                         "k_proj/=lam, q_proj*=lam before the run")
    ap.add_argument("--pmkvq-lam-alpha", type=float, default=0.5)
    ap.add_argument("--gpqa-variant", default="diamond",
                    choices=["diamond", "main"])
    ap.add_argument("--gpqa-num-examples", type=int, default=None,
                    help="restrict GPQA to N examples (simple-evals rng.sample)")
    ap.add_argument("--aime-official", default=None,
                    help="Phase A: path to external/PM-KVQ/datasets/aime "
                         "(I/II .tex + answers.csv)")
    ap.add_argument("--task", default="line_retrieval",
                    choices=["line_retrieval", "ifeval", "longbench",
                             "math500", "gsm8k", "fail_exam", "aime",
                             "gpqa", "ruler_niah"])
    ap.add_argument("--datasets", type=str, nargs="+", default=None,
                    help="longbench dataset names (default: EN16)")
    ap.add_argument("--max-len", type=int, default=32768,
                    help="longbench middle-truncation token budget")
    ap.add_argument("--lines", type=int, nargs="+",
                    default=[100, 200, 300, 400, 500, 600])
    ap.add_argument("--ruler-length", type=int, default=32768,
                    help="RULER-NIAH context length (32768/131072)")
    ap.add_argument("--exam", default="multikey",
                    choices=["multikey", "chain", "wordfreq", "advline",
                             "midneedle", "factcover"],
                    help="fail_exam exam type (see tasks/fail_exam.py)")
    ap.add_argument("--exam-size", type=int, nargs="+", default=[100],
                    help="multikey keys / wordfreq words / advline lines")
    ap.add_argument("--pos", type=float, nargs="+", default=[0.5],
                    help="midneedle: needle depth fraction (0.05 head / "
                         "0.5 middle / 0.95 tail)")
    ap.add_argument("--chain-hops", type=int, nargs="+",
                    default=[1, 2, 4, 8],
                    help="chain exam: chain lengths to sweep")
    ap.add_argument("--adv", type=int, default=5,
                    help="advline: number of one-char-edit distractors")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--bits", type=float, default=2,
                    help="quant bits (SKVQ allows 1.5)")
    ap.add_argument("--bits-k", type=float, default=None,
                    help="bits for K only (ablation; defaults to --bits)")
    ap.add_argument("--bits-v", type=float, default=None,
                    help="bits for V only (ablation; defaults to --bits)")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--varn-iters", type=int, default=8)
    ap.add_argument("--skip-layers", type=int, default=0,
                    help="first+last N layers keep fp16 (boundary skip; "
                         "mirrors KVARN_BOUNDARY_SKIP_LAYERS / vLLM "
                         "kv_cache_dtype_skip_layers)")
    ap.add_argument("--rtn-quantile", type=float, default=0.0,
                    help="KVarN percentile-range RTN q (official "
                         "KVARN_RTN_QUANTILE; 0 = min/max like the paper)")
    ap.add_argument("--kv-budget-mb", type=float, default=8.0,
                    help="pmkvq_official: per-layer KV budget in MB "
                         "(paper Qwen-7B 2-bit: 8MB)")
    ap.add_argument("--pmkvq-sink", type=int, default=1,
                    help="pmkvq_official: sink tokens kept at 16-bit")
    ap.add_argument("--pmkvq-window", type=int, default=128,
                    help="pmkvq_official: sliding window tokens at 16-bit")
    ap.add_argument("--budget", type=int, default=1024,
                    help="RDKV budget n: FP16-equivalent tokens per layer "
                         "(paper axis {64,128,256,512,1024,2048})")
    ap.add_argument("--window", type=int, default=128,
                    help="SKVQ sliding FP16 window W (paper 128; 0 = off)")
    ap.add_argument("--skvq-clip", type=float, default=0.92,
                    help="SKVQ unified clipping (paper: 0.91-0.97)")
    ap.add_argument("--skvq-fp8", action="store_true",
                    help="SKVQ: store scale/zero in fp8 e4m3 (official "
                         "longbench configs)")
    ap.add_argument("--reorder-file", type=str, default=None,
                    help="SKVQ calibration reorder .pt (official format; "
                         "see scripts/calibrate_skvq.py). None = contiguous "
                         "channel groups (SKVQ w/o reorder ablation)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task-seed", type=int, default=20260604)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-chat", action="store_true",
                    help="raw completion prompt (skip chat template)")
    ap.add_argument("--prefill-raw", dest="prefill_raw", action="store_true",
                    default=True,
                    help="online methods: prefill attention on raw K/V "
                         "(official semantics); --no-prefill-raw restores "
                         "the legacy dequantized-prefill path")
    ap.add_argument("--no-prefill-raw", dest="prefill_raw",
                    action="store_false",
                    help="legacy path: prefill attention reads the "
                         "dequantized cache (results marked legacy)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="responses per sample with seed+rep (AIME paper: 16)")
    ap.add_argument("--param-dtype", default="fp32",
                    choices=["fp32", "fp16", "bf16"],
                    help="scale/zero dtype (A-phase: match the official "
                         "stack; default fp32 = historical results)")
    ap.add_argument("--phase", default="B", choices=["A", "B"],
                    help="A = strict paper reproduction config; "
                         "B = project protocol (default)")
    ap.add_argument("--official-config", action="store_true",
                    help="this run uses the official method configuration")
    ap.add_argument("--greedy", action="store_true",
                    help="force do_sample=False (true greedy)")
    ap.add_argument("--thinking", action="store_true",
                    help="Qwen3 thinking mode (MATH500/1c protocol); "
                         "default is non-thinking")
    ap.add_argument("--close-think", action="store_true",
                    help="thinking model without thinking: the chat template opens a "
                         "<think> block, close it at once so the answer starts in the "
                         "first generated token")
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["bfloat16", "float16", "float32"],
                    help="model load dtype (default bfloat16)")
    ap.add_argument("--attn", default="sdpa",
                    choices=["sdpa", "eager", "flex"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.greedy:
        gen_over = dict(temperature=None, top_p=None, top_k=None,
                        greedy=True)
    else:
        gen_over = dict(temperature=args.temperature, top_p=args.top_p,
                        top_k=args.top_k)
    prompter = RawPrompter() if args.no_chat else \
        ChatPrompter(enable_thinking=args.thinking,
                     close_think=args.close_think)

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map="cuda",
        attn_implementation=args.attn)
    model.eval()
    if args.pmkvq_lam:
        # official apply_smoothattention_rep port: per (layer, kv-head,
        # RoPE-pair) lam = max|K|^alpha; k_proj rows /= lam (pair channels
        # share via interleave), q_proj rows *= lam (GQA-expanded)
        rep_scales = [s ** args.pmkvq_lam_alpha
                      for s in torch.load(args.pmkvq_lam)]
        layers = model.model.layers
        assert len(rep_scales) == len(layers), \
            f"lam layers {len(rep_scales)} != model {len(layers)}"
        for sc, layer in zip(rep_scales, layers):
            sa = layer.self_attn
            scale = sc.to(sa.k_proj.weight.device).clamp(1e-4, 1e4)
            key_scale = scale.repeat(1, 1, 1, 2)            # [H,1,D]
            sa.k_proj.weight.data = sa.k_proj.weight.data \
                / key_scale.reshape(-1, 1)
            if sa.k_proj.bias is not None:
                sa.k_proj.bias.data = sa.k_proj.bias.data \
                    / key_scale.reshape(-1)
            q_scale = torch.repeat_interleave(
                key_scale, dim=1, repeats=sa.num_key_value_groups)
            sa.q_proj.weight.data = sa.q_proj.weight.data \
                * q_scale.reshape(-1, 1)
            if sa.q_proj.bias is not None:
                sa.q_proj.bias.data = sa.q_proj.bias.data \
                    * q_scale.reshape(-1)
        print(f"lambda surgery applied: {args.pmkvq_lam} "
              f"(alpha={args.pmkvq_lam_alpha})")
    from dartkv.quant.uniform import set_param_dtype
    set_param_dtype(args.param_dtype)
    print(f"model {args.model} on {model.device} "
          f"(param_dtype={args.param_dtype})")

    method_kw = dict(bits=args.bits, group=args.group, sink=args.sink,
                     varn_iters=args.varn_iters,
                     rtn_quantile=args.rtn_quantile, budget=args.budget,
                     window=args.window, skvq_clip=args.skvq_clip,
                     skvq_fp8=args.skvq_fp8, reorder_file=args.reorder_file,
                     requant_mode=args.requant_mode,
                     init_bits=args.init_bits,
                     min_bits=args.min_bits, shrink=args.shrink,
                     shrink_frac=args.shrink_frac, k_axis=args.k_axis,
                     seg_g=args.seg_g, kv_budget_mb=args.kv_budget_mb,
                     pmkvq_sink=args.pmkvq_sink,
                     pmkvq_window=args.pmkvq_window,
                     oscar_rot=args.oscar_rot,
                     oscar_k_rot=args.oscar_k_rot,
                     oscar_v_rot=args.oscar_v_rot,
                     oscar_sink=args.oscar_sink,
                     oscar_recent=args.oscar_recent,
                     oscar_k_clip=args.oscar_k_clip,
                     oscar_v_clip=args.oscar_v_clip,
                     oscar_k_bits=args.oscar_k_bits,
                     oscar_v_bits=args.oscar_v_bits,
                     oscar_refine_bits=args.oscar_refine_bits,
                     oscar_refine_topk=args.oscar_refine_topk,
                     oscar_refine_scope=args.oscar_refine_scope,
                     oscar_refine_apply=args.oscar_refine_apply,
                     oscar_refine_hot_thr=args.oscar_refine_hot_thr,
                     oscar_refine_hot_lift=args.oscar_refine_hot_lift,
                     oscar_refine_keep=args.oscar_refine_keep,
                     oscar_refine_cool=args.oscar_refine_cool,
                     oscar_refine_budget=args.oscar_refine_budget,
                     oscar_refine_score=args.oscar_refine_score,
                     oscar_refine_total=args.oscar_refine_total,
                     oscar_refine_demote=args.oscar_refine_demote,
                     oscar_refine_protect=args.oscar_refine_protect,
                     oscar_clip=args.oscar_clip, oscar_codec=args.oscar_codec, tq_k_rot=args.tq_k_rot, tq_levels=args.tq_levels,
                     read_half_life=args.read_half_life,
                     read_damage=args.read_damage, read_invert=args.read_invert,
                     uniform_depth=args.uniform_depth,
                     beta=args.beta, evict=args.evict,
                     kv_split=args.kv_split, min_bits_k=args.min_bits_k,
                     min_bits_v=args.min_bits_v, v_codec=args.v_codec, v_oneshot=args.v_oneshot)
    if args.bits_k is not None or args.bits_v is not None:
        # K/V asymmetric ablation: make_method takes bits (mean) for
        # dispatch; pass through explicit kwargs for methods that accept them
        bk = args.bits_k if args.bits_k is not None else args.bits
        bv = args.bits_v if args.bits_v is not None else args.bits
        method_kw = dict(bits=bk, bits_v=bv, bits_k=bk, group=args.group,
                         sink=args.sink, varn_iters=args.varn_iters,
                         rtn_quantile=args.rtn_quantile, budget=args.budget,
                         window=args.window, skvq_clip=args.skvq_clip,
                         skvq_fp8=args.skvq_fp8,
                         reorder_file=args.reorder_file,
                         requant_mode=args.requant_mode,
                         init_bits=args.init_bits,
                         min_bits=args.min_bits, shrink=args.shrink,
                         shrink_frac=args.shrink_frac,
                         k_axis=args.k_axis, seg_g=args.seg_g)
    out_dir = args.out or os.path.join("results", args.task)

    if args.task == "ifeval":
        runs = [("all", IFEvalTask())]
    elif args.task == "math500":
        from dartkv.tasks.math500 import MATH500Task
        runs = [("all", MATH500Task())]
        if args.max_new == 32:  # CLI default is line-retrieval's
            args.max_new = 8192  # paper: 8192 for Qwen3 thinking
    elif args.task == "aime":
        from dartkv.tasks.aime import AimeTask
        runs = [("2024", AimeTask(official_dir=args.aime_official))]
        if args.max_new == 32:
            args.max_new = 16384
    elif args.task == "gpqa":
        from dartkv.tasks.gpqa import GpqaTask
        runs = [("diamond", GpqaTask(
            variant=args.gpqa_variant,
            num_examples=args.gpqa_num_examples))]
        if args.max_new == 32:
            args.max_new = 32768
    elif args.task == "ruler_niah":
        from dartkv.tasks.ruler_niah import RulerNiahTask
        runs = [(f"L{args.ruler_length}",
                 RulerNiahTask(length=args.ruler_length))]
    elif args.task == "gsm8k":
        from dartkv.tasks.gsm8k import GSM8KTask
        runs = [("all", GSM8KTask())]
        if args.max_new == 32:
            args.max_new = 256  # benchmark.md Core protocol
    elif args.task == "longbench":
        from dartkv.tasks.longbench import EN16, LongBenchTask
        lb = []
        for ds in (args.datasets or EN16):
            t = LongBenchTask(dataset=ds, max_len=args.max_len)
            t.set_tokenizer(tok)
            lb.append((ds, t))
        runs = lb
    elif args.task == "fail_exam":
        from dartkv.tasks.fail_exam import (AdvLineRetrievalTask,
                                            ChainTrackingTask,
                                            FactCoverTask,
                                            MidNeedleTask,
                                            MultiKeyRetrievalTask,
                                            WordFreqTask)
        sd = args.task_seed
        if args.exam == "multikey":
            runs = [(f"multikey{s}", MultiKeyRetrievalTask(keys=s, seed=sd))
                    for s in args.exam_size]
        elif args.exam == "chain":
            runs = [(f"chain{h}", ChainTrackingTask(hops=h, seed=sd))
                    for h in args.chain_hops]
        elif args.exam == "wordfreq":
            runs = [(f"wordfreq{s}", WordFreqTask(words=s, seed=sd))
                    for s in args.exam_size]
        elif args.exam == "factcover":
            runs = [(f"factcover{s}", FactCoverTask(entries=s, seed=sd))
                    for s in args.exam_size]
        elif args.exam == "midneedle":
            runs = [(f"midneedle{L}p{p:g}",
                     MidNeedleTask(lines=L, pos=p, seed=sd))
                    for L in args.exam_size for p in args.pos]
        else:
            runs = [(f"advline{a}x{L}",
                     AdvLineRetrievalTask(lines=L, adv=a, seed=sd))
                    for L in args.exam_size for a in [args.adv]]
    else:
        runs = [(L, LineRetrievalTask(lines=L, seed=args.task_seed))
                for L in args.lines]

    for L, task in runs:
        print(f"== task={args.task} L={L} method={args.method} "
              f"n={args.n}", flush=True)
        max_new = (task.max_gen if args.task == "longbench"
                   else args.max_new)
        lb_prompter = (RawPrompter() if args.task == "longbench"
                       and not task.needs_chat else None)
        run_prompter = lb_prompter or prompter
        report = run_task(model, tok, task, args.method, n=args.n,
                          max_new=max_new, gen_over=gen_over,
                          seed=args.seed, method_kw=method_kw,
                          prompter=run_prompter,
                          skip_layers=args.skip_layers,
                          prefill_raw=args.prefill_raw,
                          phase=args.phase,
                          official_config=args.official_config,
                          param_dtype=args.param_dtype,
                          repeats=args.repeats,
                          protect=args.oscar_refine_protect)
        if args.task == "line_retrieval":
            report["summary"]["lines"] = L
        if args.task == "longbench":
            report["summary"]["dataset"] = L
        report["summary"]["model"] = args.model
        if args.tag:
            tag = f"{args.tag}__L{L}" if args.task == "line_retrieval" \
                else (f"{args.tag}__{L}" if args.task in ("longbench",
                                                          "fail_exam")
                      else args.tag)
        else:
            tag = f"{args.model.split('/')[-1]}__{args.method}__{args.task}"
            if args.method == "rdkv":
                tag += f"__n{args.budget}"
            elif args.method == "skvq":
                fmt = lambda x: int(x) if x == int(x) else x  # noqa: E731
                tag += (f"__k{fmt(args.bits_k or args.bits)}"
                        f"v{fmt(args.bits_v or args.bits)}"
                        f"w{args.window}g{args.group}"
                        f"{'rod' if args.reorder_file else ''}"
                        f"{'fp8' if args.skvq_fp8 else ''}"
                        f"c{args.skvq_clip}")
            elif args.method != "full":
                fmt = lambda x: int(x) if x == int(x) else x  # noqa: E731
                tag += f"__k{fmt(args.bits)}v{fmt(args.bits)}"
        save_report(report, args.model, out_dir, tag=tag)
        accs = [f"acc={report['summary']['acc']:.3f}"]
        if "acc_loose" in report["summary"]:
            accs.append(f"loose={report['summary']['acc_loose']:.3f}")
        print(f"   {' '.join(accs)}", flush=True)


if __name__ == "__main__":
    main()
