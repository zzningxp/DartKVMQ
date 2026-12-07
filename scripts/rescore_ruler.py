"""Re-score saved RULER runs offline (gen_text is always archived).

Applies the strict thinking-aware rule and RULER's per-reference partial
credit, so runs produced before those rules existed need no re-run. Writes
`rescored` into each file in place.

  python scripts/rescore_ruler.py --thinking results/diag_oscar/*_s4k.json
  python scripts/rescore_ruler.py results/diag_oscar/ruler32k_llama_*.json
"""
import argparse, glob, json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dartkv.tasks.ruler_niah import RulerNiahTask  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--thinking", action="store_true",
                help="the model answers inside a <think> block (Qwen3-Thinking)")
a = ap.parse_args()

files = [f for pat in a.files for f in sorted(glob.glob(pat))]
for f in files:
    d = json.load(open(f)); rs = d["records"]
    for r in rs:
        r["_prompt_tail"] = "assistant\n<think>\n" if a.thinking else "assistant\n\n"
        sc = RulerNiahTask.score(r, r["gen_text"])
        r.update({k: sc[k] for k in ("correct", "correct_loose", "partial", "finished", "pred")})
    n = len(rs)
    s = d["summary"]
    s["rescored"] = {"acc": sum(r["correct"] for r in rs) / n,
                     "acc_partial": sum(r["partial"] for r in rs) / n,
                     "acc_loose": sum(r["correct_loose"] for r in rs) / n,
                     "finish_rate": sum(r["finished"] for r in rs) / n}
    print(f"{pathlib.Path(f).name:46s} 全对率={s['rescored']['acc']:.3f}  "
          f"按答案比例={s['rescored']['acc_partial']:.3f}  "
          f"答完率={s['rescored']['finish_rate']:.3f}")
    json.dump(d, open(f, "w"))
