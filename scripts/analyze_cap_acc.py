"""Accuracy under a fixed generation cap, rescored from the stored traces.

Under greedy decoding a run with a smaller cap generates the same first
tokens, so the accuracy a run would have had under a cap c is read off the
stored trace: cut it at c tokens and score the cut text with the task's own
scorer. Nothing is re-run on the GPU.

Per run: the questions answered right as recorded, and for each cap the
traces that end within it and the questions answered right at it (a cut
trace is right only if it already holds the answer). Paired counts against
the reference run (the shortest name holding `g_bf16`).

  python scripts/analyze_cap_acc.py results/a_phase/cot_g_*.json results/a_phase/cot_k_*.json
  python scripts/analyze_cap_acc.py --task aime results/a_phase/cot_aime_*.json --caps 8192 16384 24576
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def scorer(task: str):
    if task in ("aime", "gpqa"):
        from dartkv.tasks.aime import AimeTask
        from dartkv.tasks.gpqa import GpqaTask
        return AimeTask.score if task == "aime" else GpqaTask.score
    import dartkv.tasks.math500 as M

    orig, cache = M._answers_equal, {}       # the cut traces repeat their answers

    def cached(pred, answer):
        if (pred, answer) not in cache:
            cache[(pred, answer)] = orig(pred, answer)
        return cache[(pred, answer)]

    M._answers_equal = cached
    return M.MATH500Task.score


def load(path: str, tok, caps: list, score) -> dict:
    by = {}
    for r in json.load(open(path)).get("records") or []:
        ids = tok(r["gen_text"], add_special_tokens=False).input_ids
        sample = {"answer": r["answer"], "meta": r.get("meta") or {}}
        cut = {c: bool(score(sample, tok.decode(ids[:c]))["correct"]) for c in caps}
        key = str((r.get("meta") or {}).get("unique_id", r.get("i")))
        by[key] = (len(ids), bool(r["correct"]), cut)     # length, right as recorded, right when cut
    return {"run": pathlib.Path(path).stem, "by": by}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["math500", "aime", "gpqa"], default="math500")
    ap.add_argument("--caps", type=int, nargs="+", default=[6144, 8192, 12288])
    ap.add_argument("--model", default="/mnt/new1t/models/Qwen3-4B-Thinking-2507")
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    files = [f for pat in args.files for f in sorted(glob.glob(pat))]
    if not files:
        print("no records")
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    score = scorer(args.task)
    runs = [load(f, tok, args.caps, score) for f in files]
    bf = [r for r in runs if "g_bf16" in r["run"]]
    ref = min(bf, key=lambda r: len(r["run"])) if bf else runs[0]
    caps = args.caps

    print(f"生成上限固定时的准确率：把每条已存的推理按上限截断后重新评分（{args.task}，参照组 {ref['run']}）。"
          "写完 = 推理长度不超过上限；对 = 截断后的文本按任务自己的评分能得分。")
    print("")
    print("| 组 | 题数 | 不截断 | " + " | ".join(f"{c}：写完 / 对" for c in caps) + " |")
    print("|---|---:|---:|" + "---|" * len(caps))
    for r in runs:
        rows = list(r["by"].values())
        cells = [f"{sum(l <= c for l, _, _ in rows)} / {sum(cut[c] for _, _, cut in rows)}" for c in caps]
        print(f"| {r['run']} | {len(rows)} | {sum(ok for _, ok, _ in rows)} | " + " | ".join(cells) + " |")
    for other in runs:
        if other is ref:
            continue
        keys = sorted(set(other["by"]) & set(ref["by"]))
        if not keys:
            continue
        cells = [f"{c}: {sum(other['by'][k][2][c] and not ref['by'][k][2][c] for k in keys)}"
                 f"/{sum(ref['by'][k][2][c] and not other['by'][k][2][c] for k in keys)}" for c in caps]
        print(f"- {other['run']} 对 {ref['run']}，仅该组对 / 仅参照对：" + "，".join(cells))
    print("")
    print("（不截断 = 结果文件里记录的对错；截断后仍得分的，是答案在思考过程中已经写过一遍的题）")


if __name__ == "__main__":
    main()
