"""Summarisation on LongBench (scripts/queue_patrol.py, "longbench" arms).

Per run and dataset: the mean of the task's own score (the `score` field of
each record), the median generated tokens, and the difference against the
BF16 run of the same dataset. The results are one file per run and dataset
(`lb_<arm>__<dataset>.json`).

  python scripts/summarize_longbench.py results/longbench_q/lb_*.json
"""
from __future__ import annotations

import glob
import json
import pathlib
import statistics as st
import sys


def load(path: str) -> dict:
    d = json.load(open(path))
    run = pathlib.Path(path).stem
    run, _, file_ds = run.partition("__")     # one file per run and dataset
    by: dict = {}
    for r in d.get("records") or []:
        ds = str((r.get("meta") or {}).get("dataset") or file_ds or "?")
        b = by.setdefault(ds, {"score": [], "len": [], "keep": []})
        b["score"].append(float(r.get("score", r.get("correct", 0))))
        b["len"].append(int(r["n_gen_tokens"]))
        k = ((r.get("method_stats") or {}).get("refine") or {}).get("keep")
        if k and k.get("kept_frac_end") is not None:
            b["keep"].append(k["kept_frac_end"])
    return {"run": run, "by": by}


def main():
    files = [f for pat in sys.argv[1:] for f in sorted(glob.glob(pat))]
    runs = [load(f) for f in files]
    if not runs:
        print("no records")
        return
    bf = [r for r in runs if "bf16" in r["run"]] or runs[:1]
    print("| 组 | 数据集 | 题数 | 得分（任务自己的指标，越大越好） | 对 BF16 | 生成 token 中位 | K@4 被保占比 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for r in runs:
        for ds, b in sorted(r["by"].items()):
            # the BF16 run of the same dataset (the run itself when it is BF16)
            ref = next((x for x in bf if ds in x["by"]), r)
            mean = st.mean(b["score"])
            gap = "" if ref is r else f"{mean - st.mean(ref['by'][ds]['score']):+.4f}"
            keep = f"{100 * st.median(b['keep']):.2f}%" if b["keep"] else "—"
            print(f"| {r['run']} | {ds} | {len(b['score'])} | {mean:.4f} | {gap} | "
                  f"{st.median(b['len']):.0f} | {keep} |")


if __name__ == "__main__":
    main()
