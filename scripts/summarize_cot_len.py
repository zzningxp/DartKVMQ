"""Greedy long-reasoning runs, paired by question (scripts/queue_cot.sh).

Under greedy decoding a question's trace is the model's own, so the length
difference between two runs of the same question is the quantizer's. The
first file whose name holds ``g_bf16`` (or the file given with ``--ref``)
is the reference; every other file is compared with it on the questions
the two share.

  python scripts/summarize_cot_len.py results/a_phase/cot_g_*.json
"""
from __future__ import annotations

import glob
import json
import math
import pathlib
import re
import statistics as st
import sys

NEAR = 0.02          # a length ratio within 2 % counts as "about the same"


def load(path: str) -> dict:
    d = {"run": pathlib.Path(path).stem, "n": 0, "right": 0, "by": {},
         "cap": 0, "keep": []}
    for r in json.load(open(path)).get("records") or []:
        key = str((r.get("meta") or {}).get("unique_id", r.get("i")))
        d["by"][key] = (bool(r["correct"]), int(r["n_gen_tokens"]))
        k = (((r.get("method_stats") or {}).get("refine") or {}).get("keep"))
        if k and k.get("kept_frac_end") is not None:
            d["keep"].append((k["kept_frac_end"], k.get("kept_frac_peak")))
    d["n"] = len(d["by"])
    d["right"] = sum(c for c, _ in d["by"].values())
    return d


def med(xs):
    return st.median(xs) if xs else None


def compare(arm: dict, ref: dict, cap: int | None) -> list[str]:
    keys = sorted(set(arm["by"]) & set(ref["by"]))
    if not keys:
        return [f"| {arm['run']} | 0 | — | — | — | — | — | — | — |"]
    la = [arm["by"][k][1] for k in keys]
    lr = [ref["by"][k][1] for k in keys]
    ratios = [a / max(r, 1) for a, r in zip(la, lr)]
    longer = sum(x > 1 + NEAR for x in ratios)
    shorter = sum(x < 1 - NEAR for x in ratios)
    same = len(ratios) - longer - shorter
    logr = [math.log(x) for x in ratios]
    only_ref = sum(ref["by"][k][0] and not arm["by"][k][0] for k in keys)
    only_arm = sum(arm["by"][k][0] and not ref["by"][k][0] for k in keys)
    hit = sum(x >= cap for x in la) if cap else None
    if arm["keep"]:
        kept = (f"{100 * med([k[0] for k in arm['keep']]):.2f}% / "
                f"{100 * max(k[1] or 0 for k in arm['keep']):.2f}%")
    else:
        kept = "—"
    return [f"| {arm['run']} | {len(keys)} | {arm['right']}/{arm['n']} | "
            f"{med(la):.0f} | {hit if hit is not None else '—'} | "
            f"{longer} / {same} / {shorter} | {med(ratios):.3f} | "
            f"{st.mean(logr):+.3f} | {only_ref} / {only_arm} | {kept} |"]


def prefix(run: str) -> str:
    """The task a run belongs to: everything before its arm name. The
    eviction prefixes of queue_cot.sh (c5888_, w5888_, e1024_, s15_, h_)
    are part of the arm, so the run stays with its un-prefixed twins."""
    m = re.search(r"_g_|_k_|_c\d|_w\d|_e\d|_s\d|_h_", run)
    return run[:m.start()] if m else run


def main():
    argv = sys.argv[1:]
    refs = [argv[i + 1] for i, a in enumerate(argv) if a == "--ref" and i + 1 < len(argv)]
    args = [a for i, a in enumerate(argv)
            if not a.startswith("--") and (i == 0 or argv[i - 1] != "--ref")]
    files = [f for pat in args for f in sorted(glob.glob(pat))]
    runs = [load(f) for f in files] + [load(f) for f in refs]
    if not runs:
        print("no records")
        return
    caps = {pathlib.Path(f).stem: (json.load(open(f)).get("summary") or {}).get("max_new")
            for f in files + refs}
    groups = sorted({prefix(r["run"]) for r in runs})
    blocks = []
    for g in groups:
        members = [r for r in runs if prefix(r["run"]) == g]
        given = [r for r in members if pathlib.Path(r["run"]).name
                 in [pathlib.Path(f).stem for f in refs]]
        ref = given[0] if given else next(
            (r for r in members if "g_bf16" in r["run"]), members[0])
        cap = caps.get(ref["run"])
        head = [f"参照组：{ref['run']}（{ref['right']}/{ref['n']} 对，"
                f"生成长度中位 {med([n for _, n in ref['by'].values()]):.0f}，"
                f"命中上限 {sum(n >= cap for _, n in ref['by'].values()) if cap else '—'}）", ""]
        table = []
        if any(r is not ref for r in members):
            table = ["| 组 | 配对题数 | 对 | 生成长度 中位 | 命中上限 | 相对参照：更长 / 相近 / 更短 "
                     "| 配对长度比 中位 | 对数比 均值 | 仅参照对 / 仅该组对 | K 被保的 token 占比 末 / 峰 |",
                     "|---|---:|---:|---:|---:|---|---:|---:|---|---|"]
            table += [line for r in members if r is not ref for line in compare(r, ref, cap)]
        blocks.append("\n".join(head + table))
    print("\n\n".join(blocks))
    print("")
    print("（配对长度比 = 该组生成长度 / 参照组生成长度，逐题；相近 = 比值在 1±2% 内；"
          "命中上限 = 生成到长度上限的题数；最后一列只对带 K@4 保留的组有值，"
          "是被保 token 占量化中段的比例，逐样本取中位 / 取最大）")


if __name__ == "__main__":
    main()
