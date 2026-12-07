"""Signal study: does a token's own past tell whether it will be activated
again, better than how long it has been quiet?

Reading logs with the activation timeline (INSIGHT_LITE=1 runs of
scripts/run_insight.sh: every activation saved as token, step, lift).
An activation is a step on which the token is hot (attention mass >=
`hot_lift` x uniform, averaged over layers and KV heads).

A decision instance is an activation followed by at least G quiet steps:
at that moment a "quiet for G steps => demote" rule would demote the token.
The label is whether the token is activated again later.

  back       activated again after the G quiet steps
  still      still quiet when the run ends (label 0, a lower bound on
             "never back": the run may just have ended too early)

What is known at the decision time, and is tabulated against the label:

  returns    earlier returns of the same token after >= G quiet steps
  acts       activations of the token so far
  age        steps since its first activation
  prompt     whether the token belongs to the prompt

Instances are pooled over the samples of a run; the table is per run.

  python scripts/analyze_signal.py results/insight_reads/insight_*_lite.json
"""
from __future__ import annotations

import glob
import json
import pathlib
import sys

import torch

GAPS = (16, 64, 256, 1024)
ACT_BINS = ((1, 1), (2, 3), (4, 10 ** 9))
AGE_BINS = ((0, 63), (64, 255), (256, 1023), (1024, 10 ** 9))


def instances(tok: torch.Tensor, step: torch.Tensor, steps: int, G: int) -> dict:
    """Decision instances of one sample for the quiet threshold G.

    tok, step: one row per activation, any order. Returns the rows that are
    activations followed by >= G quiet steps, with what was known then.
    """
    order = torch.argsort(tok * (steps + 1) + step)     # by token, then step
    tok, step = tok[order].long(), step[order].long()
    n = tok.numel()
    same = torch.zeros(n, dtype=torch.bool)             # same token as the row above
    same[1:] = tok[1:] == tok[:-1]
    nxt = torch.full((n,), -1, dtype=torch.long)        # next activation step
    nxt[:-1][same[1:]] = step[1:][same[1:]]
    gap_prev = torch.full((n,), -1, dtype=torch.long)   # quiet steps before this activation
    gap_prev[1:][same[1:]] = (step[1:] - step[:-1] - 1)[same[1:]]
    returned = gap_prev >= G                            # this activation was a return
    # per-token running values: rows of one token are contiguous
    starts = (~same).nonzero().flatten()                # first row of each token
    idx = torch.arange(n)
    grp = torch.searchsorted(starts, idx, right=True) - 1
    r_all = returned.long().cumsum(0)
    base = r_all[starts] - returned[starts].long()      # returns before the token's first row
    k_all = idx - starts[grp] + 1                       # activations so far
    first = step[starts][grp]
    back = (nxt >= 0) & (nxt - step - 1 >= G)
    still = (nxt < 0) & (steps - 1 - step >= G)
    keep = back | still
    return {"y": back[keep], "tok": tok[keep], "returns": (r_all - base[grp])[keep],
            "acts": k_all[keep], "age": (step - first)[keep]}


def sample_rows(dump: str, n_prompt: int) -> dict | None:
    x = torch.load(dump, weights_only=False)
    tl = x.get("tl")
    if not tl or not tl["tok"].numel():
        return None
    out = {}
    for G in GAPS:
        r = instances(tl["tok"], tl["step"], int(x["steps"]), G)
        r["prompt"] = r["tok"] < n_prompt
        out[G] = r
    return out


def rate(pos: torch.Tensor, sel: torch.Tensor) -> str:
    n = int(sel.sum())
    return f"{100 * float(pos[sel].float().mean()):.1f}%（{int(pos[sel].sum())}/{n}）" if n else "—"


def report(runs: dict) -> str:
    lines = []
    add = lines.append
    add("一个 token 安静满 G 步时，“安静 G 步就压”的规则会压它。下表是这类时刻之后它又被激活的比例，"
        "按当时已知的信息分开。标 0 的里有运行结束才截断的，所以比例是下界。")
    add("")
    for name, per in runs.items():
        add(f"### {name}（{per['n']} 个样本）")
        add("")
        add("| G | 之后又被激活 | 之前没有回访过 | 之前回访过 | 激活次数 1 / 2–3 / ≥4 "
            "| 距首次激活 <64 / 64–255 / 256–1023 / ≥1024 步 | 在 prompt 里 / 在生成里 |")
        add("|---|---:|---:|---:|---|---|---|")
        for G in GAPS:
            y = torch.cat([r[G]["y"] for r in per["rows"]])
            ret = torch.cat([r[G]["returns"] for r in per["rows"]])
            acts = torch.cat([r[G]["acts"] for r in per["rows"]])
            age = torch.cat([r[G]["age"] for r in per["rows"]])
            pr = torch.cat([r[G]["prompt"] for r in per["rows"]])
            a = " / ".join(rate(y, (acts >= lo) & (acts <= hi)) for lo, hi in ACT_BINS)
            g = " / ".join(rate(y, (age >= lo) & (age <= hi)) for lo, hi in AGE_BINS)
            add(f"| {G} | {rate(y, torch.ones_like(y))} | {rate(y, ret == 0)} | {rate(y, ret > 0)} "
                f"| {a} | {g} | {rate(y, pr)} / {rate(y, ~pr)} |")
        add("")
    return "\n".join(lines)


def main():
    files = [f for pat in sys.argv[1:] for f in sorted(glob.glob(pat))]
    runs: dict = {}
    for f in files:
        path = pathlib.Path(f)
        for r in json.load(open(f)).get("records") or []:
            dump = (((r.get("method_stats") or {}).get("refine") or {}).get("dump"))
            if not dump or not pathlib.Path(dump).exists():
                continue
            rows = sample_rows(dump, int(r.get("n_prompt_tokens") or 0))
            if rows is None:
                continue
            ds = str((r.get("meta") or {}).get("dataset") or path.stem.replace("insight_", ""))
            run = runs.setdefault(ds, {"n": 0, "rows": []})
            run["n"] += 1
            run["rows"].append(rows)
    if not runs:
        print("没有带激活时间线的读取记录（需要 INSIGHT_LITE=1 的运行）")
        return
    print(report(runs))


if __name__ == "__main__":
    main()
