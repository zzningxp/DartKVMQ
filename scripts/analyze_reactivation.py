"""Three kinds of tokens by their activation history (reading logs of the
insight runs, token-level hot set = attention mass >= `hot_lift` x uniform):

  never     never activated in the run
  always    activated on at least 90 % of the steps since its first activation
  on and    the rest: activated at some steps, quiet on others
  off

A re-activation is an activation that follows at least g quiet steps. The
counts are pooled over the samples of a dataset; the shares are medians
over the samples.

  python scripts/analyze_reactivation.py results/insight_reads/insight_*.json
"""
from __future__ import annotations

import glob
import json
import pathlib
import statistics as st
import sys
from collections import defaultdict

import torch

GAPS = (1, 4, 16, 64, 256, 1024)


def sample(dump: str) -> dict | None:
    x = torch.load(dump, weights_only=False)
    tk = x.get("token")
    if not tk or "n" not in tk:
        return None                     # per-layer log only (old basis)
    steps, gaps = int(x["steps"]), [int(g) for g in x["gaps"]]
    n, first = tk["n"], tk["first"]
    ever = n > 0
    span = (steps - 1 - first.clamp_min(0)).float() + 1     # steps it could be hot
    always = ever & (n.float() >= 0.9 * span)
    last = tk["last"]
    quiet = steps - 1 - last                       # quiet steps when the run ends
    out = {"steps": steps, "t": int(n.numel()), "act": int(n.sum()),
           "never": float((~ever).float().mean()),
           "always": float(always.float().mean()),
           "on_off": float((ever & ~always).float().mean()),
           "hot_step": float(tk["hot_frac"].mean()) if len(tk["hot_frac"]) else 0.0,
           "returns": {g: int(tk["returns"][i]) for i, g in enumerate(gaps)},
           "still": {g: int((ever & (quiet >= g)).sum()) for g in gaps}}
    return out


def main():
    files = [f for pat in sys.argv[1:] for f in sorted(glob.glob(pat))]
    per = defaultdict(list)
    for f in files:
        path = pathlib.Path(f)
        for r in json.load(open(f)).get("records") or []:
            dump = (((r.get("method_stats") or {}).get("refine") or {})
                    .get("dump"))
            if not dump or not pathlib.Path(dump).exists():
                continue
            s = sample(dump)
            if s is None:
                continue
            ds = str((r.get("meta") or {}).get("dataset") or path.stem.split("__")[0][8:])
            per[ds].append(s)
    if not per:
        print("no token-level reading logs found")
        return
    print("| 任务 | 样本 | 步数（中位） | 从未被激活 | 一直被激活 | 时断时续 | 每步被激活占比 "
          "| 回访占全部激活：≥16 / ≥64 / ≥256 / ≥1024 步安静后 | 冷却满 64 / 256 / 1024 步后又被激活的比例 |")
    print("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for ds, ss in per.items():
        act = sum(s["act"] for s in ss)
        ret = {g: sum(s["returns"].get(g, 0) for s in ss) for g in GAPS}
        still = {g: sum(s["still"].get(g, 0) for s in ss) for g in GAPS}
        # P(activated again | quiet for >= g): returns after >= g quiet steps
        # over those plus the tokens still that quiet when the run ends
        risk = lambda g: (100 * ret[g] / (ret[g] + still[g])           # noqa: E731
                          if ret[g] + still[g] else float("nan"))
        med = lambda k: st.median([s[k] for s in ss])                  # noqa: E731
        share = lambda g: (100 * ret[g] / act) if act else float("nan")   # noqa: E731
        print(f"| {ds} | {len(ss)} | {med('steps'):.0f} | {100 * med('never'):.1f}% | "
              f"{100 * med('always'):.2f}% | {100 * med('on_off'):.1f}% | {100 * med('hot_step'):.2f}% | "
              f"{share(16):.1f}% / {share(64):.1f}% / {share(256):.1f}% / {share(1024):.1f}% | "
              f"{risk(64):.1f}% / {risk(256):.1f}% / {risk(1024):.1f}% |")


if __name__ == "__main__":
    main()
