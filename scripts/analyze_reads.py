"""Step 2 of the reading-pattern study: what a fixed window and a
"cold for g steps" rule would get wrong, measured on the reading log of
the insight runs (scripts/run_insight.sh, dumps written by oscar_refine).

Per sample (one dump), pooled over layers unless stated, then reported as
the median over the samples of a run:

  risk(g)      among the cool-downs that reached g steps, the share of
               tokens read again later. This is the cost of the rule
               "not read for g steps => demote".
  cooled(g)    share of (layer, token) pairs whose cool-down had reached g
               steps when the run ended: what such a rule could demote.
  older(W)     share of reads whose target is W or more positions back,
               by count and by attention mass. A recent window of width W
               cannot serve those reads.
  in_window    share of the (token, step) pairs inside a W-wide recent
               window that were actually read: how much of the window is
               spent on tokens nobody reads.
  later(t)     of the tokens read at least once by step t, the share read
               again after t (t at 25 / 50 / 75 % of the run).
  now / run    attention mass of the top 10% tokens per step, against the
               top 10% of the attention accumulated over the whole run.

A cool-down that is still running when generation ends counts as never
returned, so risk(g) is an upper bound late in a run.

  python scripts/analyze_reads.py results/insight_reads/insight_*.json
"""
from __future__ import annotations

import glob
import json
import math
import pathlib
import statistics as st
import sys

import torch

WINDOWS = (64, 128, 256, 512, 1024)


def _bin(width: int, n_bins: int) -> int:
    """First age bin holding ages >= width (bins are floor(log2(age)))."""
    return min(max(int(math.log2(width)), 1), n_bins - 1)


def sample_metrics(d: dict) -> dict:
    """Token-level history of the hot set (attention mass per (layer, KV
    head) >= `hot_lift` x uniform), falling back to the per-layer top-k
    union for dumps written before 2026-11-24."""
    steps, n_bins = d["steps"], d["age_bins"]
    gaps = [int(g) for g in d["gaps"]]
    layers = list(d["layers"].values())
    tk = d.get("token")
    out = {"steps": steps, "basis": "attention mass" if tk else "top-k union"}

    if tk:
        t = tk["n"].numel()
        n, first, last = tk["n"], tk["first"], tk["last"]
        ever = n > 0
        out["read_ever"] = float(ever.float().mean())
        for gi, g in enumerate(gaps):
            came = int(tk["returns"][gi])
            still = int((ever & (steps - 1 - last >= g)).sum())
            out[f"risk@{g}"] = came / (came + still) \
                if came + still else float("nan")
            out[f"cooled@{g}"] = still / t
        out["hot_step_share"] = float(tk["hot_frac"].mean())
        cnt, mss = tk["age_cnt"].double(), tk["age_mass"].double()
    else:
        ever = sum(int((lay["n_any"] > 0).sum()) for lay in layers)
        out["read_ever"] = ever / sum(lay["t"] for lay in layers)
        for gi, g in enumerate(gaps):
            came_back = sum(int(lay["returns_any"][gi]) for lay in layers)
            still = sum(int(((lay["n_any"] > 0)
                             & (steps - 1 - lay["last_any"] >= g)).sum())
                        for lay in layers)
            out[f"risk@{g}"] = came_back / (came_back + still) \
                if came_back + still else float("nan")
            out[f"cooled@{g}"] = still / sum(lay["t"] for lay in layers)
        cnt = sum(lay["age_cnt"] for lay in layers).double()
        mss = sum(lay["age_mass"] for lay in layers).double()

    # --- age of what is read ---------------------------------------------
    total = float(cnt.sum())
    for w in WINDOWS:
        b = _bin(w, n_bins)
        out[f"older@{w}"] = float(cnt[b:].sum() / total)
        out[f"older_mass@{w}"] = float(mss[b:].sum() / mss.sum())
        inside = sum(min(w, t + 1) for t in range(steps))
        outside = sum(max(0, t + 1 - w) for t in range(steps))
        out[f"in_window@{w}"] = float(cnt[:b].sum() / inside) if inside else float("nan")
        out[f"out_window@{w}"] = float(cnt[b:].sum() / outside) if outside else float("nan")
    out["age_hist"] = (cnt / total).tolist()

    # --- read again later? -------------------------------------------------
    firsts = [first] if tk else [lay["first_any"] for lay in layers]
    lasts = [last] if tk else [lay["last_any"] for lay in layers]
    evers = [ever] if tk else [lay["n_any"] > 0 for lay in layers]
    for frac in (0.25, 0.5, 0.75):
        t = int(frac * (steps - 1))
        read_by_t = sum(int((e & (f <= t)).sum()) for e, f in zip(evers, firsts))
        again = sum(int((e & (f <= t) & (la >= t)).sum())
                    for e, f, la in zip(evers, firsts, lasts))
        out[f"later@{int(frac * 100)}"] = again / read_by_t if read_by_t else float("nan")

    # --- concentration now vs over the run --------------------------------
    if layers:
        out["top10_now"] = st.mean([float(lay["series"]["top10"].mean())
                                    for lay in layers])
        g = d.get("q_per_kv") or 4      # mass per head sums to q_per_kv
        out["top10_now"] /= g
        cum = []
        for lay in layers:
            m = lay["mass_any"].double()
            k = max(1, m.numel() // 10)
            cum.append(float(m.topk(k).values.sum() / m.sum().clamp_min(1e-12)))
        out["top10_run"] = st.mean(cum)
    else:                           # lite log: token-level counters only
        out["top10_now"] = out["top10_run"] = float("nan")
    qs = [f for lay in layers for f in lay["series"]["qsim1"].tolist()
          if not math.isnan(f)]
    out["q_sim_lag1"] = st.median(qs) if qs else float("nan")
    return out


def load_run(path: str) -> dict:
    d = json.load(open(path))
    per = []
    for r in d.get("records", []):
        dump = ((r.get("method_stats") or {}).get("refine") or {}).get("dump")
        if dump and pathlib.Path(dump).exists():
            per.append(sample_metrics(torch.load(dump, weights_only=False)))
    if not per:
        return {}

    def med(key):
        vals = [p[key] for p in per
                if not isinstance(p[key], float) or not math.isnan(p[key])]
        return st.median(vals) if vals else float("nan")

    out = {"file": pathlib.Path(path).stem, "n": len(per), "acc": d["summary"].get("acc")}
    for key in per[0]:
        if isinstance(per[0][key], str):
            out[key] = per[0][key]
        elif key == "age_hist":
            out[key] = [st.mean(p["age_hist"][i] for p in per)
                        for i in range(len(per[0]["age_hist"]))]
        else:
            out[key] = med(key)
    return out


def report(runs: list[dict], fig: str | None = None) -> str:
    gaps = [k.split("@")[1] for k in runs[0] if k.startswith("risk@")]
    lines = []
    add = lines.append
    add("| 读取模式任务 | 样本 | decode 步数 | 读过的 token | 现在的前 10% | 累计的前 10% | query 余弦 |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        add(f"| {r['file']} | {r['n']} | {r['steps']:.0f} | {100 * r['read_ever']:.1f}% | "
            f"{100 * r['top10_now']:.1f}% | {100 * r['top10_run']:.1f}% | {r['q_sim_lag1']:.2f} |")
    add("")
    add("冷却满 g 步的 token 中，后来又被读的比例（“冷了 g 步就压”的误压率）：")
    add("")
    add("“热”的口径：" + "；".join(sorted({
        ("平均注意力质量 ≥ 当步均匀水平的 32 倍" if r["basis"] == "attention mass"
         else "任一层任一头的前 k 名（旧口径，并集过宽）") for r in runs})) + "。")
    add("| 任务 | " + " | ".join(f"g={g}" for g in gaps) + " |")
    add("|---|" + "---|" * len(gaps))
    for r in runs:
        add(f"| {r['file']} | " + " | ".join(
            f"{100 * r[f'risk@{g}']:.1f}%" for g in gaps) + " |")
    add("")
    add("生成结束时冷却已满 g 步的 token 占比（这样的规则能压掉多少）：")
    add("| 任务 | " + " | ".join(f"g={g}" for g in gaps) + " |")
    add("|---|" + "---|" * len(gaps))
    for r in runs:
        add(f"| {r['file']} | " + " | ".join(
            f"{100 * r[f'cooled@{g}']:.1f}%" for g in gaps) + " |")
    add("")
    add("被读的 token 离当前位置有多远（宽度 W 的固定窗口服务不了年龄 ≥ W 的读取）：")
    add("| 任务 | " + " | ".join(f"W={w}" for w in WINDOWS) + " |")
    add("|---|" + "---|" * len(WINDOWS))
    for r in runs:
        add(f"| {r['file']} | " + " | ".join(
            f"{100 * r[f'older@{w}']:.1f}% / {100 * r[f'older_mass@{w}']:.1f}%"
            for w in WINDOWS) + " |")
    add("")
    add("（每格：按读取次数 / 按注意力质量）")
    add("")
    add("到 t 时刻读过至少一次的 token 中，t 之后还会被读的比例：")
    add("| 任务 | t=25% | t=50% | t=75% |")
    add("|---|---:|---:|---:|")
    for r in runs:
        add(f"| {r['file']} | " + " | ".join(
            f"{100 * r[f'later@{p}']:.1f}%" for p in (25, 50, 75)) + " |")

    if fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig_, ax = plt.subplots(1, 4, figsize=(19, 4.2))
        for r in runs:
            name = r["file"].replace("insight_", "")
            g = [int(x) for x in gaps]
            ax[0].plot(g, [100 * r[f"risk@{x}"] for x in gaps], marker="o", label=name)
            ax[1].plot(list(WINDOWS), [100 * r[f"older@{w}"] for w in WINDOWS],
                       marker="o", label=name)
            ax[2].plot(range(len(r["age_hist"])), [100 * x for x in r["age_hist"]],
                       marker=".", label=name)
        xs = range(len(runs))
        ax[3].bar([x - 0.2 for x in xs], [100 * r["top10_now"] for r in runs], width=0.4,
                  label="per step")
        ax[3].bar([x + 0.2 for x in xs], [100 * r["top10_run"] for r in runs], width=0.4,
                  label="cumulative")
        ax[3].set_xticks(list(xs))
        ax[3].set_xticklabels([r["file"].replace("insight_", "") for r in runs],
                              rotation=20, ha="right")
        ax[3].legend()
        ax[0].set_xscale("log", base=2)
        ax[0].set(xlabel="cool-down g (steps)", ylabel="% read again",
                  title="risk of demoting after g steps")
        ax[1].set_xscale("log", base=2)
        ax[1].set(xlabel="window width W", ylabel="% of reads",
                  title="reads aimed >= W back")
        ax[2].set(xlabel="age bin (floor(log2))", ylabel="% of reads",
                  title="age of what is read")
        ax[3].set(ylabel="top-10% attention mass", title="now vs cumulative")
        for a in ax[:3]:
            a.legend(fontsize=7)
        fig_.tight_layout()
        pathlib.Path(fig).parent.mkdir(parents=True, exist_ok=True)
        fig_.savefig(fig, dpi=130)
        add("")
        add(f"图：`{fig}`")
    return "\n".join(lines)


def main():
    files = [f for pat in sys.argv[1:] for f in sorted(glob.glob(pat))]
    runs = [r for f in files if (r := load_run(f))]
    if not runs:
        print("no reading logs with dumps found")
        return
    fig = pathlib.Path(files[0]).parent / "figs" / "reads_overview.png"
    print(report(runs, str(fig)))


if __name__ == "__main__":
    main()
