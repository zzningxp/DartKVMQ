"""Results of the keep ladder and the dataset oracle (scripts/queue_ladder.sh).

Per run: strict accuracy, accuracy by RULER subtask, the share of the
quantized middle whose K came from the refined copy, and the share of the
tokens that were hot over the run.

  python scripts/summarize_ladder.py results/diag_oscar/lad_L_*.json

RULER's other tasks (vt, cwe, fwe, qa_1, qa_2; 2026-11-27) get a column of
their own, in the order they first appear; the NIAH subtasks keep theirs.
"""
from __future__ import annotations

import glob
import json
import pathlib
import statistics as st
import sys

SUBTASKS = ("single_1", "single_2", "single_3", "multikey_1", "multikey_2",
            "multikey_3", "multivalue", "multiquery")
SHORT = {"single_1": "s1", "single_2": "s2", "single_3": "s3", "multikey_1": "mk1",
         "multikey_2": "mk2", "multikey_3": "mk3", "multivalue": "mv", "multiquery": "mq"}


def load(path: str) -> dict | None:
    d = json.load(open(path))
    rs = d.get("records") or []
    if not rs:
        return None
    out = {"run": pathlib.Path(path).stem.split("__")[0],
           "acc": d["summary"].get("acc"), "n": len(rs),
           "partial": d["summary"].get("acc_partial"),
           "cap": d["summary"].get("n_hit_cap"),
           "gen": d["summary"].get("gen_len_median")}
    # thinking models: the think block was still open at the length cap
    fin = [r.get("finished") for r in rs]
    out["unfinished"] = (sum(1 for f in fin if f is False)
                         if any(f is not None for f in fin) else None)
    by = {s: [0, 0] for s in SUBTASKS}
    for r in rs:
        t = str((r.get("meta") or {}).get("task", "")).replace("niah_", "")
        by.setdefault(t, [0, 0])
        by[t][0] += bool(r["correct"])
        by[t][1] += 1
    out["by"] = by
    keeps = [k for k in (((r.get("method_stats") or {}).get("refine") or {})
                        .get("keep") for r in rs) if k]
    if keeps:
        med = lambda key: (st.median([k[key] for k in keeps          # noqa: E731
                                      if k.get(key) is not None])
                           if any(k.get(key) is not None for k in keeps)
                           else None)
        out["protect"] = med("protect_tokens")
        out["kept_end"] = med("kept_frac_end")
        out["kept_peak"] = med("kept_frac_peak")
    hot = [((r.get("method_stats") or {}).get("refine") or {}).get("hot_ever")
           for r in rs]
    hot = [h for h in hot if h is not None]
    out["hot_ever"] = st.mean(hot) if hot else None
    return out


def report(runs: list[dict]) -> str:
    lines = []
    add = lines.append
    # the tasks of these runs: the NIAH subtasks in their order, then the
    # others as they first appear
    subs = []
    for r in runs:
        for s in r["by"]:
            if s not in subs:
                subs.append(s)
    subs.sort(key=lambda s: SUBTASKS.index(s) if s in SUBTASKS else len(SUBTASKS))
    subs = [s for s in SUBTASKS if s in subs] + [s for s in subs if s not in SUBTASKS]
    add("| 组 | 严格分 | 按子任务 " + " ".join(SHORT.get(s, s) for s in subs)
        + " | K 被保的中段占比 末/峰 | 固定 token 数 | 曾热比例 | 生成中位 | 没写完 |")
    add("|---|---:|" + "---|" * len(subs) + "---:|---:|---:|---:|---:|")
    for r in runs:
        by = " ".join(f"{r['by'][s][0]}/{r['by'][s][1]}" if r["by"].get(s, [0, 0])[1] else "-"
                      for s in subs)
        # a ladder with zero refined places has an end share of 0 and no peak
        peak = r.get("kept_peak")
        kept = ("—" if r.get("kept_end") is None else
                f"{100 * r['kept_end']:.2f}% / " + ("—" if peak is None else f"{100 * peak:.2f}%"))
        prot = f"{r['protect']:.0f}" if r.get("protect") is not None else "—"
        hot = f"{100 * r['hot_ever']:.2f}%" if r.get("hot_ever") is not None else "—"
        unf = "—" if r.get("unfinished") is None else str(r["unfinished"])
        add(f"| {r['run']} | {r['acc']:.3f} | {by} | {kept} | {prot} | {hot} | "
            f"{r['gen']} | {unf} |")
    return "\n".join(lines)


def main():
    files = [f for pat in sys.argv[1:] for f in sorted(glob.glob(pat))]
    runs = [r for f in files if (r := load(f))]
    if not runs:
        print("no records")
        return
    print(report(runs))


if __name__ == "__main__":
    main()
