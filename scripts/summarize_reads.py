"""Summarise the reading log of insight runs (one row per run).

Reads record["method_stats"]["refine"] from each result file and reports
the median over samples, so tasks with different reading patterns can be
put side by side:

  steps                 decode steps per sample
  topk_mass / top10     attention mass of the top-256 / top-10% tokens,
                        per step (how concentrated attention is *now*,
                        as opposed to the cumulative usage_stats)
  hot_frac              share of (head, token) pairs above the threshold
  read_ever / hot_ever  share of tokens ever in the top-k / hot set
  older_than_256        share of reads whose target is >= 256 tokens back
  returns               reads that came back after >= 1 / 16 / 256
                        unselected steps, per token ever read
  q_sim                 cosine between the query now and 1 step earlier
  cooled_for            steps since the last read, at the end of the run

  python scripts/summarize_reads.py results/insight_reads/*.json
"""
import glob
import json
import math
import statistics as st
import sys

_COLS = [("steps", "decode steps"), ("topk_mass", "top-256 mass"),
         ("top10_mass", "top-10% mass"), ("hot_frac", "hot share"),
         ("read_ever_token", "ever read"), ("hot_ever_token", "ever hot"),
         ("topk_reads_older_than_256", "reads >=256 back"),
         ("topk_mass_older_than_256", "mass >=256 back"),
         ("hot_reads_older_than_256", "hot reads >=256 back")]


def _med(vals):
    vals = [v for v in vals if v is not None and not (
        isinstance(v, float) and math.isnan(v))]
    return st.median(vals) if vals else None


def main():
    files = [f for pat in sys.argv[1:] for f in sorted(glob.glob(pat))]
    rows = []
    for f in files:
        d = json.load(open(f))
        recs = [r for r in d.get("records", [])
                if (r.get("method_stats") or {}).get("refine")]
        if not recs:
            continue
        get = [r["method_stats"]["refine"] for r in recs]
        row = {"file": f.split("/")[-1], "n": len(recs)}
        for key, _ in _COLS:
            row[key] = _med([g.get(key) for g in get])
        # attention mass per head sums to q_per_kv, not 1 (a max over the
        # query heads of a KV head); runs before 2026-11-24 stored no share
        for raw, share in (("topk_mass", "topk_share"), ("top10_mass", "top10_share")):
            row[share] = _med([g.get(share, (g.get(raw) or 0) / (g.get("q_per_kv") or 4))
                               for g in get])
        # a [p10, p50, p90] triple per sample: take the median of the medians
        row["q_sim_lag1"] = _med([(g.get("q_sim_lag1") or [None] * 3)[1]
                                  for g in get])
        row["cooled_p50"] = _med([(g.get("cooled_for_p10_p50_p90") or [None] * 3)[1]
                                  for g in get])
        # returns per token ever read
        ever = sum(g.get("read_ever_token", 0) * (g.get("steps") or 0) for g in get)
        row["n_read"] = ever
        for gap in ("1", "16", "256"):
            row[f"ret{gap}"] = sum((g.get("returns_after_gap") or {}).get(gap, 0)
                                   for g in get)
        rows.append(row)
    if not rows:
        print("no reading log found")
        return
    hdr = ["run", "n", "steps", "top256", "top10%", "hot%", "ever read", "ever hot",
           ">=256 back", "mass>=256", "q sim", "cooled p50", "returns>=1", ">=16", ">=256"]
    print("（百分比；returns 为全部样本的计数之和）\n")
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        pct = lambda x: "-" if x is None else f"{100 * x:.1f}"  # noqa: E731
        num = lambda x: "-" if x is None else f"{x:.2f}"       # noqa: E731
        print("| " + " | ".join([
            r["file"].replace(".json", ""), str(r["n"]),
            "-" if r["steps"] is None else f"{r['steps']:.0f}",
            pct(r["topk_share"]), pct(r["top10_share"]), pct(r["hot_frac"]),
            pct(r["read_ever_token"]), pct(r["hot_ever_token"]),
            pct(r["topk_reads_older_than_256"]), pct(r["topk_mass_older_than_256"]),
            num(r["q_sim_lag1"]),
            "-" if r["cooled_p50"] is None else f"{r['cooled_p50']:.0f}",
            str(r["ret1"]), str(r["ret16"]), str(r["ret256"])]) + " |")


if __name__ == "__main__":
    main()
