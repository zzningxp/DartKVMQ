"""Which read signal to use: what each candidate tells about a token's future reads.

Reads the lite dumps with a signal log (DARTKV_REFINE_SIGNAL=<every>, kept by
OscarRefineMethod as d["signal"]: every <every> steps a row of 12 candidate
signals per token) together with the activation timeline of the same run
(d["tl"]). A token is read at a step when it is in that step's hot set. On the
middle tokens (sink and recent window left out), at every snapshot:

  1. does the signal tell which tokens are read again within W steps?  AUC
  2. if the token-snapshots with the lowest signal were evicted, what share of
     the reads of the next W steps is lost?  at 25 / 50 / 75 % evicted
  3. if only the N tokens with the highest signal of a snapshot kept a finer
     K, what share of the reads of the next W steps falls outside?
     N = 256 / 1024 / 4096

"dist" (the steps since the token was last read) is the signal in use so far;
"pos" (the steps since it entered the cache) uses no attention at all.

  python scripts/analyze_signal_log.py results/insight_reads/math500_qwen3think_sig
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import rankdata

EMAS = (64, 256, 1024)


def load_dump(path: str, n_prompt: int) -> dict | None:
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    sig, tl = d.get("signal"), d.get("tl")
    if sig is None or tl is None:
        return None
    order = np.argsort(tl["step"].numpy(), kind="stable")
    return {"names": list(sig["names"]), "feat": sig["feat"].numpy(), "steps": sig["steps"].numpy(),
            "tok": tl["tok"].numpy()[order], "step": tl["step"].numpy()[order],
            "lift": tl["lift"].numpy().astype(np.float64)[order],
            "S": int(d["steps"]), "T": int(d["token"]["n"].numel()),
            "sink": int(d.get("sink", 64)), "recent": int(d.get("recent", 256)), "n_prompt": n_prompt}


def auc(score: np.ndarray, y: np.ndarray) -> float:
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def signals(X: np.ndarray, names: list[str], srow: np.ndarray) -> dict:
    """The candidates, every one of them 'higher is more likely to be read'."""
    col = {n: X[:, k] for k, n in enumerate(names)}
    last = np.where(col["last_read"] >= 0, col["last_read"], col["born"])   # never read: its entry
    quiet = srow - last
    out = {"dist (steps since last read, in use)": -quiet,
           "pos (steps since entry, no attention)": -(srow - col["born"]),
           "n_reads": col["n_reads"], "cum_lift": col["cum_lift"], "lift_now": col["lift_now"],
           "ema_topk_256": col["ema_topk_256"]}
    for tau in EMAS:
        out[f"ema_lift_{tau}"] = col[f"ema_lift_{tau}"]
        out[f"ema_logit_{tau}"] = col[f"ema_logit_{tau}"]
        out[f"exp(-quiet/{tau}) x log1p(ema_lift_{tau})"] = -quiet / tau + np.log1p(col[f"ema_lift_{tau}"])
    for tau in EMAS:
        out[f"ema_lift_{tau} (log1p)"] = np.log1p(col[f"ema_lift_{tau}"])
    out["ema_lift_64 + ema_lift_1024 (log1p)"] = np.log1p(col["ema_lift_64"]) + np.log1p(col["ema_lift_1024"])
    out["ema_lift_256 (log1p) + lift_now (log1p)"] = np.log1p(col["ema_lift_256"]) + np.log1p(col["lift_now"])
    return out


def top_per_snapshot(v: np.ndarray, starts: np.ndarray, n: int) -> np.ndarray:
    """True on the n largest values inside every snapshot [starts[i], starts[i+1])."""
    top = np.zeros(len(v), bool)
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a <= n:
            top[a:b] = True
        else:
            top[a + np.argpartition(-v[a:b], n)[:n]] = True
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir")
    ap.add_argument("--json", help="the run's result file, for the prompt lengths (looked up next to the dump dir by default)")
    ap.add_argument("--horizons", type=int, nargs="+", default=[256, 1024, 4096])
    ap.add_argument("--every", type=int, default=1, help="use every n-th snapshot")
    ap.add_argument("--top", type=int, nargs="+", default=[256, 1024, 4096])
    ap.add_argument("--min-lift", type=float, default=0.0,
                    help="count a read only when its pooled lift is at least this (32: the strong reads, "
                         "the pooled hot set; the timeline was logged with reads decided per head)")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dump_dir, "*.pt")))
    if not files:
        print(f"no dumps in {args.dump_dir}")
        return
    prompts = None
    for j in ([args.json] if args.json else glob.glob(os.path.join(os.path.dirname(args.dump_dir), "insight_*.json"))):
        try:
            recs = json.load(open(j))["records"]
        except Exception:
            continue
        if len(recs) == len(files):
            prompts = [int(r["n_prompt_tokens"]) for r in recs]
            break
    if prompts is None:
        print(f"the result file of these {len(files)} dumps was not found: pass --json")
        return
    dumps = [x for x in (load_dump(f, prompts[i]) for i, f in enumerate(files)) if x is not None]
    if args.min_lift > 0:                      # keep the strong reads only
        for d in dumps:
            keep = d["lift"] >= args.min_lift
            d["tok"], d["step"], d["lift"] = d["tok"][keep], d["step"][keep], d["lift"][keep]
    if not dumps:
        print("no dump carries a signal log (run with DARTKV_REFINE_SIGNAL=<every>)")
        return

    # ---- every snapshot of every trace: the signals of its middle tokens and
    # the reads of the next W steps per token (count and lift mass)
    rows, srow, starts, Y = [], [], [0], {W: [] for W in args.horizons}
    for d in dumps:
        after = np.searchsorted(d["step"], d["steps"], side="right")   # first event after each snapshot
        for i, s in enumerate(d["steps"][::args.every]):
            s = int(s)
            t_now = d["n_prompt"] + s + 1
            valid = np.arange(d["sink"], max(t_now - d["recent"], d["sink"] + 1))
            if len(valid) == 0:
                continue
            x = d["feat"][i][:, valid].T.astype(np.float64)
            ok = np.isfinite(x).all(axis=1)          # a decayed logit of a token never logged is -inf
            valid, x = valid[ok], x[ok]
            if len(valid) == 0:
                continue
            rows.append(x)
            srow.append(np.full(len(valid), s))
            starts.append(starts[-1] + len(valid))
            for W in args.horizons:
                if s + W > d["S"]:
                    Y[W].append(None)
                    continue
                a = after[i]
                b = np.searchsorted(d["step"], s + W, side="right")
                Y[W].append((np.bincount(d["tok"][a:b], minlength=d["T"])[valid],
                             np.bincount(d["tok"][a:b], weights=d["lift"][a:b], minlength=d["T"])[valid]))
    X = np.concatenate(rows)
    srow = np.concatenate(srow)
    starts = np.asarray(starts)
    names = dumps[0]["names"]
    sig = signals(X, names, srow)
    print(f"{len(dumps)} traces, {len(X):,} token-snapshots in {len(starts) - 1:,} snapshots "
          f"(every {args.every}-th of the log), middle tokens only; "
          + (f"reads = events with a pooled lift of at least {args.min_lift:g}." if args.min_lift > 0 else "reads = the hot set of a step."))

    for W in args.horizons:
        sn = [i for i, y in enumerate(Y[W]) if y is not None]
        if not sn:
            print(f"\nW = {W}: no snapshot reaches that far")
            continue
        sel = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in sn])
        cnt = np.concatenate([Y[W][i][0] for i in sn])
        cnt_all = sum(Y[W][i][0].sum() for i in sn)
        y = cnt > 0
        st = np.concatenate([[0], np.cumsum([starts[i + 1] - starts[i] for i in sn])])
        sv = srow[sel]
        print(f"\n=== read again within the next {W} steps: {100 * y.mean():.1f}% of the token-snapshots, "
              f"{int(cnt.sum()):,} reads, {len(sn):,} snapshots with the full horizon")
        table = []
        for k, v in sig.items():
            v = v[sel]
            lost = [100 * cnt[v <= np.quantile(v, q)].sum() / cnt_all for q in (0.25, 0.50, 0.75)]
            outside = [100 * (1 - cnt[top_per_snapshot(v, st, N)].sum() / cnt_all) for N in args.top]
            table.append((auc(v, y), k, lost, outside))
        table.sort(key=lambda r: -r[0])
        print(f"{'signal (higher = more likely to be read)':<44} {'AUC':>6} | "
              f"{'reads lost when the lowest are evicted':>37}  {'25%':>6} {'50%':>6} {'75%':>6} | "
              f"{'reads outside the top':>20}  " + "  ".join(f"{N:>6}" for N in args.top))
        for a, k, lost, outside in table:
            print(f"{k:<44} {a:6.3f} | {'':>37}  " + " ".join(f"{x:5.1f}%" for x in lost) + " | "
                  + f"{'':>20}  " + "  ".join(f"{x:5.1f}%" for x in outside))
    print("\nColumns 'reads lost': share of the reads of the next W steps that go to the token-snapshots with the "
          "lowest signal\n(those would have been evicted). Columns 'reads outside the top': share that goes to "
          "tokens outside the N highest\nof their snapshot (served at the base bits). 'pos' uses no attention: "
          "the sliding-window control.")


if __name__ == "__main__":
    main()
