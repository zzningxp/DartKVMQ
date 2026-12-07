"""Calibrate PM-KVQ lambda (smooth-attention outlier migration) scales.

Port of official PM-KVQ get_max_keys + rep_scales (QServe-style):
per (layer, kv-head, RoPE-pair) running max of |K| over a calibration set,
later applied as k_proj /= lam, q_proj *= lam (alpha=0.5 default).

Official recipe: 512 samples x 2048 tokens of RedPajama-arXiv with
positional interpolation s=4 (position_ids stretched to effective 8192).
We default to wikitext-2 (our standard substitute) and n=128 for time;
both are flags. The max-over-pairs reshape follows the official code
exactly (reshape to [.., 2T, D/2] then amax over dim=-2; interleave on
apply) — including its pairing convention, which we flagged as a GUESS
in docs/papers/pmkvq-notes.md.

Usage:
  python scripts/calibrate_pmkvq_lam.py --model <path> \
      --out configs/pmkvq_lam/<name>.pt [--n 128] [--seq 2048] [--pi 4]
"""
import argparse
import os
import pathlib
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # never Hugging Face: local files only, or ModelScope by hand
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def calib_seqs(tokenizer, n: int, seq: int):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(ds[i]["text"] for i in range(0, len(ds), 4))
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    out, i = [], 0
    while len(out) < n and i + seq + 1 <= len(ids):
        out.append(ids[i:i + seq].tolist())
        i += seq
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--pi", type=int, default=4,
                    help="positional interpolation factor s (0=off)")
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    seqs = calib_seqs(tok, args.n, args.seq)
    print(f"{len(seqs)} calibration seqs of {args.seq} tokens, pi s={args.pi}")

    pos_ids = None
    if args.pi > 1:
        eff = args.seq * args.pi
        pos_ids = torch.arange(0, eff, args.pi, device=model.device
                               ).reshape(1, -1)

    max_keys = None
    for i, s in enumerate(seqs):
        out = model(torch.tensor([s], device=model.device),
                    position_ids=pos_ids, use_cache=True)
        past = out.past_key_values
        n_layers = len(past)
        if max_keys is None:
            max_keys = [None] * n_layers
        for li, layer_cache in enumerate(past.layers):
            key = layer_cache.keys                    # [1,H,T,D]
            # official reshape: pairs (i, i+D/2), max over tokens (rotate_half)
            km = key.abs().reshape(*key.shape[:-2], -1,
                                   key.shape[-1] // 2).amax(
                                       dim=-2, keepdim=True)[0]  # [H,1,D/2]
            max_keys[li] = km if max_keys[li] is None else torch.maximum(
                km, max_keys[li])
        if (i + 1) % 16 == 0:
            print(f"  [{i + 1}/{len(seqs)}]", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save([mk.cpu() for mk in max_keys], args.out)
    spans = [(m.min().item(), m.max().item()) for m in max_keys[:3]]
    print(f"saved {args.out}; first-layer max|K| min/max per pair: {spans}")


if __name__ == "__main__":
    main()
