"""Check that the PM-KVQ lambda surgery is an exact reparameterization.

q_proj rows *= lam, k_proj rows /= lam (matched per kv-head and RoPE pair)
must leave q.k unchanged, hence logits unchanged, at full precision.
A large divergence means the q/k head or channel mapping is wrong.

CPU-only diagnostic (no GPU use):
  python scripts/diag_lam_invariance.py \
      --model /mnt/new1t/models/DeepSeek-R1-Distill-Qwen-7B \
      --lam configs/pmkvq_lam/r1d7b_wikitext_n128_s4.pt --alpha 0.5
"""
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lam", required=True)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--threads", type=int, default=20)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = AutoTokenizer.from_pretrained(args.model)
    text = ("We compute the integral of x squared from zero to one. "
            "The result is one third. Now consider a geometric series "
            "with ratio one half; its sum converges to two. ")
    ids = tok(text, return_tensors="pt").input_ids[:, : args.tokens]
    print("input tokens:", ids.shape[1], flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, device_map="cpu")
    model.eval()
    with torch.no_grad():
        base = model(ids).logits.clone()

    rep_scales = [s ** args.alpha for s in torch.load(args.lam)]
    layers = model.model.layers
    assert len(rep_scales) == len(layers)
    for sc, layer in zip(rep_scales, layers):
        sa = layer.self_attn
        scale = sc.to(sa.k_proj.weight.device).clamp(1e-4, 1e4)
        key_scale = scale.repeat(1, 1, 1, 2)
        sa.k_proj.weight.data = sa.k_proj.weight.data / key_scale.reshape(-1, 1)
        if sa.k_proj.bias is not None:
            sa.k_proj.bias.data = sa.k_proj.bias.data / key_scale.reshape(-1)
        q_scale = torch.repeat_interleave(
            key_scale, dim=1, repeats=sa.num_key_value_groups)
        sa.q_proj.weight.data = sa.q_proj.weight.data * q_scale.reshape(-1, 1)
        if sa.q_proj.bias is not None:
            sa.q_proj.bias.data = sa.q_proj.bias.data * q_scale.reshape(-1)
    with torch.no_grad():
        after = model(ids).logits

    diff = (after - base).abs()
    print(f"logits max|diff| = {diff.max().item():.6f}")
    print(f"logits mean|diff| = {diff.mean().item():.6f}")
    print(f"logits max|base| = {base.abs().max().item():.4f}")
    agree = (after.argmax(-1) == base.argmax(-1)).float().mean().item()
    print(f"argmax agreement = {agree:.4f}")
    print("INVARIANT" if diff.max().item() < 1e-2 else "NOT INVARIANT")


if __name__ == "__main__":
    main()
