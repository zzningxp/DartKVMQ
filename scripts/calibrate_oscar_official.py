"""Faithful port of OSCAR's rotation calibration (official pipeline).

Reference: OSCAR-main/rotation/compute_kv_rotation.py (method qqt+sst,
composition r_h_pbr) and paper A.5 / Algorithm 1.

Differences from the old scripts/calibrate_oscar.py (kept for provenance):
  1. captures **post-RoPE** Q/K (attention input), not q_proj/k_proj output;
  2. uses the **full GQA group** of query heads per KV head (old code used
     one q head, mis-paired for h >= 1);
  3. C_S weights are the official quadratic form w_t ∝ k_tᵀ C_Q k_t
     (no softmax), not softmax-attention column sums;
  4. eigh + eigenvalue-sorted bit-reversal permutation (official
     make_br_perm_matrix), R = U · H · P_br.

Output: {"R_K": [...], "R_V": [...], "head_dim": D, "layers": L}, one [D,D]
rotation per layer per side, fp32. Our oscar_recent loader accepts this file
for both K and V (keys "R_K"/"R_V").
"""
from __future__ import annotations

import argparse
import math
import os
import pathlib
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # never Hugging Face: local files only, or ModelScope by hand

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


def build_hadamard(n: int) -> torch.Tensor:
    if n < 1 or n & (n - 1):
        raise ValueError(f"Hadamard size must be a power of two, got {n}")
    if n == 1:
        return torch.ones(1, 1, dtype=torch.float64)
    h = build_hadamard(n // 2)
    return torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0) / math.sqrt(2)


def bit_reversal_perm(d: int) -> torch.Tensor:
    if d < 1 or d & (d - 1):
        raise ValueError(f"Bit-reversal size must be a power of two, got {d}")
    bits = int(math.log2(d))
    return torch.tensor([int(bin(i)[2:].zfill(bits)[::-1], 2) for i in range(d)])


def make_br_perm_matrix(eigenvalues: torch.Tensor) -> torch.Tensor:
    d = len(eigenvalues)
    sorted_idx = torch.argsort(eigenvalues, descending=True)
    br = bit_reversal_perm(d)
    perm = torch.zeros(d, dtype=torch.long)
    for i in range(d):
        perm[br[i]] = sorted_idx[i]
    return torch.eye(d, dtype=torch.float64)[:, perm]


def calib_seqs(tokenizer, n: int, seq: int):
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(ds[i]["text"] for i in range(0, len(ds), 4))
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    out, i = [], 0
    while len(out) < n and i + seq <= len(ids):
        out.append(ids[i:i + seq].tolist())
        i += seq
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-seq", type=int, default=8)
    ap.add_argument("--seq", type=int, default=2048)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    layers = model.model.layers
    L = len(layers)
    cfg = model.config
    D = getattr(cfg, "head_dim", None) or (
        cfg.hidden_size // cfg.num_attention_heads)
    Hq = cfg.num_attention_heads
    Hkv = getattr(cfg, "num_key_value_heads", Hq)
    G = Hq // Hkv
    print(f"layers={L} head_dim={D} q_heads={Hq} kv_heads={Hkv} gqa={G}")

    dev = model.device
    CQ = [torch.zeros(D, D, dtype=torch.float64, device=dev) for _ in range(L)]
    CS = [torch.zeros(D, D, dtype=torch.float64, device=dev) for _ in range(L)]
    cnt = [0] * L
    pending = {"hs": None, "pos": None}

    def mk_hook(layer_idx, sa):
        def hook(module, args, kwargs):
            hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
            pos = args[1] if len(args) > 1 else kwargs["position_embeddings"]
            cos, sin = pos
            B, T, _ = hs.shape
            q = sa.q_proj(hs).view(B, T, Hq, D).transpose(1, 2)
            k = sa.k_proj(hs).view(B, T, Hkv, D).transpose(1, 2)
            v = sa.v_proj(hs).view(B, T, Hkv, D).transpose(1, 2)
            if hasattr(sa, "q_norm") and sa.q_norm is not None:
                q = sa.q_norm(q)
            if hasattr(sa, "k_norm") and sa.k_norm is not None:
                k = sa.k_norm(k)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            qf = q[0].float().double()          # [Hq,T,D]
            kf = k[0].float().double()          # [Hkv,T,D]
            vf = v[0].float().double()          # [Hkv,T,D]
            for h in range(Hkv):
                qg = qf[h * G:(h + 1) * G].reshape(-1, D)
                qtq = qg.T @ qg / qg.shape[0]
                CQ[layer_idx].add_(qtq)
                kh = kf[h]
                w = (kh @ qtq * kh).sum(1)
                w = w / w.sum().clamp_min(1e-12) * T
                vw = vf[h] * w.sqrt().unsqueeze(1)
                CS[layer_idx].add_(vw.T @ vw / T)
                cnt[layer_idx] += 1
            return None
        return hook

    handles = [blk.self_attn.register_forward_pre_hook(
        mk_hook(i, blk.self_attn), with_kwargs=True)
        for i, blk in enumerate(layers)]

    seqs = calib_seqs(tok, args.n_seq, args.seq)
    print(f"{len(seqs)} calibration seqs of {args.seq} tokens", flush=True)
    with torch.no_grad():
        for s in seqs:
            model(torch.tensor([s], device=model.device))
    for h in handles:
        h.remove()

    Had = build_hadamard(D)
    RK, RV = [], []
    for i in range(L):
        cq = (CQ[i] / max(cnt[i], 1)).float().double()
        cs = (CS[i] / max(cnt[i], 1)).float().double()
        cq = (cq + cq.T) / 2
        cs = (cs + cs.T) / 2
        eq, uq = torch.linalg.eigh(cq.cpu())
        es, us = torch.linalg.eigh(cs.cpu())
        rk = uq @ Had @ make_br_perm_matrix(eq)
        rv = us @ Had @ make_br_perm_matrix(es)
        RK.append(rk.float())
        RV.append(rv.float())
    errk = max((r @ r.T - torch.eye(D)).abs().max().item() for r in RK)
    errv = max((r @ r.T - torch.eye(D)).abs().max().item() for r in RV)
    print(f"orthogonality max err: K={errk:.2e} V={errv:.2e}")
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"R_K": RK, "R_V": RV, "head_dim": D, "layers": L}, out)
    print(f"saved {out}: {L} layers, R shape {tuple(RK[0].shape)}")


if __name__ == "__main__":
    main()
