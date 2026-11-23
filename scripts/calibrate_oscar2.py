"""OSCAR rotation calibration v2 — faithful port of official
FutureMLS-Lab/OSCAR rotation/compute_kv_rotation.py (2026-11-19).

Ported exactly from the official code:
  - compute_qqt: GQA-group query covariance (all q heads of each kv
    group concatenated, per-group cov averaged over kv heads)
  - compute_sst: score-energy weighting weights = (k Q^TQ k).sum(1),
    V weighted by sqrt(weights) — NOT attention-mass
  - make_br_perm_matrix: bit-reversal OF eigenvalue-sorted order
    (perm[br[i]] = sorted_idx[i]), composition r_h_pbr (R·H·P)
  - float64 calibration throughout
Capture point: SDPA input (post-RoPE q/k/v) via the read-aware trick,
matching the official SGLang dump side (cache-write tensors).
"""
import argparse, os, sys, pathlib, math
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


# ---- official math, verbatim port (fp64) --------------------------------

def build_hadamard(n: int) -> torch.Tensor:
    if n == 1:
        return torch.ones(1, 1, dtype=torch.float64)
    h = build_hadamard(n // 2)
    return torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0) \
        / math.sqrt(2)


def bit_reversal_perm(d: int) -> torch.Tensor:
    bits = int(math.log2(d))
    return torch.tensor([int(bin(i)[2:].zfill(bits)[::-1], 2)
                         for i in range(d)])


def make_br_perm_matrix(eigenvalues: torch.Tensor) -> torch.Tensor:
    d = len(eigenvalues)
    sorted_idx = torch.argsort(eigenvalues, descending=True)
    br = bit_reversal_perm(d)
    perm = torch.zeros(d, dtype=torch.long)
    for i in range(d):
        perm[br[i]] = sorted_idx[i]
    return torch.eye(d, dtype=torch.float64)[:, perm]


def compose_r_h_pbr(rotation, eigvals, hadamard):
    """Official validated-best composition: R · H · P."""
    return rotation @ hadamard @ make_br_perm_matrix(eigvals)


# ---- calibration loop -----------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-seq", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--refine", action="store_true",
                    help="two-stage uresidual refinement (official "
                         "compute_uresidual_layer port)")
    ap.add_argument("--head-dim", type=int, default=None,
                    help="override; config fallback can be wrong when "
                         "head_dim != hidden/heads (Qwen3-4B family)")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    from dartkv.methods.pmkvq_read import ReadAwareSegMethod
    from dartkv.methods.base import RunContext

    dev = "cuda"
    if args.head_dim:
        D = args.head_dim
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=dev)
    model.eval()
    L = model.config.num_hidden_layers
    D = getattr(model.config, "head_dim", None)
    if D is None:
        D = model.config.hidden_size // model.config.num_attention_heads
    Hkv = getattr(model.config, "num_key_value_heads",
                  model.config.num_attention_heads)
    gqa = model.config.num_attention_heads // Hkv

    # capture post-RoPE q/k/v per layer via the SDPA wrapper
    cap = {l: {"q": [], "k": [], "v": []} for l in range(L)}

    class Cap(ReadAwareSegMethod):
        name = "cap"
        def _record_reads(self, q, k):
            # keep only multi-head attention calls: other modules issue
            # single-head SDPA that poisoned the buckets (2026-11-19)
            if q.shape[1] != model.config.num_attention_heads:
                return
            l = self._call_ctr % L
            if k.shape[1] != q.shape[1]:          # un-expanded GQA K
                k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
            stored_q = q.detach()[:, 0].float().cpu()
            stored_k = k.detach()[:, 0].float().cpu()
            if l == 0 and len(cap[0]["q"]) < 2:
                print('CAPSTORE q', tuple(stored_q.shape), 'k', tuple(stored_k.shape), 'rawq', tuple(q.shape), 'rawk', tuple(k.shape))
            cap[l]["q"].append(stored_q)
            cap[l]["k"].append(stored_k)
            # v not visible at SDPA — capture via v_proj hook below

    m = Cap(budget_tokens=10**9)
    m.init_run(RunContext(num_layers=L, num_kv_heads=Hkv, head_dim=D,
                          dtype="torch.bfloat16", device=dev))
    m.attach(model)
    vstore = {}
    def vhook(li):
        def h(mod, inp, out):
            vstore[li] = out.detach()[0].float().cpu()   # [T, Hkv*D]
        return h
    hooks = [blk.self_attn.v_proj.register_forward_hook(vhook(li))
             for li, blk in enumerate(model.model.layers)]

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text_buf, n_done = [], 0
    for row in ds:
        text_buf.append(row["text"])
        blob = " ".join(text_buf)
        if len(blob) < args.seq_len * 4:
            continue
        enc = tok(blob, return_tensors="pt", truncation=True,
                  max_length=args.seq_len).input_ids.to(dev)
        text_buf = []
        with torch.no_grad():
            model(enc)
        for li in range(L):
            vv = vstore[li].reshape(-1, Hkv, D)          # [T,Hkv,D]
            cap[li]["v"].append(vv)
        n_done += 1
        if n_done >= args.n_seq:
            break
    m.detach()
    for h in hooks:
        h.remove()

    Had = build_hadamard(D)
    RK, RV = [], []
    for li in range(L):
        def _norm_heads(t):
            if t.ndim == 4: t = t[0]          # [H,T,D]
            return t.double()
        Q = torch.cat([_norm_heads(t) for t in cap[li]["q"]], dim=1)
        K = torch.cat([_norm_heads(t) for t in cap[li]["k"]], dim=1)
        if K.shape[0] == Hkv:                 # un-expanded GQA cache side
            K = K.repeat_interleave(gqa, dim=0)
        V = torch.cat(cap[li]["v"], dim=0).double()      # [Ttot, Hkv, D]
        Tn = min(Q.shape[1], V.shape[0])
        Q, K, V = Q[:, :Tn], K[:, :Tn], V[:Tn]

        # ---- official compute_qqt (GQA-group) ----
        c_q = torch.zeros(D, D, dtype=torch.float64)
        for h in range(Hkv):
            qg = Q[h * gqa:(h + 1) * gqa].reshape(-1, D)
            c_q += qg.T @ qg / qg.shape[0]
        c_q /= Hkv
        c_q = (c_q + c_q.T) / 2
        ev_q, u_q = torch.linalg.eigh(c_q)
        u_q, ev_q = u_q.double(), ev_q.double()

        # ---- official compute_sst (energy weighting) ----
        print('DBG sst:', 'Q', tuple(Q.shape), 'K', tuple(K.shape), 'V', tuple(V.shape), 'gqa', gqa)
        kv_view = K[::gqa]                                # [Hkv,T,D] heads
        c_v = torch.zeros(D, D, dtype=torch.float64)
        for h in range(Hkv):
            qg = Q[h * gqa:(h + 1) * gqa].reshape(-1, D)
            kh = kv_view[h]
            vh = V[:, h, :]
            qtq = qg.T @ qg / qg.shape[0]
            weights = (kh @ qtq * kh).sum(1)
            weights = weights / weights.sum().clamp(min=1e-12) * Tn
            vw = vh * weights.unsqueeze(1).sqrt()
            c_v += vw.T @ vw / Tn
        c_v /= Hkv
        c_v = (c_v + c_v.T) / 2
        ev_v, u_v = torch.linalg.eigh(c_v)
        u_v, ev_v = u_v.double(), ev_v.double()

        base_rk = compose_r_h_pbr(u_q, ev_q, Had).double()
        base_rv = compose_r_h_pbr(u_v, ev_v, Had).double()
        if args.refine:
            # official compute_uresidual_layer: refine the base rotation
            # with the eigendecomposed INT2-simulation residual second
            # moment (two-stage). Uses Q/K/V of this layer.
            def sim2(x):                # per-token min-max INT2 sim, fp64
                mn = x.amin(-1, keepdim=True); mx = x.amax(-1, keepdim=True)
                sc = (mx - mn).clamp(min=1e-12) / 3
                z = -mn / sc
                q = (x / sc + z + 0.5).floor().clamp(0, 3)
                return (q - z) * sc
            e_k = torch.zeros(D, D, dtype=torch.float64)
            e_v = torch.zeros(D, D, dtype=torch.float64)
            ntok = 0
            for h in range(Hkv):
                qg = Q[h * gqa:(h + 1) * gqa].reshape(-1, D)
                kh = K[::gqa][h]
                vh = V[:, h, :]
                kr = kh @ base_rk.double()
                vr = vh @ base_rv.double()
                dk = sim2(kr) - kr
                dv = sim2(vr) - vr
                e_k += dk.T @ dk / max(dk.shape[0], 1)
                e_v += dv.T @ dv / max(dv.shape[0], 1)
                ntok += dk.shape[0]
            e_k = (e_k / Hkv + (e_k / Hkv).T / Hkv) / 2
            e_v = (e_v / Hkv + (e_v / Hkv).T / Hkv) / 2
            _, u_ek = torch.linalg.eigh(e_k)
            _, u_ev = torch.linalg.eigh(e_v)
            h_order_q = torch.argsort(ev_q, descending=True)
            h_order_v = torch.argsort(ev_v, descending=True)
            e_order_k = torch.argsort(torch.diagonal(e_k), descending=False)
            e_order_v = torch.argsort(torch.diagonal(e_v), descending=False)
            pi_k = torch.zeros(D, D, dtype=torch.float64)
            pi_v = torch.zeros(D, D, dtype=torch.float64)
            for r_ in range(D):
                pi_k[e_order_k[r_], h_order_q[r_]] = 1.0
                pi_v[e_order_v[r_], h_order_v[r_]] = 1.0
            rk2 = u_ek @ pi_k @ u_q.T
            rv2 = u_ev @ pi_v @ u_v.T
            RK.append(rk2.float().cpu())
            RV.append(rv2.float().cpu())
        else:
            RK.append(base_rk.float().cpu())
            RV.append(base_rv.float().cpu())

    out = f"configs/oscar/{args.tag}.pt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"R_K": RK, "R_V": RV, "head_dim": D, "layers": L,
                "official_math": True}, out)
    print(f"saved {out}: {L} layers, official qqt/sst/br-of-sorted/r_h_pbr")


if __name__ == "__main__":
    main()
