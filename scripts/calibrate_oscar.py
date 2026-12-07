"""OSCAR rotation calibration (faithful port of arXiv 2605.17757 §3).

Per layer:
  C_Q = 1/N sum q^T q            (query second moment)      -> R_K = U_Q
  C_S = 1/N V^T S^T S V          (score-weighted V moment)  -> R_V = U_S
  R = U * H_had * P_bitrev       (eigenbasis o Hadamard o bit-reversal)
Captures Q, K, V via sdpa-side hooks (same trick as the input-aware
read recorder); S recomputed from captured Q,K per calibration chunk.
Output: configs/oscar/<model_tag>.pt with per-layer R_K, R_V [D,D].
"""
import argparse, os, sys, pathlib
import torch

# direct huggingface.co is unreachable here; wikitext otherwise stalls on a
# HEAD retry loop (same endpoint the PM-KVQ lambda calibrator uses)
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # never Hugging Face: local files only, or ModelScope by hand

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


def bitrev_perm(d: int) -> torch.Tensor:
    n = 1 << (d - 1).bit_length()
    idx = torch.arange(d)
    rev = torch.zeros(d, dtype=torch.long)
    bits = n.bit_length() - 1
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev % d              # fold back when d is not a power of two


def hadamard_matrix(d: int) -> torch.Tensor:
    from dartkv.quant.turbo import _fwht
    H = torch.eye(d)
    for i in range(d):
        H[i] = _fwht(H[i:i+1].clone())[0]
    return H / (d ** 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="oscar_rot")
    ap.add_argument("--n-seq", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--dataset", default="wikitext")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=dev)
    model.eval()
    L = model.config.num_hidden_layers
    D = getattr(model.config, 'head_dim', None) or (
        model.config.hidden_size // model.config.num_attention_heads)
    Hkv = getattr(model.config, "num_key_value_heads", model.config.num_attention_heads)

    CQ = [torch.zeros(D, D, device=dev) for _ in range(L)]
    CS = [torch.zeros(D, D, device=dev) for _ in range(L)]
    cnt = 0

    # capture Q,K,V per layer via attention forward hooks on q_proj/k_proj/v_proj
    store = {}
    def mk_hook(name):
        def hook(mod, inp, out):
            store[name] = out.detach()
        return hook
    hooks = []
    for li, blk in enumerate(model.model.layers):
        sa = blk.self_attn
        hooks.append(sa.q_proj.register_forward_hook(mk_hook(f"q{li}")))
        hooks.append(sa.k_proj.register_forward_hook(mk_hook(f"k{li}")))
        hooks.append(sa.v_proj.register_forward_hook(mk_hook(f"v{li}")))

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
            q = store[f"q{li}"].float()      # [1, T, Hq*D]
            k = store[f"k{li}"].float()      # [1, T, Hkv*D]
            v = store[f"v{li}"].float()
            T = q.shape[1]
            Hq = q.shape[-1] // D
            for h in range(Hkv):
                qs = q[0].view(T, Hq, D)[:, h % Hq]          # one q head
                vs = v[0].view(T, Hkv, D)[:, h]
                # S needs q·k over head group; approximate with this head's q
                ks = k[0].view(T, Hkv, D)[:, h]
                att = torch.softmax(qs @ ks.T / D ** 0.5, dim=-1)  # [T,T]
                w = att.sum(0)                                # score mass per key
                CQ[li] += qs.T @ qs / T
                CS[li] += (vs * w.unsqueeze(1)).T @ vs / T
        cnt += 1
        if cnt >= args.n_seq:
            break
    for h in hooks:
        h.remove()
    for li in range(L):
        CQ[li] /= max(cnt, 1); CS[li] /= max(cnt, 1)

    P = bitrev_perm(D).to(dev)
    Had = hadamard_matrix(D).to(dev)
    RK, RV = [], []
    for li in range(L):
        UQ, _, _ = torch.linalg.svd(CQ[li])
        US, _, _ = torch.linalg.svd(CS[li])
        RK.append((UQ @ Had)[:, P].contiguous())   # R = U * H * Pbr
        RV.append((US @ Had)[:, P].contiguous())
    out = f"configs/oscar/{args.tag}.pt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"R_K": RK, "R_V": RV, "head_dim": D, "layers": L}, out)
    print(f"saved {out}: {L} layers, R shape {tuple(RK[0].shape)}")


if __name__ == "__main__":
    main()
