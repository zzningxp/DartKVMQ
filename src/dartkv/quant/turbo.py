"""TurboQuant core: random rotation + Lloyd-Max optimal scalar quantization.

Port of DartMoQ's turboquant_utils (rotation.py / codebook.py / quantize.py,
the simulation path) into DartKVMQ, adapted for KV-cache tiles. Original
method: arXiv 2504.19874 (Zandieh et al., TurboQuant).

Pipeline (per quantization group, along the quantized axis):
  1. per-vector L2 normalize (norms stored, fp16)
  2. random orthogonal rotation (Hadamard + random signs; QR-Haar optional)
     -> coordinates concentrate ~ N(0, 1/d)
  3. scale by sqrt(d) -> ~ N(0, 1)
  4. Lloyd-Max optimal codebook quantization (distribution-matched levels,
     NOT uniform RTN)
  5. dequant: centroids -> unscale -> inverse rotation -> restore norms

KV adaptation (the axis being quantized is the axis that gets rotated):
  V per-token: rotate along head_dim (d = D = 128, power of 2, Hadamard ok)
  K per-channel: rotate along the token axis inside each sealed G-token
  group (d = G = 128), matching KIVI's per-channel grouping.
"""
from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------------------
# Walsh-Hadamard rotation (random signs + FWHT), self-inverse pair.
# Straight port from turboquant_utils/rotation.py (DartMoQ).
# ---------------------------------------------------------------------------


def _generate_signs(d: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2, (d,), generator=gen).float() * 2 - 1


def _fwht(X: torch.Tensor) -> torch.Tensor:
    """Unnormalized fast Walsh-Hadamard transform along the last dim."""
    d = X.shape[-1]
    h = 1
    while h < d:
        X = X.view(*X.shape[:-1], d // (2 * h), 2, h)
        a, b = X[..., 0, :], X[..., 1, :]
        X = torch.stack([a + b, a - b], dim=-2)
        X = X.view(*X.shape[:-3], d)
        h *= 2
    return X


def hadamard_rotate(X: torch.Tensor, seed: int) -> torch.Tensor:
    """Forward rotation: X @ Pi^T with Pi = H D / sqrt(d)."""
    d = X.shape[-1]
    assert d & (d - 1) == 0, "hadamard needs power-of-2 last dim"
    signs = _generate_signs(d, seed).to(X.device, X.dtype)
    return _fwht(X * signs) / math.sqrt(d)


def hadamard_rotate_inverse(Y: torch.Tensor, seed: int) -> torch.Tensor:
    """Inverse rotation: Y @ Pi (FWHT is self-inverse)."""
    d = Y.shape[-1]
    signs = _generate_signs(d, seed).to(Y.device, Y.dtype)
    return _fwht(Y) / math.sqrt(d) * signs


# ---------------------------------------------------------------------------
# Lloyd-Max optimal codebook for N(0,1) (torch port of codebook.py;
# gaussian CDF/PDF via erf instead of scipy).
# ---------------------------------------------------------------------------

_CODEBOOK_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _norm_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1 + torch.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def _compute_lloyd_max(n_levels: int, n_iters: int = 200
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimal scalar quantizer for N(0,1): centroids + inner boundaries."""
    edges = torch.linspace(-3.5, 3.5, n_levels + 1)
    lo = torch.cat([torch.tensor([-1e10]), edges[1:-1]])
    hi = torch.cat([edges[1:-1], torch.tensor([1e10])])
    centroids = torch.zeros(n_levels)
    for _ in range(n_iters):
        p = _norm_cdf(hi) - _norm_cdf(lo)
        safe = p > 1e-15
        centroids = torch.where(
            safe, (_norm_pdf(lo) - _norm_pdf(hi)) / p.clamp_min(1e-30),
            (lo.clamp(-3.5, 3.5) + hi.clamp(-3.5, 3.5)) / 2)
        mid = (centroids[:-1] + centroids[1:]) / 2
        lo = torch.cat([torch.tensor([-1e10]), mid])
        hi = torch.cat([mid, torch.tensor([1e10])])
    return centroids, (centroids[:-1] + centroids[1:]) / 2


def get_codebook(bit_width: int) -> tuple[torch.Tensor, torch.Tensor]:
    if bit_width not in _CODEBOOK_CACHE:
        _CODEBOOK_CACHE[bit_width] = _compute_lloyd_max(2 ** bit_width)
    return _CODEBOOK_CACHE[bit_width]


# ---------------------------------------------------------------------------
# KV tile codec. x: [B, H, T, D]; axis = -1 (per-token, rotate D) or
# 'token' (per-channel, rotate the T axis inside each G-token group —
# x arrives already transposed to [B, H, D, G] by the caller).
# Returns (codes int32, norms fp32, meta dict) — dequant via tq_dequant.
# ---------------------------------------------------------------------------


def tq_quantize(x: torch.Tensor, bits: int, seed: int = 42,
                axis: str = "channel_last",
                rotate: bool = True, levels: str = "lm") -> dict:
    """Quantize along the LAST dim; optional rotation / level choice.

    axis='channel_last': last dim is the head_dim (per-token V, or K tile
    transposed to [B,H,D,G] where G is the token group).
    rotate=False: Lloyd-Max codebook on the normalized (un-rotated)
    vector — distribution mismatched to N(0,1), kept as an ablation
    (per-channel K cannot rotate its quant axis: rotating the token axis
    mixes tokens and destroys per-token key structure — factcover tq2
    collapse 2026-11-16).
    levels='uniform': per-vector asymmetric UNIFORM levels after the
    rotation (QuaRot-style) instead of the Lloyd-Max codebook —
    isolates the codebook's contribution from the rotation's.
    """
    assert axis == "channel_last"
    assert levels in ("lm", "uniform")
    if bits >= 16:                       # K/V-only ablation: raw passthrough
        return {"codes": None, "raw": x, "bits": 16, "seed": seed,
                "d": x.shape[-1], "rotate": False, "levels": "raw",
                "out_dtype": x.dtype}
    xf = x.float()
    d = xf.shape[-1]
    norms = xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    if rotate:
        Y = hadamard_rotate(xf / norms, seed) * math.sqrt(d)
    else:
        Y = (xf / norms) * math.sqrt(d)
    if levels == "lm":
        centroids, boundaries = get_codebook(bits)
        centroids, boundaries = centroids.to(x.device), boundaries.to(x.device)
        codes = torch.searchsorted(boundaries, Y.reshape(-1))
        codes = codes.clamp(0, len(centroids) - 1).reshape(Y.shape)
        return {"codes": codes.to(torch.int32), "norms": norms.squeeze(-1),
                "bits": bits, "seed": seed, "d": d, "rotate": rotate,
                "levels": "lm", "out_dtype": x.dtype}
    # uniform: per-vector asymmetric levels in the rotated domain
    mx = Y.amax(dim=-1, keepdim=True)
    mn = Y.amin(dim=-1, keepdim=True)
    scale = ((mx - mn) / (2 ** bits - 1)).clamp_min(1e-12)
    zero = torch.round(-mn / scale)
    codes = torch.clamp(torch.round(Y / scale) + zero, 0, 2 ** bits - 1)
    return {"codes": codes.to(torch.int32), "norms": norms.squeeze(-1),
            "bits": bits, "seed": seed, "d": d, "rotate": rotate,
            "levels": "uniform", "scale": scale.squeeze(-1),
            "zero": zero.squeeze(-1), "out_dtype": x.dtype}


def tq_dequant(q: dict) -> torch.Tensor:
    if q["levels"] == "raw":
        return q["raw"]
    if q["levels"] == "uniform":
        Y = (q["codes"].float() - q["zero"].unsqueeze(-1)) \
            * q["scale"].unsqueeze(-1)
    else:
        centroids, _ = get_codebook(q["bits"])
        centroids = centroids.to(q["codes"].device)
        Y = centroids[q["codes"].long()]
    Y = Y / math.sqrt(q["d"])
    if q.get("rotate", True):
        x = hadamard_rotate_inverse(Y, q["seed"])
    else:
        x = Y
    return (x * q["norms"].unsqueeze(-1)).to(q["out_dtype"])


def tq_bits_per_elem(q: dict, group: int) -> float:
    """Stored bits per element: codes + one fp16 norm per group-vector."""
    return q["bits"] + 16 / group
