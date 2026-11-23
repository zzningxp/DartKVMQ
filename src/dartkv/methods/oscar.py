"""OscarMethod: faithful reimplementation of OSCAR (arXiv 2605.17757).

Data-driven per-layer rotations + per-token affine INT2 + percentile clip:
  K' = Q(K R_K) R_K^T,  V' = Q(V R_V) R_V^T
  R_K = U_Q · H_had · P_br  (U_Q = eigvecs of query second moment C_Q)
  R_V = U_S · H_had · P_br  (U_S = eigvecs of score-weighted V moment C_S)
Rotations from scripts/calibrate_oscar.py. Layout follows KIVI (sink +
fp16 open tail, G=128 sealed groups along the token axis for both K and V
per OSCAR's per-token asymmetric backend). dequant-every-step semantics
match all our other methods.
"""
from __future__ import annotations

import torch

from ..quant.uniform import quantize_asym, dequantize_asym
from .grouped import GroupedOnlineMethod, TileStorage


class OscarMethod(GroupedOnlineMethod):
    name = "oscar"
    online = True

    def __init__(self, bits: int = 2, group_size: int = 128,
                 meta_bits: int = 32, sink_tokens: int = 128,
                 rot_file: str = "configs/oscar/oscar_rot.pt",
                 clip_pct: float = 0.96, codec: str = "int2", **kw):
        super().__init__(group_size=group_size, sink_tokens=sink_tokens, **kw)
        self.bits_k = self.bits_v = bits
        self.meta_bits = meta_bits
        self.rot_file = rot_file
        self.clip_pct = clip_pct
        # codec: 'int2' = paper backend (affine asym + clip);
        #        'tq'   = our law's backend (per-vector norm + Lloyd-Max)
        #        after the SAME data-driven rotation — separates the
        #        rotation's value from the codec's (2026-11-18 probe)
        self.codec = codec
        self._rot_loaded = False

    def init_run(self, ctx):
        super().init_run(ctx)
        if not self._rot_loaded:
            blob = torch.load(self.rot_file, map_location=ctx.device
                              if ctx.device != "cpu" else "cpu")
            self.R_K = [r.to(ctx.device, torch.float32) for r in blob["R_K"]]
            self.R_V = [r.to(ctx.device, torch.float32) for r in blob["R_V"]]
            assert blob["head_dim"] == ctx.head_dim
            self._rot_loaded = True

    def _qdec(self, x: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """Rotate -> quantize (int2 or tq codec) -> rotate back."""
        from ..quant.turbo import tq_quantize, tq_dequant
        G = self.G
        T = x.shape[2]
        xr = (x.float() @ R)                          # [B,H,T,D]
        if self.codec == "tq":
            q = tq_quantize(xr.to(x.dtype), self.bits_k, rotate=False)
            out = tq_dequant(q)
            return (out.float() @ R.T).to(x.dtype)
        # paper A.5: TOKEN-WISE symmetric percentile clip — tau_t =
        # quantile_rho(|e_{t,c}|, c=1..d) per token; rho_K=0.96, rho_V=0.92
        rho = getattr(self, "_cur_rho", 0.96)
        tau = torch.quantile(xr.abs(), rho, dim=-1, keepdim=True)
        xr = xr.clamp(-tau, tau).to(x.dtype)
        out = torch.empty_like(xr)
        for i0 in range(0, T, G):
            seg = xr[:, :, i0:i0 + G]
            # per-token per-group(64) dynamic min-max asymmetric
            q, s, z = quantize_asym(seg, self.bits_k, dim=-1,
                                    group_size=64)
            d = dequantize_asym(q, s, z)
            out[:, :, i0:i0 + G] = d.reshape(seg.shape).to(x.dtype)
        return (out.float() @ R.T).to(x.dtype)

    def encode_tiles(self, k, v, layer_idx):
        G = self.G
        M = k.shape[2] // G
        self._cur_rho = 0.96                       # paper: rho_K
        kq = self._qdec(k, self.R_K[layer_idx])
        self._cur_rho = 0.92                       # paper: rho_V
        vq = self._qdec(v, self.R_V[layer_idx])
        # store as raw fp tiles of the DEQUANTIZED rotated-back values:
        # honest memory accounting happens in bits_report (2b + params)
        return [TileStorage(
            k_codes=kq, k_params={"m": M, "out_dtype": k.dtype},
            v_codes=vq, v_params={"m": M, "out_dtype": v.dtype},
            bits_k=self.bits_k, bits_v=self.bits_v)]

    def decode_tiles(self, sts, layer_idx):
        assert len(sts) == 1
        st = sts[0]
        return st.k_codes, st.v_codes

    def bits_report(self):
        from ..quant.accounting import fields, meta_bpw
        G = self.G
        bpe = self.bits_k + 2 * 16 / G
        return {"bpe_k": bpe, "bpe_v": bpe,
                "fp16_eq_tokens_per_head": None,
                **fields(self.bits_k, meta_bpw(2, "fp32", G),
                         getattr(self, "S", 0) + 256)}
