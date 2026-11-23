"""Hadamard-TQ + KIVI layout (2026-11-16).

Name discipline (audit 2026-11-20): our port implements the
random-sign Hadamard rotation + Lloyd-Max codebook path of TurboQuant.
The QR-Haar rotation branch of the original method is NOT ported, so
results must be reported as "Hadamard-TQ", not plain "TurboQuant".

Identical to KiviMethod (per-channel K / per-token V, G-token groups along
the quant axis, fp16 open tail + sink) EXCEPT the quantizer: uniform
asymmetric RTN -> TurboQuant (per-group-vector L2 norm + random Hadamard
rotation along the quantized axis + Lloyd-Max N(0,1) optimal codebook).

Purpose: isolate the QUANTIZER-LAYER delta (RTN vs TQ) with everything
else held fixed — the A/B the user asked for across the reproduced
papers' common RTN base. Code ported from DartMoQ turboquant_utils;
method: arXiv 2504.19874.
"""
from __future__ import annotations

import torch

from ..quant.turbo import tq_bits_per_elem, tq_dequant, tq_quantize
from .grouped import GroupedOnlineMethod, TileStorage


class TqKiviMethod(GroupedOnlineMethod):
    name = "tqkivi"
    online = True

    def __init__(self, bits_k: int = 2, bits_v: int = 2, group_size: int = 128,
                 meta_bits: int = 32, sink_tokens: int = 0, tq_seed: int = 42,
                 k_rot: str = "d", tq_levels: str = "lm", **kw):
        super().__init__(group_size=group_size, sink_tokens=sink_tokens, **kw)
        self.bits_k, self.bits_v = bits_k, bits_v
        self.meta_bits = meta_bits
        self.tq_seed = tq_seed
        # k_rot: how K's quantization axis interacts with rotation.
        #   'token': per-channel K, rotate the token axis — mathematically
        #            faithful to "rotate the quantized axis" but MIXES the
        #            group's tokens: per-token key structure destroyed,
        #            factcover collapsed to 0.0 (2026-11-16). Kept as the
        #            documented negative control.
        #   'd'   : per-token K, rotate head_dim — coherent per-token keys,
        #            the QuaRot/KVarN direction (dot-product invariant).
        #   'none': per-channel K, Lloyd-Max without rotation — isolates
        #            the codebook gain from the rotation gain.
        #   'channel-rtn': per-channel K with KIVI's RTN codec (adaptive
        #            per-channel scales) — the only K form that survived
        #            2-bit on CoT (KIVI-K-only 0.80); pair with TQ V for
        #            the true 2+2 low-bpw point (2026-11-18).
        assert k_rot in ("token", "d", "none", "channel-rtn")
        self.k_rot = k_rot
        assert tq_levels in ("lm", "uniform")
        self.tq_levels = tq_levels

    def encode_tiles(self, k, v, layer_idx):
        G = self.G
        M = k.shape[2] // G
        if self.k_rot == "d":
            # per-token K along head_dim (same codec as V)
            kq = tq_quantize(k, self.bits_k, self.tq_seed, levels=self.tq_levels)
        elif self.k_rot == "channel-rtn":
            from ..quant.uniform import quantize_asym
            cq, cs, cz = quantize_asym(k.transpose(2, 3), self.bits_k,
                                       dim=-1, group_size=G)
            kq = {"codes": None, "chan": (cq, cs, cz), "bits": self.bits_k,
                  "levels": "channel-rtn"}
        else:
            kq = tq_quantize(k.transpose(2, 3).reshape(
                *k.shape[:2], k.shape[3] * M, G), self.bits_k, self.tq_seed,
                rotate=(self.k_rot == "token"), levels=self.tq_levels)
        # V per-token: vectors of D channels; rotation along head_dim
        vq = tq_quantize(v, self.bits_v, self.tq_seed + 1, levels=self.tq_levels)
        return [TileStorage(
            k_codes=kq["codes"], k_params={"tq": kq, "m": M,
                                           "out_dtype": k.dtype},
            v_codes=vq["codes"], v_params={"tq": vq, "m": M,
                                           "out_dtype": v.dtype},
            bits_k=self.bits_k, bits_v=self.bits_v)]

    def decode_tiles(self, sts, layer_idx):
        assert len(sts) == 1
        st = sts[0]
        if self.k_rot == "d":
            kd = tq_dequant(st.k_params["tq"])        # [B,H,M*G,D]
        elif st.k_params["tq"].get("levels") == "channel-rtn":
            from ..quant.uniform import dequantize_asym
            cq, cs, cz = st.k_params["tq"]["chan"]
            kd = dequantize_asym(cq, cs, cz)          # [B,H,D,M,G]
            B, Hh, D, M, G = kd.shape
            kd = kd.permute(0, 1, 3, 4, 2).reshape(B, Hh, M * G, D)
        else:
            kd = tq_dequant(st.k_params["tq"])        # [B,H,D*M,G]
            B, Hh, DM, G = kd.shape
            D = DM // st.k_params["m"]
            kd = kd.reshape(B, Hh, D, st.k_params["m"], G) \
                   .permute(0, 1, 3, 4, 2).reshape(B, Hh, -1, D)
        vd = tq_dequant(st.v_params["tq"])            # [B,H,M*G,D]
        return kd.to(st.k_params["out_dtype"]), vd.to(st.v_params["out_dtype"])

    def bits_report(self):
        from ..quant.accounting import fields, meta_bpw
        G = self.G
        return {"bpe_k": tq_bits_per_elem({"bits": self.bits_k}, G),
                "bpe_v": tq_bits_per_elem({"bits": self.bits_v}, G),
                "fp16_eq_tokens_per_head": None,
                **fields((self.bits_k + self.bits_v) / 2,
                         meta_bpw(1, "fp32", G),
                         getattr(self, "S", 0) + G // 2),
                "tq_variant": "hadamard_lloydmax"}
