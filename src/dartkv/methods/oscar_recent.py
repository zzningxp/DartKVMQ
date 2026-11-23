"""OSCAR official-layout approximation for our evaluation framework.

The official OSCAR stack (SGLang fork) requires Hopper FA3 kernels
(`_is_fa3_supported` checks compute capability major == 9); it cannot run
on RTX 5090 (SM120). This method reproduces the official *algorithm* in
our framework as a Phase-A approximation, with each deviation explicit:

  sink:    first `n_sink` tokens kept raw (official PREFIX_TOKENS=64)
  recent:  last `n_recent` tokens kept raw (official RECENT_TOKENS=256)
  middle:  per-token INT2 along head_dim (group 128), after rotating
           K by R_K and V by R_V from the official RotationZoo file,
           token-wise percentile clip (K 0.96 / V 0.92), asymmetric
           min-max scale/zero — exactly `_qdec` of the official kernel
           path, but executed in PyTorch (fake quant, dense storage)

Deviation vs official: no fused Triton kernel, dense storage (accounting
is reported separately), and official RotationZoo rotations are used
directly (no local calibration).
"""
from __future__ import annotations

import torch

from ..quant.uniform import quantize_asym, dequantize_asym
from .base import CompressionMethod


def load_official_rotation(path: str, device,
                           key: str = "rotation") -> list[torch.Tensor]:
    """Load official {'layers':{id:{rotation}}} or our {'R_K','R_V'} files.

    Self-calibrated files (scripts/calibrate_oscar.py) pack both rotations
    in one file, so the caller must say which one it wants: key='R_K' for
    K and key='R_V' for V. Official RotationZoo files use 'layers'.
    """
    blob = torch.load(path, map_location="cpu")
    # official zoo files: {'layers': {id: {'rotation': R}}}. Our calibrator
    # stores a bare int under 'layers' (a layer-count tag), hence the isinstance
    # guard before treating it as the official dict.
    if isinstance(blob.get("layers"), dict):
        layers = blob["layers"]
        n = len(layers)
        return [layers[i]["rotation"].to(device, torch.float32)
                if i in layers else layers[str(i)]["rotation"].to(
                    device, torch.float32) for i in range(n)]
    if key in blob:
        return [r.to(device, torch.float32) for r in blob[key]]
    if "R_K" in blob:      # legacy callers that only know the K default
        return [r.to(device, torch.float32) for r in blob["R_K"]]
    raise ValueError(f"unrecognised rotation file: {path}")


class OscarRecentMethod(CompressionMethod):
    name = "oscar_recent"
    online = True

    def __init__(self, bits: int = 2, n_sink: int = 64, n_recent: int = 256,
                 group: int = 128, k_clip: float = 0.96,
                 v_clip: float = 0.92, k_bits: int | None = None,
                 v_bits: int | None = None,
                 k_rot_path: str = "", v_rot_path: str = "", **kw):
        super().__init__(**kw)
        self.bits = int(bits)
        # per-side overrides for the K/V ablation (default: same as bits)
        self.k_bits = int(bits if k_bits is None else k_bits)
        self.v_bits = int(bits if v_bits is None else v_bits)
        self.n_sink, self.n_recent = int(n_sink), int(n_recent)
        self.G = int(group)
        self.k_clip, self.v_clip = float(k_clip), float(v_clip)
        self.k_rot_path, self.v_rot_path = k_rot_path, v_rot_path
        self.RK: list[torch.Tensor] | None = None
        self.RV: list[torch.Tensor] | None = None
        self._sink: dict[int, tuple] = {}
        self._mid: dict[int, tuple] = {}
        self._recent: dict[int, tuple] = {}
        self.events: list[dict] = []

    def init_run(self, ctx):
        super().init_run(ctx)
        assert self.k_rot_path and self.v_rot_path, \
            "oscar_recent needs official k/v rotation paths"
        self.RK = load_official_rotation(self.k_rot_path, ctx.device, "R_K")
        self.RV = load_official_rotation(self.v_rot_path, ctx.device, "R_V")

    # -- quantization (official kernel math, PyTorch fake-quant) -----------
    def _q(self, x, R, clip, l: int, bits: int):
        """x [B,H,t,D] -> fake-quantized, rotated back."""
        xf = x.float() @ R
        tau = torch.quantile(xf.abs(), clip, dim=-1, keepdim=True)
        xf = xf.clamp(-tau, tau)
        g = self.G if xf.shape[-1] % self.G == 0 else None
        q, s, z = quantize_asym(xf, bits, dim=-1, group_size=g)
        d = dequantize_asym(q, s, z).reshape(xf.shape)
        self.events.append({"layer": l, "n_tok": int(x.shape[2]),
                            "bits": bits})
        return (d.float() @ R.T).to(x.dtype)

    # -- CompressionMethod API ---------------------------------------------
    def ingest(self, layer_idx: int, k, v, is_first_pass: bool):
        l = layer_idx
        if l not in self._sink:
            ns = min(self.n_sink, k.shape[2])
            self._sink[l] = (k[:, :, :ns], v[:, :, :ns])
            k, v = k[:, :, ns:], v[:, :, ns:]
            self._mid[l] = (k[:, :, :0], v[:, :, :0])
            self._recent[l] = (k[:, :, :0], v[:, :, :0])
        rk, rv = self._recent[l]
        rk = torch.cat([rk, k], dim=2)
        rv = torch.cat([rv, v], dim=2)
        overflow = rk.shape[2] - self.n_recent
        if overflow > 0:
            ok, ov = rk[:, :, :overflow], rv[:, :, :overflow]
            mk, mv = self._mid[l]
            self._mid[l] = (torch.cat([mk, self._q(ok, self.RK[l],
                                                   self.k_clip, l,
                                                   self.k_bits)], dim=2),
                            torch.cat([mv, self._q(ov, self.RV[l],
                                                   self.v_clip, l,
                                                   self.v_bits)], dim=2))
            rk, rv = rk[:, :, overflow:], rv[:, :, overflow:]
        self._recent[l] = (rk, rv)

    def get_cache(self, layer_idx: int):
        l = layer_idx
        parts_k = [self._sink[l][0], self._mid[l][0], self._recent[l][0]]
        parts_v = [self._sink[l][1], self._mid[l][1], self._recent[l][1]]
        return torch.cat(parts_k, 2), torch.cat(parts_v, 2)

    def stats(self):
        return {"method": self.name, "bits": self.bits,
                "k_bits": self.k_bits, "v_bits": self.v_bits,
                "n_sink": self.n_sink, "n_recent": self.n_recent,
                "quantized_tokens": len(self.events) * self.G,
                "events": self.events[:256]}

    def bits_report(self):
        from ..quant.accounting import fields, meta_bpw
        meta = meta_bpw(2, "bf16", self.G)      # official pool bf16
        return {"bpe_k": self.k_bits + meta, "bpe_v": self.v_bits + meta,
                "fp16_eq_tokens_per_head": None,
                **fields(self.bits, meta, self.n_sink + self.n_recent,
                         "bf16"),
                "official_config": True}
