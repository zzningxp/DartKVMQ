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

import os
import time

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
        # DARTKV_SEAL_BATCH=C (C >= 1): quantize C tokens per pass instead of
        # one per decode step. The quantizer is a few dozen small kernels;
        # run once per layer per step they were most of the decode time of
        # the quantized runs (2-bit took 2.4x BF16, 2026-11-26). A token is
        # then quantized up to C-1 steps before it leaves the raw window,
        # but the model sees the same K/V at every step: raw inside the
        # window, quantized outside it. 0 (the default): one per step.
        self.seal_batch = max(0, int(os.environ.get("DARTKV_SEAL_BATCH", "0")))
        self._t: dict[int, int] = {}    # batched mode: tokens ingested per layer
        # DARTKV_PROFILE=1 (2026-11-27 19:00): the write side too. `ingest`
        # (a decode step's token quantized and the window moved on) and the
        # whole decode step, from one pass boundary to the next, so that what
        # is left over the attention wrapper, the keep bookkeeping and the
        # cache reads is the model's layers and the sampler. Reported by
        # OscarRefine.stats() as refine.profile
        self.profile = bool(os.environ.get("DARTKV_PROFILE"))
        self._prof_in = {"ingest": 0.0, "calls": 0}
        self._prof_step = {"wall": 0.0, "n": 0}
        self._prof_t = None

    def init_run(self, ctx):
        super().init_run(ctx)
        assert self.k_rot_path and self.v_rot_path, \
            "oscar_recent needs official k/v rotation paths"
        self.RK = load_official_rotation(self.k_rot_path, ctx.device, "R_K")
        self.RV = load_official_rotation(self.v_rot_path, ctx.device, "R_V")

    # -- quantization (official kernel math, PyTorch fake-quant) -----------
    def _q(self, x, R, clip, l: int, bits: int, chunk: int = 2048):
        """x [B,H,t,D] -> fake-quantized, rotated back.

        Long prefill spans (32k+) are quantized in token chunks: one
        [B*H*t, D] @ [D, D] GEMM over the whole prompt hit CUBLAS internal
        errors on SM120 at 32k. Chunking is exact — the clip is token-wise
        and the group scale is per token — it only bounds the temporaries.
        """
        outs = []
        for i in range(0, x.shape[2], chunk):
            seg = x[:, :, i:i + chunk]
            xf = seg.float() @ R
            tau = torch.quantile(xf.abs(), clip, dim=-1, keepdim=True)
            xf = xf.clamp(-tau, tau)
            g = self.G if xf.shape[-1] % self.G == 0 else None
            q, s, z = quantize_asym(xf, bits, dim=-1, group_size=g)
            d = dequantize_asym(q, s, z).reshape(xf.shape)
            outs.append((d.float() @ R.T).to(x.dtype))
        self.events.append({"layer": l, "n_tok": int(x.shape[2]),
                            "bits": bits})
        return torch.cat(outs, dim=2)

    # -- CompressionMethod API ---------------------------------------------
    def on_pass_end(self, kind: str):
        if self.profile:
            now = time.perf_counter()
            if kind == "decode" and self._prof_t is not None:
                self._prof_step["wall"] += now - self._prof_t
                self._prof_step["n"] += 1
            self._prof_t = now

    def ingest(self, layer_idx: int, k, v, is_first_pass: bool):
        if not self.profile:
            return self._ingest(layer_idx, k, v, is_first_pass)
        t_enter = time.perf_counter()
        try:
            return self._ingest(layer_idx, k, v, is_first_pass)
        finally:
            if not is_first_pass:                    # the decode writes only
                self._prof_in["ingest"] += time.perf_counter() - t_enter
                self._prof_in["calls"] += 1

    def _ingest(self, layer_idx: int, k, v, is_first_pass: bool):
        l = layer_idx
        if l not in self._sink:
            ns = min(self.n_sink, k.shape[2])
            # copied for the same reason as the window below: these were
            # views of the raw prompt's K/V
            self._sink[l] = (k[:, :, :ns].clone(), v[:, :, :ns].clone())
            k, v = k[:, :, ns:], v[:, :, ns:]
            self._mid[l] = (k[:, :, :0], v[:, :, :0])
            self._recent[l] = (k[:, :, :0], v[:, :, :0])
            if self.seal_batch:
                self._t[l] = ns
        if self.seal_batch:
            self._ingest_batched(l, k, v, is_first_pass)
            return
        rk, rv = self._recent[l]
        rk = torch.cat([rk, k], dim=2)
        rv = torch.cat([rv, v], dim=2)
        overflow = rk.shape[2] - self.n_recent
        if overflow > 0:
            self._seal(l, rk[:, :, :overflow], rv[:, :, :overflow])
            # copy the window out: a slice is a view of the whole span, and
            # after a prefill that span is the raw prompt (4 GB held per
            # 32k on Llama-8B; found at the 2-bit RULER ladder, 2026-11-24)
            rk, rv = rk[:, :, overflow:].clone(), rv[:, :, overflow:].clone()
        self._recent[l] = (rk, rv)

    def _ingest_batched(self, l: int, k, v, is_first_pass: bool):
        """`ingest` with tokens quantized `seal_batch` at a time.

        `_recent` then holds the raw K/V of the window and of the tokens
        not yet quantized; `_mid` may run up to `seal_batch - 1` tokens
        ahead of the window. `get_cache` shows the tokens outside the
        window from `_mid` and the window raw, as with one token per step.
        """
        ns = self._sink[l][0].shape[2]
        self._t[l] += k.shape[2]
        t = self._t[l]
        rk, rv = self._recent[l]
        rk, rv = torch.cat([rk, k], dim=2), torch.cat([rv, v], dim=2)
        mk, mv = self._mid[l]
        while mk.shape[2] < t - ns - self.n_recent:
            # a prompt or a prefill chunk is sealed as one span (in the
            # 2048-token chunks of `_q`); decode seals `seal_batch` tokens
            take = (t - ns - mk.shape[2] if is_first_pass else
                    min(self.seal_batch, t - ns - mk.shape[2]))
            off = mk.shape[2] - (t - ns - rk.shape[2])
            self._seal(l, rk[:, :, off:off + take], rv[:, :, off:off + take])
            mk, mv = self._mid[l]
        drop = rk.shape[2] - min(rk.shape[2], self.n_recent)
        if drop:
            # a copy: right after the prompt these are views of the raw K/V
            rk, rv = rk[:, :, drop:].clone(), rv[:, :, drop:].clone()
        self._recent[l] = (rk, rv)

    def _seal(self, l: int, ok, ov):
        """Tokens leaving the recent window enter the quantized middle."""
        mk, mv = self._mid[l]
        self._mid[l] = (torch.cat([mk, self._q(ok, self.RK[l],
                                               self.k_clip, l,
                                               self.k_bits)], dim=2),
                        torch.cat([mv, self._q(ov, self.RV[l],
                                               self.v_clip, l,
                                               self.v_bits)], dim=2))

    def get_cache(self, layer_idx: int):
        l = layer_idx
        if self.seal_batch:
            ns = self._sink[l][0].shape[2]
            mk, mv = self._mid[l]
            rk, rv = self._recent[l]
            win = min(self.n_recent, self._t[l] - ns)   # shown raw
            n_mid = self._t[l] - ns - win                # outside the window: sealed
            r0 = rk.shape[2] - win
            parts_k = [self._sink[l][0], mk[:, :, :n_mid], rk[:, :, r0:]]
            parts_v = [self._sink[l][1], mv[:, :, :n_mid], rv[:, :, r0:]]
            return torch.cat(parts_k, 2), torch.cat(parts_v, 2)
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
        # the payload per K and V element: K and V may differ (K@4, V@2 gives 3;
        # it was the base `bits` whatever K was, 2026-11-27)
        return {"bpe_k": self.k_bits + meta, "bpe_v": self.v_bits + meta,
                "fp16_eq_tokens_per_head": None,
                **fields((self.k_bits + self.v_bits) / 2, meta,
                         self.n_sink + self.n_recent, "bf16"),
                "official_config": True}
