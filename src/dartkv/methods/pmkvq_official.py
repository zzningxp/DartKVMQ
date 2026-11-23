"""Official PM-KVQ runtime semantics (progressive fake-quant dense).

Port of external/PM-KVQ
`pm_kvq/quantization/methods/pm_kvq/progressive/progressive_modeling_qwen2.py`
into the method API. The official `fake` backend keeps the cache dense and
writes fake-quantized values (dequantized codes) in place; quantization is
therefore accuracy-equivalent but not memory-saving. That is exactly what
this class does, so Phase A comparisons are on the paper's runtime, not on
our legacy code-domain cache port (`PmKvqMethod`).

Behaviour per layer:
  - sink: first `n_sink` tokens at sink_bits (16)
  - window: last `n_window` tokens at window_bits (16)
  - middle: at current n_kv_bits, starting at init_bits (16)
  - tokens leaving the window are quantized at the current n_kv_bits
  - after each ingest, memory is checked in MB against `budget_mb`
    (number_per_token * sum(bits) / 8 / 1024 / 1024); if over budget the
    middle bit-width halves (16->8->4->2) and the whole middle is
    re-quantized from its current values (Equivalent Right Shift).
"""
from __future__ import annotations

import torch

from ..quant.uniform import quantize_asym, dequantize_asym
from .base import CompressionMethod


class PmKvqOfficialMethod(CompressionMethod):
    name = "pmkvq_official"
    online = True

    def __init__(self, budget_mb: float = 8.0, n_sink: int = 1,
                 sink_bits: int = 16, n_window: int = 128,
                 window_bits: int = 16, init_bits: int = 16,
                 min_bits: int = 2, group: int = 128, **kw):
        super().__init__(**kw)
        self.budget_mb = float(budget_mb)
        self.n_sink, self.sink_bits = int(n_sink), int(sink_bits)
        self.n_window, self.window_bits = int(n_window), int(window_bits)
        self.init_bits, self.min_bits = int(init_bits), int(min_bits)
        self.group = int(group)
        # official keeps n_kv_bits PER LAYER; a global width lets the first
        # layer's halving cascade through all others (bug found 2026-11-21:
        # AIME long responses dropped to 2-bit prematurely)
        self._bits: dict[int, int] = {}
        self._k: dict[int, torch.Tensor] = {}
        self._v: dict[int, torch.Tensor] = {}
        self._nb: dict[int, torch.Tensor] = {}      # per-token bits
        self._mid_quant_end: dict[int, int] = {}    # middle already quantized
        self.events: list[dict] = []

    # -- helpers ------------------------------------------------------------
    def _npt(self) -> int:
        """Bits per token across K and V (official number_per_token)."""
        return 2 * self.ctx.num_kv_heads * self.ctx.head_dim

    def _mem_mb(self, l: int) -> float:
        return self._npt() * float(self._nb[l].float().sum()) / 8 / 1024 / 1024

    def _quant_slice(self, l: int, a: int, b: int, bits: int):
        if b <= a:
            return
        for buf in (self._k[l], self._v[l]):
            seg = buf[:, :, a:b]
            q, s, z = quantize_asym(seg, bits, dim=-1,
                                    group_size=self.group
                                    if seg.shape[-1] % self.group == 0 else None)
            d = dequantize_asym(q, s, z).reshape(seg.shape)
            buf[:, :, a:b] = d.to(buf.dtype)
        self._nb[l][a:b] = bits

    def _apply_policy(self, l: int):
        T = self._k[l].shape[2]
        cur = self._bits.setdefault(l, self.init_bits)
        sink_end = min(self.n_sink, T)
        win_start = max(sink_end, T - self.n_window)
        # middle = [sink_end, win_start); quantize newly entered tokens
        done = self._mid_quant_end.get(l, sink_end)
        a = max(done, sink_end)
        if win_start > a:
            self._quant_slice(l, a, win_start, cur)
            self._mid_quant_end[l] = win_start
        # budget: halve and re-quantize the whole middle (cascade)
        guard = 0
        while (self.budget_mb > 0 and self._mem_mb(l) > self.budget_mb
               and cur > self.min_bits):
            cur //= 2
            self._bits[l] = cur
            self._quant_slice(l, sink_end, win_start, cur)
            self.events.append({"layer": l, "at_token": int(T),
                                "new_bits": cur,
                                "mem_mb": self._mem_mb(l)})
            guard += 1
            assert guard < 8, "pmkvq official halving runaway"

    # -- CompressionMethod API ---------------------------------------------
    def ingest(self, layer_idx: int, k, v, is_first_pass: bool):
        l = layer_idx
        if l not in self._k:
            self._k[l] = k.clone()
            self._v[l] = v.clone()
            self._nb[l] = torch.full((k.shape[2],), self.window_bits,
                                     dtype=torch.int32, device=k.device)
            self._mid_quant_end[l] = min(self.n_sink, k.shape[2])
            # sink is placed at sink_bits on arrival (official quantizer)
            if self.sink_bits != self.window_bits:
                self._quant_slice(l, 0, min(self.n_sink, k.shape[2]),
                                  self.sink_bits)
        else:
            self._k[l] = torch.cat([self._k[l], k], dim=2)
            self._v[l] = torch.cat([self._v[l], v], dim=2)
            self._nb[l] = torch.cat([
                self._nb[l],
                torch.full((k.shape[2],), self.window_bits,
                           dtype=torch.int32, device=k.device)])
        self._apply_policy(l)

    def get_cache(self, layer_idx: int):
        # dense buffer already holds raw sink/recent and fake-quant middle;
        # returning it directly avoids a full-cache copy per decode step
        return self._k[layer_idx], self._v[layer_idx]

    def stats(self) -> dict:
        from collections import Counter
        h = Counter()
        for nb in self._nb.values():
            for b, c in zip(*torch.unique(nb, return_counts=True)):
                h[int(b)] += int(c)
        return {"method": self.name, "layer_bits": dict(self._bits),
                "nb_len": {l: int(nb.numel()) for l, nb in self._nb.items()},
                "cache_len": {l: int(self._k[l].shape[2])
                               for l in self._k},
                "tokens_by_bits": dict(h), "halving_events": len(self.events),
                "events": self.events[:512],
                "mem_mb_last": ({l: round(self._mem_mb(l), 3)
                                 for l in self._nb} if self._nb else {})}

    def bits_report(self):
        if not self._nb:
            return {"bpe_k": None, "bpe_v": None,
                    "fp16_eq_tokens_per_head": None}
        from ..quant.accounting import fields, meta_bpw
        tot_tok = sum(nb.numel() for nb in self._nb.values())
        tot_bits = sum(float(nb.float().sum()) for nb in self._nb.values())
        payload = tot_bits / tot_tok if tot_tok else None
        # scale+zero per (token, head) for K and V, param_dtype dependent
        from ..quant.uniform import get_param_dtype
        meta = 2 * meta_bpw(2, get_param_dtype(), self.ctx.head_dim) / 2
        return {"bpe_k": payload, "bpe_v": None,
                "fp16_eq_tokens_per_head": None,
                **fields(payload, meta, self.n_sink + self.n_window,
                         get_param_dtype()),
                "official_config": True,
                "budget_mb": self.budget_mb}
