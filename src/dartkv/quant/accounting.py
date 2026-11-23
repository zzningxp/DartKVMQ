"""BPE accounting helpers: payload vs metadata vs effective bits/element.

Audit 2026-11-20: "2-bit" labels conflate three different quantities.
Report them separately:
  payload_bpw      pure code bits per quantized element
  metadata_bpw     scale/zero/norm bits per quantized element
  protection       sink/window/recent tokens kept at 16-bit
  effective_bpe    total bits per KV element at the ACTUAL context length
"""
from __future__ import annotations

PARAM_BITS = {"fp32": 32, "fp16": 16, "bf16": 16, "fp8": 8}


def meta_bpw(n_params: int, param_dtype: str, group: int) -> float:
    """Bits per element for `n_params` per-group side values."""
    return n_params * PARAM_BITS[param_dtype] / float(group)


def effective_bpe(payload_bpw, metadata_bpw, protection_tokens,
                  total_tokens, protect_bits: int = 16):
    """Bits per KV element over a cache of `total_tokens` tokens.

    The quantized region pays payload+metadata; protected tokens pay
    `protect_bits` (16 = fp16/bf16).
    """
    if not payload_bpw or total_tokens <= 0:
        return None
    p = min(float(protection_tokens or 0), float(total_tokens))
    q = float(total_tokens) - p
    return ((float(payload_bpw) + float(metadata_bpw or 0.0)) * q
            + protect_bits * p) / float(total_tokens)


def fields(payload_bpw, metadata_bpw, protection_tokens,
           param_dtype: str = "fp32") -> dict:
    """Standard bits_report additions for a method."""
    return {"payload_bpw": payload_bpw,
            "metadata_bpw": metadata_bpw,
            "protection_tokens": float(protection_tokens or 0),
            "param_dtype": param_dtype}
