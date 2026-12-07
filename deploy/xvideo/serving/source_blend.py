"""Source blend: mix the input video latent into each chunk's starting noise.

At blend 0.0 (the default), the starting noise is returned untouched, so output
is identical to running without this control. Small values (roughly 0.01 to 0.1)
pull generated chunks closer to the input's shapes and motion without touching
the KV cache or resetting the session.
"""
from __future__ import annotations

import math

MAX_BLEND = 0.5


def validate_blend(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"source blend must be a number in [0, {MAX_BLEND}]")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= MAX_BLEND:
        raise ValueError(f"source blend must be a number in [0, {MAX_BLEND}]")
    return value


def apply_source_blend(noise, ref_latent, blend: float):
    """Return starting latents for one chunk without modifying arguments."""
    import torch

    if blend == 0.0:
        return noise
    return torch.lerp(noise, ref_latent.to(noise.dtype), blend)
