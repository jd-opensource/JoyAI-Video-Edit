"""History noise: store each finished chunk's KV from a lightly re-noised latent.

Each chunk is denoised in a few steps while attending to the stored KV of the
previous chunk. That KV is computed from the previous chunk's output at
timestep 0, as if the output were exact, so fine detail the model invents in
one chunk is copied into the next. Without a periodic KV reset this can build
up over a few minutes into speckle and a glassy, mosaic-like texture.

With history noise ``sigma`` > 0, each chunk's KV is stored from a copy whose
fine detail (the latent minus a 5x5 blur) is partly replaced by noise of the
same energy, at timestep ``sigma * 1000`` (the scheduler's flow-matching
convention). Broad shapes and motion carry over; inherited fine detail is
treated as uncertain instead of exact. The scene's first chunk (the sink) is
always stored clean.

At sigma 0.0 (the default) the stored latent and timestep are exactly the
original ones, so output is unchanged.
"""
from __future__ import annotations

import math

MAX_HISTORY_NOISE = 0.5


def validate_history_noise(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"history noise must be a number in [0, {MAX_HISTORY_NOISE}]")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= MAX_HISTORY_NOISE:
        raise ValueError(f"history noise must be a number in [0, {MAX_HISTORY_NOISE}]")
    return value


_BLUR_KERNELS: dict = {}


def _blur_kernel(device, dtype, channels: int):
    # Built once per (device, dtype, channels) and reused. Building it inside a
    # CUDA graph capture would be a host-to-device copy, which breaks the
    # capture; the graph runner's eager warm-up pass builds it first.
    key = (str(device), dtype, channels)
    kernel = _BLUR_KERNELS.get(key)
    if kernel is None:
        import torch

        k1 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=dtype) / 16.0
        kernel = (k1[:, None] * k1[None, :]).expand(channels, 1, 5, 5).contiguous().to(device)
        _BLUR_KERNELS[key] = kernel
    return kernel


def latent_blur(x):
    """5x5 binomial blur over the spatial dims of a (B, C, T, H, W) latent."""
    import torch.nn.functional as F

    b, c, t, h, w = x.shape
    flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    out = F.conv2d(F.pad(flat, (2, 2, 2, 2), mode="replicate"), _blur_kernel(x.device, x.dtype, c), groups=c)
    return out.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


def unit_fine_noise(shape, generator, device):
    """Float32 Gaussian noise with its blurred part removed, scaled to unit std."""
    import torch

    noise = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    high = noise - latent_blur(noise)
    return high / high.std().clamp_min(1e-6)


def mix_history(clean32, noise32, sigma):
    """Replace a ``sigma`` share of the latent's fine detail with noise of the same energy.

    ``clean32`` and ``noise32`` are float32, ``noise32`` from ``unit_fine_noise``.
    ``sigma`` is a float or a 0-dim tensor (the graph runner's buffer). At sigma 0
    the result equals ``clean32``.
    """
    high = clean32 - latent_blur(clean32)
    return clean32 + sigma * (noise32 * high.std() - high)


def noisy_history_latents(clean, sigma: float, generator=None):
    """Return ``(latents, timestep)`` to store a finished chunk's KV from.

    At sigma 0 this returns ``clean`` itself and timestep 0.0 without drawing noise.
    """
    if sigma <= 0.0:
        return clean, 0.0
    noise = unit_fine_noise(clean.shape, generator, clean.device)
    return mix_history(clean.float(), noise, sigma).to(clean.dtype), sigma * 1000.0
