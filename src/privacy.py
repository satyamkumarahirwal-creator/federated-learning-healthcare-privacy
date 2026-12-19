"""Differential privacy for model updates.

Before an update leaves a hospital it is clipped (so one hospital cannot
have unlimited influence) and Gaussian noise is added (so the contribution
of any single patient is hidden). Higher noise = stronger privacy but
slightly lower accuracy. This trade-off is measured in main.py.
"""
import numpy as np


def privatize_update(delta_w, delta_b, clip_norm=1.0, noise_sigma=0.0, rng=None):
    rng = rng or np.random.default_rng()
    norm = np.linalg.norm(delta_w)
    if norm > clip_norm:
        factor = clip_norm / norm
        delta_w = delta_w * factor
        delta_b = delta_b * factor
    if noise_sigma > 0:
        delta_w = delta_w + rng.normal(0, noise_sigma, size=delta_w.shape)
        delta_b = delta_b + rng.normal(0, noise_sigma)
    return delta_w, float(delta_b)
