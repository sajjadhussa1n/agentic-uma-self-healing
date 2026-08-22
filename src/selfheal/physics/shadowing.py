"""Spatially correlated shadow fading.

A unit-variance Gaussian field with Gudmundson (1991) exponential
autocorrelation -- the same correlation structure that underlies the 3GPP
spatial-consistency procedure (TR 38.901 Sec. 7.6.3), reduced to a single
scalar field per site because SINR needs no DS/AS/K-factor consistency.

The field is drawn **once per site** at network build time and then frozen for
the lifetime of the network. That matters far more than it looks: the
compensation loop re-evaluates KPIs after every actuator change, so if the
shadowing were re-randomised per call, the agent's reward would be dominated by
fresh noise instead of by the effect of its own action.
"""

from __future__ import annotations

import numpy as np

__all__ = ["generate_correlated_shadow_field"]


def generate_correlated_shadow_field(ue_positions, dcorr_m: float, seed=None) -> np.ndarray:
    """Return a unit-variance correlated Gaussian sample, one value per UE.

    Multiply by the per-link ``sigma`` (LOS or NLOS) to obtain dB shadowing.
    """
    rng = np.random.RandomState(seed)
    pts = np.asarray(ue_positions, dtype=float)
    n = len(pts)
    dist = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    cov = np.exp(-dist / dcorr_m) + np.eye(n) * 1e-6   # jitter for Cholesky stability
    chol = np.linalg.cholesky(cov)
    return chol @ rng.standard_normal(n)
