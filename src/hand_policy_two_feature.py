"""Hand/expert policy for the two-feature protein environment."""

from __future__ import annotations

import numpy as np

from env_protein_two_feature import ACTION_HIGH, ACTION_LOW


def real_to_norm(amp: float, sigma: float, offset: float) -> np.ndarray:
    real = np.array([amp, sigma, offset], dtype=np.float32)
    a01 = (real - ACTION_LOW) / (ACTION_HIGH - ACTION_LOW)
    return np.clip(2.0 * a01 - 1.0, -1.0, 1.0).astype(np.float32)


def hand_action_norm(composite_now: float | None = None, amp: float = 5.5, sigma: float = 0.7, offset: float = 1.0) -> np.ndarray:
    """Return an expert-like action in normalized coordinates.

    The composite CV target direction is decreasing for the template-linear
    profile, so a positive offset places the hill behind the system on the
    larger-composite side, following the Ras multi-CV template convention.
    """

    return real_to_norm(amp=amp, sigma=sigma, offset=offset)
