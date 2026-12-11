"""Hand/expert policy for the protein multi-CV Fisher env. Push the collective
CV down toward 0 (bound -> unbound), same convention as hand_policy_ras_mcv."""
import numpy as np
from env_protein_multicv import ACTION_LOW, ACTION_HIGH


def real_to_norm(amp, sigma, offset):
    a0 = (amp    - ACTION_LOW[0]) / (ACTION_HIGH[0] - ACTION_LOW[0]) * 2 - 1
    a1 = (sigma  - ACTION_LOW[1]) / (ACTION_HIGH[1] - ACTION_LOW[1]) * 2 - 1
    a2 = (offset - ACTION_LOW[2]) / (ACTION_HIGH[2] - ACTION_LOW[2]) * 2 - 1
    return np.clip(np.array([a0, a1, a2], dtype=np.float32), -1.0, 1.0)


def hand_action_norm(cv_now=None, amp=8.0, sigma=2.0, offset=+4.0):
    """offset > 0 places the Gaussian center BEHIND the system on the collective
    CV axis (at LARGER CV) so the repulsive hill pushes toward SMALLER CV, i.e.
    toward the unbound Fisher targets. amp is in kcal/mol; the collective CV is
    shared across N Fisher distances so a moderately large amp is needed."""
    return real_to_norm(amp=amp, sigma=sigma, offset=offset)
