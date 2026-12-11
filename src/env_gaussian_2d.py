"""
Canonical 2-D analytical environment (Fig 3 of the paper).

This is the SAME environment as ``env.py`` (``Env2D`` on the 9-well + ridge
surface from ``surface.py``); this module exposes it under the paper's
canonical name ``env_gaussian_2d`` and is the entry point the 2-D analytical
method-comparison sweep imports.

We deliberately re-export rather than duplicate the physics so the 1-D
baseline (Fig 2, Congyu) and the 2-D extension (Fig 3) can never drift out of
sync: both drive the identical Langevin integrator, surface, action bounds and
reward.  See ``env.py`` for the implementation and ``surface.py`` for the PES.

Usage (identical API to env.py):

    from env_gaussian_2d import Env2D, ACTION_LOW, ACTION_HIGH, ACTION_DIM, \
        STATE_DIM, MAX_ACTIONS_PER_EPISODE
    env = Env2D(rng=np.random.default_rng(0))
"""
from env import (  # noqa: F401  (re-export)
    Env2D,
    ACTION_LOW,
    ACTION_HIGH,
    ACTION_DIM,
    STATE_DIM,
    MAX_ACTIONS_PER_EPISODE,
    MD_STEPS_PER_ACTION,
    DT_PS,
    FRICTION,
    TEMPERATURE_K,
    KT,
)
import surface as S  # noqa: F401  (re-export the PES for downstream analysis)

__all__ = [
    "Env2D",
    "ACTION_LOW",
    "ACTION_HIGH",
    "ACTION_DIM",
    "STATE_DIM",
    "MAX_ACTIONS_PER_EPISODE",
    "MD_STEPS_PER_ACTION",
    "DT_PS",
    "FRICTION",
    "TEMPERATURE_K",
    "KT",
    "S",
]
