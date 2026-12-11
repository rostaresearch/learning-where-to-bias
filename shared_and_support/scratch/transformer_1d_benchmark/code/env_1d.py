"""
1D environment for the TransformerPPO adaptive-biasing benchmark.

Mirror of env.py (the 2D Env2D) reduced to one reaction coordinate, on the
DHAM1D manuscript multiwell surface (surface_1d.py). Same free-placement
continuous action: the policy picks (x0, amp, log_sigma) for one Gaussian bias
hill; the particle then runs MD_STEPS_PER_ACTION Langevin steps under the
accumulated bias landscape.

Integrator matches the manuscript: mass 12 amu, friction 1/ps, T 300 K, dt 2 fs.
Same bias-economy / amplitude-ceiling knobs as the 2D env, so the SAME max-amp
caps (AMP_CEILING 8 gentle / 20 aggressive kJ/mol) carry over unchanged.

There is no pathway to preserve in 1D, so the only figure of merit is REACHING
TIME (measured honestly, run-to-completion; see pareto_1d.py for the MFPT/speedup).
"""
import os
import numpy as np
import surface_1d as S


# ---- physics (manuscript integrator) ----
DT_PS = 0.002          # 2 fs
FRICTION = 1.0         # 1/ps
TEMPERATURE_K = 300.0
R_KJ_PER_MOL_K = 8.31446261815324e-3
KT = R_KJ_PER_MOL_K * TEMPERATURE_K     # 2.494 kJ/mol
PARTICLE_MASS = 12.0   # amu (manuscript particle X)

# ---- episode ----
MAX_ACTIONS_PER_EPISODE = int(os.environ.get("MAX_ACTIONS", "30"))
MD_STEPS_PER_ACTION = 400
TARGET_RADIUS = S.TARGET_RADIUS

# ---- action bounds (x0, amp, log_sigma) ----
ACTION_LOW  = np.array([S.BOX_LOW,  1.0, np.log(0.2)], dtype=np.float32)
ACTION_HIGH = np.array([S.BOX_HIGH, 20.0, np.log(1.5)], dtype=np.float32)
_amp_ceiling = os.environ.get("AMP_CEILING")
if _amp_ceiling is not None:
    ACTION_HIGH[1] = float(_amp_ceiling)

BIAS_ECONOMY = float(os.environ.get("BIAS_ECONOMY", "0.0"))
ACTION_DIM = 3

# ---- per-step state: x, vx, dx_to_target ----
STATE_DIM = 3


class Env1D:
    def __init__(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.reset()

    def reset(self, jitter=0.05):
        self.pos = float(S.START + jitter * self.rng.standard_normal())
        self.vel = 0.0
        self.biases = []     # list of (x0, amp, sigma)
        self.action_count = 0
        self.done = False
        return self.observe()

    def observe(self):
        dx_t = S.TARGET - self.pos
        return np.array([self.pos, self.vel, dx_t], dtype=np.float32)

    def distance_to_target(self):
        return float(abs(self.pos - S.TARGET))

    def step(self, action):
        a = np.clip(action, ACTION_LOW, ACTION_HIGH)
        bx, amp, log_sig = float(a[0]), float(a[1]), float(a[2])
        sigma = float(np.exp(log_sig))
        self.biases.append((bx, amp, sigma))

        d_before = self.distance_to_target()

        sigma_v = np.sqrt(2.0 * FRICTION * KT * DT_PS / PARTICLE_MASS)
        for _ in range(MD_STEPS_PER_ACTION):
            F = S.background_F(self.pos) + S.bias_F(self.pos, self.biases)
            self.vel += (F / PARTICLE_MASS) * DT_PS - FRICTION * self.vel * DT_PS
            self.vel += sigma_v * self.rng.standard_normal()
            self.pos += self.vel * DT_PS

        d_after = self.distance_to_target()
        self.action_count += 1

        # ---- reward (identical structure to the 2D env) ----
        progress = (d_before - d_after) * 10.0
        step_pen = -0.5
        bias_cost = -0.02 * amp
        bias_economy = -BIAS_ECONOMY * amp * np.sqrt(2.0 * np.pi) * sigma
        shaping = max(0.0, 2.0 * (2.0 - d_after))       # turns on within 2 units
        reached = d_after < TARGET_RADIUS
        target_bonus = 200.0 if reached else 0.0

        reward = progress + step_pen + bias_cost + bias_economy + shaping + target_bonus

        self.done = reached or self.action_count >= MAX_ACTIONS_PER_EPISODE
        info = {"d_before": d_before, "d_after": d_after, "reached": reached,
                "amp": amp, "sigma": sigma, "bx": bx, "n_biases": len(self.biases)}
        return self.observe(), float(reward), bool(self.done), info
