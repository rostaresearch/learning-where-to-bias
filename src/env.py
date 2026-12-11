"""
Clean 2D environment for TransformerPPO experiment.

Free-placement continuous action space: the policy directly picks a 4-D
action (x, y, amp, log_sigma) — no "place behind current position" rule,
no discrete bins. The point is to see whether the architecture can learn
where to place bias without us telling it.

Per-action MD chunk: K Langevin steps under the accumulated bias landscape.
Episode ends when the particle reaches within TARGET_RADIUS of TARGET, or
when MAX_ACTIONS_PER_EPISODE is reached.
"""
import numpy as np
import surface as S


# ---- physics ----
DT_PS = 0.002          # ps per MD step
FRICTION = 1.0         # 1/ps  (inertial Langevin)
TEMPERATURE_K = 300.0
R_KJ_PER_MOL_K = 8.31446261815324e-3
KT = R_KJ_PER_MOL_K * TEMPERATURE_K
PARTICLE_MASS = 1.0    # amu  (matches Arash)

# ---- episode ----
MAX_ACTIONS_PER_EPISODE = 30
MD_STEPS_PER_ACTION = 400   # 0.8 ps per action chunk — let bias actually act
TARGET_RADIUS = S.TARGET_RADIUS

# ---- action bounds (continuous, the policy outputs in these ranges) ----
# amp ceiling is intentionally well above the analytical barrier height
# (~12.55 kJ/mol) so the policy CAN push past in a single deposition.
ACTION_LOW  = np.array([S.BOX_LOW,  S.BOX_LOW,  1.0, np.log(0.2)], dtype=np.float32)
ACTION_HIGH = np.array([S.BOX_HIGH, S.BOX_HIGH, 20.0, np.log(1.5)], dtype=np.float32)
ACTION_DIM  = 4

# ---- per-step state ----
STATE_DIM = 6   # x, y, vx, vy, dx_to_target, dy_to_target


class Env2D:
    def __init__(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.reset()

    def reset(self, jitter=0.05):
        # tiny jitter so episodes are not identical
        self.pos = S.START + jitter * self.rng.standard_normal(2)
        self.vel = np.zeros(2)
        self.biases = []     # list of (x0, y0, amp, sigma)
        self.action_count = 0
        self.done = False
        return self.observe()

    def observe(self):
        dx_t = S.TARGET[0] - self.pos[0]
        dy_t = S.TARGET[1] - self.pos[1]
        return np.array([self.pos[0], self.pos[1], self.vel[0], self.vel[1], dx_t, dy_t],
                        dtype=np.float32)

    def distance_to_target(self):
        return float(np.linalg.norm(self.pos - S.TARGET))

    def step(self, action):
        """
        action: 4-vector in the ACTION_LOW..ACTION_HIGH box:
                (x_bias, y_bias, amp_kj, log_sigma)
        Returns: (next_state, reward, done, info)
        """
        a = np.clip(action, ACTION_LOW, ACTION_HIGH)
        bx, by, amp, log_sig = float(a[0]), float(a[1]), float(a[2]), float(a[3])
        sigma = float(np.exp(log_sig))
        self.biases.append((bx, by, amp, sigma))

        d_before = self.distance_to_target()

        # Langevin MD with current accumulated bias landscape
        for _ in range(MD_STEPS_PER_ACTION):
            Fbg = S.background_F(self.pos[0], self.pos[1])
            Fbi = S.bias_F(self.pos[0], self.pos[1], self.biases)
            Fx = Fbg[0] + Fbi[0]
            Fy = Fbg[1] + Fbi[1]
            # BAOAB-ish Langevin: simplified
            sigma_v = np.sqrt(2.0 * FRICTION * KT * DT_PS / PARTICLE_MASS)
            self.vel[0] += (Fx / PARTICLE_MASS) * DT_PS - FRICTION * self.vel[0] * DT_PS
            self.vel[0] += sigma_v * self.rng.standard_normal()
            self.vel[1] += (Fy / PARTICLE_MASS) * DT_PS - FRICTION * self.vel[1] * DT_PS
            self.vel[1] += sigma_v * self.rng.standard_normal()
            self.pos[0] += self.vel[0] * DT_PS
            self.pos[1] += self.vel[1] * DT_PS

        d_after = self.distance_to_target()
        self.action_count += 1

        # ---- reward ----
        # 1. progress: positive when distance decreases
        progress = (d_before - d_after) * 10.0
        # 2. step penalty: encourage few actions
        step_pen = -0.5
        # 3. bias-energy cost: small absolute, scaled so even max-amp is < target_bonus / steps
        bias_cost = -0.02 * amp
        # 4. shaping: small per-step reward when getting close to target
        shaping = max(0.0, 2.0 * (3.0 - d_after))  # turns on within 3 nm
        # 5. terminal bonus
        reached = d_after < TARGET_RADIUS
        target_bonus = 200.0 if reached else 0.0

        reward = progress + step_pen + bias_cost + shaping + target_bonus

        self.done = reached or self.action_count >= MAX_ACTIONS_PER_EPISODE
        info = {
            "d_before": d_before, "d_after": d_after,
            "reached": reached, "amp": amp, "sigma": sigma,
            "bx": bx, "by": by, "n_biases": len(self.biases),
        }
        return self.observe(), float(reward), bool(self.done), info
