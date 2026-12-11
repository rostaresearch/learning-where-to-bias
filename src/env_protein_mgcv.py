"""
Tier-1 protein env: the Mg2+-coordination-shell CV2, done right.

This REPLACES the composite / arginine-finger CV2 of env_protein_two_feature.py.
Rationale (see comments_and_reviews/MG_SHELL_FINDING_2026-07-16.md and
RESULTS_FOR_ARASH_2026-07-21.md; env design mirrors mg_shell_2cv/env_protein_mgcv.py):

  CV1 = d(Mg - P)        3.32 -> 8.0 A   pull the phosphate out (the unbound threshold,
                                          not the unreachable 12 A of the old env)
  CV2 = d(Mg - GDP:O3B)  ~3.5 -> 4.0 A   hold the beta-oxygen OUT so a WATER, not GDP,
                                          takes the site Pi vacates
  success = CV1 out AND a water actually enters the shell (CN 2 -> 3)

WHY THIS AND NOT THE OLD CV2:
  - Every GDP-bound crystal structure has Mg = 1 beta-O + Ser17 + 4 waters. Our runs
    end tri-dentate with 2 waters -- not the product, whatever d(Mg-P) says. The shell
    rearrangement is REQUIRED for the product and is too stiff to relax on its own
    (~us water exchange), so it must be biased. A protein-protein CV2 (ARG789-GLU63)
    is soft and orthogonal to release (rho ~ 0.04) -- it silently absorbed the bias.

DESIGN RULES (fix both prior failure modes at once):
  - Two ADDITIVE, INDEPENDENT hills: one CustomBondForce on (Mg,P), a separate one on
    (Mg,O3B). NEVER a multiplicative 2-D Gaussian (soft CV gates off the stiff one) and
    NEVER an unclipped composite scalar (one CV buys the other's shortfall).
  - Reward gain on each CV is CLIPPED at its target; the terminal bonus needs BOTH.
  - The real CV2 signal is a WATER entering (CN 2->3), not a distance already satisfied
    at t=0. So success is gated on CN, not on d(Mg-O3B).

Tier 0 + 6.1 are INHERITED from the fixed ProteinEnv base (PME/PBC/HBonds, primary-cell
shift, one persistent context with pre-allocated hill slots): this env adds a second
hill family into the same context via the _install_bias_forces hook -- no per-step
System deserialise / Context rebuild.

State (8-D): cv1_norm, cv2_norm, cv1_to_target, cv2_to_target, last_amp1, last_amp2,
             cn/6, action_count/MAX.
Action (6-D, [-1,1]): amp1, sig1, off1, amp2, sig2, off2  (two independent hills).
"""
import os
import numpy as np
import openmm
from openmm import unit

from env_protein import (ProteinEnv as _BaseEnv, ATOM1_INDEX, ATOM2_INDEX,
                         PROPAGATION_STEPS, DCDFREQ, _propagate)

# ---- CV atoms (0-based, this PSF; verified against step3_input.psf) ----
MG_INDEX = ATOM1_INDEX          # 7799
P_INDEX  = ATOM2_INDEX          # 7840
GDP_O3B  = 7839                 # the beta-oxygen that usurps Pi's vacated site

# ---- CV ranges ----
START_CV1_A, TARGET_CV1_A = 3.32, 8.00
TARGET_CV1_RADIUS_A = 0.60
# In the BOUND state O3B is already ~3.5 A out; it only swings IN (to ~1.86 A) AFTER Pi
# vacates. So from bound, CV2 is PREVENTIVE (hold O3B out). Normalise CV2 gain over the
# FULL 1.86..4.0 range so an inward collapse is penalised on the same scale.
START_CV2_A, TARGET_CV2_A = 3.49, 4.00
CV2_COLLAPSE_A = 1.86
TARGET_CV2_RADIUS_A = 0.30
# The product signature is a water entering the shell, i.e. CN 2 -> 3, not "O3B is far".
TARGET_CN = 2.80

# ---- water CN switching function (rational -> overflow-safe on the 101 A box) ----
CN_R0_A = 2.6                   # inner-shell midpoint (Angstrom)
CN_N    = 16                    # sharpness (even)

MAX_ACTIONS_PER_EPISODE = int(os.environ.get("MGCV_MAX_ACTIONS", "60"))

STATE_DIM  = 8
ACTION_DIM = 6
#                     amp1  sig1  off1  amp2  sig2  off2
ACTION_LOW  = np.array([1.0, 0.3, -1.5, 1.0, 0.2, -1.0], dtype=np.float32)
ACTION_HIGH = np.array([8.0, 1.0,  1.5, 12.0, 0.8, 1.0], dtype=np.float32)
# amp2 ceiling is higher: Mg-O3B is a stiff bond and CV2's span is smaller than CV1's,
# so the CV2 hills must be tighter and stronger.

_SPAN1 = TARGET_CV1_A - START_CV1_A          # 4.68 A
_SPAN2 = TARGET_CV2_A - CV2_COLLAPSE_A       # 2.14 A (full range, penalises collapse)


def _water_oxygen_indices(psf):
    """All water oxygens (this system: resname HOH, atom name O; 30,664 of them)."""
    out = []
    for i, a in enumerate(psf.atom_list):
        rn = getattr(a.residue, "resname", "")
        if rn in ("HOH", "TIP3", "WAT") and a.name in ("O", "OH2"):
            out.append(i)
    return out


def _clipped_gain(before, after, target):
    """Progress that earns nothing beyond the target, so one CV cannot pay for the other."""
    return min(after, target) - min(before, target)


class ProteinMgCVEnv(_BaseEnv):
    """Two additive, independent Gaussian hills: CV1 = Mg-P, CV2 = Mg-O3B, plus a
    water-coordination success gate. Inherits Tier-0 physics and the 6.1 persistent
    context from ProteinEnv."""

    # enough hill slots for a full episode (see 6.1 machinery in ProteinEnv)
    N_BIAS_SLOTS = MAX_ACTIONS_PER_EPISODE

    def __init__(self, rng=None, verbose=True,
                 propagation_steps=PROPAGATION_STEPS, dcdfreq=DCDFREQ,
                 cv2_enabled=True):
        self.propagation_steps = int(propagation_steps)
        self.dcdfreq = int(dcdfreq)
        # cv2_enabled=False gives the matched Ras-1D control (Gap 4): CV1 (Mg-P) only,
        # same corrected physics, success gated on CV1 alone (no CN requirement). The
        # CV2 hill family is still installed but never activated, so the base, the CV1
        # machinery and the target are byte-identical to the 2-CV run.
        self.cv2_enabled = bool(cv2_enabled)
        super().__init__(rng=rng, verbose=verbose)     # builds context incl. CV2 hills
        self._wat_idx = np.asarray(_water_oxygen_indices(self.psf), dtype=int)
        if self._wat_idx.size == 0:
            raise RuntimeError("no water oxygens found -- CN would be meaningless")
        self.reset()

    # ---- 6.1 hook: add the CV2 (Mg-O3B) hill family into the same context ----
    def _install_bias_forces(self, base_system):
        super()._install_bias_forces(base_system)      # CV1 hills on (Mg, P)
        self._bias_force2 = self._make_slot_force(MG_INDEX, GDP_O3B, self.N_BIAS_SLOTS)
        base_system.addForce(self._bias_force2)
        self._bias_forces.append((self._bias_force2, MG_INDEX, GDP_O3B))

    # ---- CV / CN readouts ----
    def _positions_A(self):
        return np.asarray(self.current_positions.value_in_unit(unit.nanometer)) * 10.0

    def _cv2(self, pos_A):
        return float(np.linalg.norm(pos_A[MG_INDEX] - pos_A[GDP_O3B]))

    def _water_cn(self, pos_A):
        d = np.linalg.norm(pos_A[self._wat_idx] - pos_A[MG_INDEX], axis=1)
        return float(np.sum(1.0 / (1.0 + (d / CN_R0_A) ** CN_N)))

    def reset(self):
        # Seed CV2/CN so the base reset()'s observe() call (ours) has values to read.
        self.current_cv2 = START_CV2_A
        self.current_cn = 2.0
        self.biases2 = []
        super().reset()                                # zeros BOTH hill families, restores state
        pos_A = self._positions_A()
        self.current_cv2 = self._cv2(pos_A)
        self.current_cn = self._water_cn(pos_A)
        self.biases2 = []
        self.last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)   # base set zeros(3)
        return self.observe()

    def observe(self):
        # Defensive: base reset() sets last_action_norm = zeros(3) and calls this before
        # our CV2/CN are refreshed; guard rather than fight the ordering.
        la = np.asarray(getattr(self, "last_action_norm", []), dtype=np.float32)
        amp1_last = float(la[0]) if la.size > 0 else 0.0
        amp2_last = float(la[3]) if la.size > 3 else 0.0
        cv2 = float(getattr(self, "current_cv2", START_CV2_A))
        cn = float(getattr(self, "current_cn", 2.0))
        return np.array([
            (self.current_cv1 - START_CV1_A) / _SPAN1,
            (cv2 - START_CV2_A) / _SPAN2,
            (TARGET_CV1_A - self.current_cv1) / _SPAN1,
            (TARGET_CV2_A - cv2) / _SPAN2,
            amp1_last,
            amp2_last,
            cn / 6.0,
            self.action_count / MAX_ACTIONS_PER_EPISODE,
        ], dtype=np.float32)

    def distance_to_target(self):
        return abs(TARGET_CV1_A - self.current_cv1) + abs(TARGET_CV2_A - self.current_cv2)

    def _action_to_biases(self, a_norm):
        a = np.clip(np.asarray(a_norm, float), -1.0, 1.0)
        u = 0.5 * (a + 1.0)
        v = ACTION_LOW + u * (ACTION_HIGH - ACTION_LOW)
        amp1, sig1, off1, amp2, sig2, off2 = (float(x) for x in v)
        b1 = (amp1, sig1, self.current_cv1 + off1)     # (amp, sigma, center) in A / kcal
        b2 = (amp2, sig2, self.current_cv2 + off2)
        return b1, b2

    def step(self, action_norm):
        a = np.clip(np.asarray(action_norm, float), -1.0, 1.0).astype(np.float32)
        b1, b2 = self._action_to_biases(a)
        self.biases.append(b1)
        self.biases2.append(b2)
        cv1_b, cv2_b = self.current_cv1, self.current_cv2

        # activate this action's hill(s) in the persistent context (6.1). CV1 always;
        # CV2 only when enabled (cv2_enabled=False is the matched Mg-P-only control).
        slot = min(self.action_count, self.N_BIAS_SLOTS - 1)
        self._set_slot(self._bias_force,  ATOM1_INDEX, ATOM2_INDEX, slot,
                       amp_kcal=b1[0], center_A=b1[2], sigma_A=b1[1])
        self._bias_force.updateParametersInContext(self.sim.context)
        if self.cv2_enabled:
            self._set_slot(self._bias_force2, MG_INDEX, GDP_O3B, slot,
                           amp_kcal=b2[0], center_A=b2[2], sigma_A=b2[1])
            self._bias_force2.updateParametersInContext(self.sim.context)

        cv1_traj, final_pos, final_vel = _propagate(self.sim, self.propagation_steps,
                                                    self.dcdfreq, ATOM1_INDEX, ATOM2_INDEX)
        self.current_positions = final_pos
        self.current_velocities = final_vel
        self.current_cv1 = float(cv1_traj[-1]) if len(cv1_traj) else cv1_b
        pos_A = self._positions_A()
        self.current_cv2 = self._cv2(pos_A)
        self.current_cn = self._water_cn(pos_A)

        # per-CV clipped gain; g2 over the full 1.86..4.0 range so an O3B collapse goes
        # strongly negative. With CV2 enabled the terminal bonus requires BOTH; the
        # Mg-P-only control gates success on CV1 alone (the old Ras-1D objective).
        g1 = _clipped_gain(cv1_b, self.current_cv1, TARGET_CV1_A) / _SPAN1
        reached1 = self.current_cv1 >= TARGET_CV1_A - TARGET_CV1_RADIUS_A
        if self.cv2_enabled:
            g2 = _clipped_gain(cv2_b, self.current_cv2, TARGET_CV2_A) / _SPAN2
            reached2 = self.current_cn >= TARGET_CN        # a water actually entered
            reached = bool(reached1 and reached2)
            reward = float(20.0 * g1 + 20.0 * g2
                           - 0.03 * (b1[0] + b2[0])        # bias economy
                           - 0.2                            # step penalty
                           + (10.0 if reached1 else 0.0)
                           + (10.0 if reached2 else 0.0)
                           + (100.0 if reached else 0.0))
        else:
            g2 = 0.0
            reached2 = False
            reached = bool(reached1)
            reward = float(20.0 * g1 - 0.03 * b1[0] - 0.2 + (100.0 if reached else 0.0))

        self.action_count += 1
        self.last_action_norm = a
        self.done = bool(reached) or self.action_count >= MAX_ACTIONS_PER_EPISODE
        info = {"cv1": self.current_cv1, "cv2": self.current_cv2, "cn": self.current_cn,
                "reached": reached, "reached1": reached1, "reached2": reached2,
                "amp1": b1[0], "amp2": b2[0], "n_biases": len(self.biases)}
        return self.observe(), reward, self.done, info


def hand_action_norm(env, amp1=5.0, sig1=0.6, off1=-0.6, amp2=8.0, sig2=0.4, off2=-0.4,
                     hold_cv1_at=None):
    """State-dependent expert. Place a repulsive hill behind each CV (center at cv + offset,
    offset<0) so it is pushed outward.

    Overshoot fix (2026-07-28): the powered n=40 evaluation showed every failure was the same
    thing, the phosphate driven far past its 8 A target (CV1 ~13 A), which starves the
    stochastic water entry and sometimes strips a shell water. So once the phosphate is OUT
    (CV1 >= TARGET_CV1_A) the expert STOPS driving CV1: it drops the CV1 hill to the minimum
    amplitude and places it neutrally (offset 0), instead of the previous ease to 30% while
    still pushing outward. The remaining actions then just hold the GDP oxygen out (CV2) and
    give a water time to take the vacated site. This is a sharper, cleaner signal for BC to
    clone and caps the overshoot even if the policy is a step late to ease. CV2 is unchanged:
    keep holding O3B out.

    Release-depth fix (2026-08-21): the CV1 cap is a PARAMETER, `hold_cv1_at`, defaulting to
    TARGET_CV1_A so every training/eval caller is byte-identical to before. The bias-off
    extension (extend_unbiased.py) needs to drive the phosphate to 12-13 A, well past the
    8 A training target, so that the released state is outside the recapture range; it passes
    its own `hold_cv1_at`. Do NOT change TARGET_CV1_A itself -- it is the reward/success
    target the BC/DAgger/PPO checkpoints were trained against."""
    cap = TARGET_CV1_A if hold_cv1_at is None else float(hold_cv1_at)
    if env.current_cv1 >= cap:
        a1, o1 = float(ACTION_LOW[0]), 0.0     # phosphate is out -> stop pushing it
    else:
        a1, o1 = amp1, off1
    a2 = amp2 * (0.3 if env.current_cv2 >= TARGET_CV2_A else 1.0)
    real = np.array([a1, sig1, o1, a2, sig2, off2], dtype=np.float32)
    u = (real - ACTION_LOW) / (ACTION_HIGH - ACTION_LOW)
    return np.clip(2.0 * u - 1.0, -1.0, 1.0).astype(np.float32)
