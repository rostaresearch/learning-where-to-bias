"""
Mg-shell 3-CV env (6 Oct 2026): CV3 = Thr35 disengagement, CV2 retargeted to the GDP donors.

Agreed design (comments_and_reviews/MESSAGE_TO_ARASH_2026-08-14.md, REPLY_TO_EDINA_2026-08-14.md): add a third
additive hill family on Mg-Thr35(OG1), push it gently 2 -> ~4.5 A, gate success on Pi-out AND Thr35-out AND
water-in, and raise the water target toward the 4-water GDP shell.

CV2 retargeting (shell-repair pilot, reproducibility/runs/shell_repair_pilot_20261005_01/REPORT.md): releasing Thr35
alone (protein-only drive) let the GDP alpha-oxygen O1A take the free site (0/2 runs reached four waters), and the
2-CV env's CV2 (push the beta-oxygen O3B away) is what strips the beta donor and lets alpha bind. Releasing the alpha
donor while keeping one beta donor formed the reference shell in 4/4 runs. So CV2 is no longer d(Mg-O3B):

  CV1 = d(Mg - P)                         3.32 -> 8.0 A        Pi out (unchanged)
  CV2 = CN_alpha + (CN_beta - 1)^2 + CN_prot                  target 0 = no alpha donor, exactly one beta donor,
        no protein O donor other than Ser17 OG (CN_prot: every protein O within 9 A of Mg at the start, except
        Ser17 OG and Thr35 OG1; added after the v2 expert episode, where Asp57 OD1+OD2 took the two vacated sites)
        (CN = sum 1/(1+(r/2.6 A)^12) over O1A,O2A  resp.  O1B,O2B,O3B)
        alpha entry, a second beta donor (bidentate) and loss of beta all RAISE CV2.
        (v1 used CN_alpha - CN_beta, target -1. The first expert episode showed it is degenerate: alpha 0.6 + beta 2.0
        gives -1.4, inside tolerance, so the expert never reacted while GDP filled the vacated sites.)
  CV3 = d(Mg - Thr35 OG1)                 ~2.0 -> 4.5 A        Thr35 out (pushed gently, Edina's caution)
  success = Pi out AND Thr35 out AND GDP shell correct AND water CN >= 3.5 (four waters)

Same design rules as the 2-CV env: independent ADDITIVE hill families in one persistent context (6.1 slot machinery),
clipped per-CV gains so no CV pays for another, terminal bonus only when all gates hold. CV2 hills live on a
CustomCVForce (the CV is a coordination number, not a pair distance); each slot is three global parameters updated in
place, so there is still no Context rebuild.

State (11-D): cv1_norm, cv1_to_target, cv2/2, -cv2/2, cv3_norm, cv3_to_target,
              last_amp1, last_amp2, last_amp3, water_cn/6, action_count/MAX.
Action (9-D, [-1,1]): amp1, sig1, off1, amp2, sig2, off2, amp3, sig3, off3.
"""
import os
import numpy as np
import openmm
from openmm import unit

from env_protein import (ProteinEnv as _BaseEnv, ATOM1_INDEX, ATOM2_INDEX,
                         PROPAGATION_STEPS, DCDFREQ, _propagate)

# ---- atoms (0-based, step3_input.psf; checked against the shell-repair pilot registry) ----
MG_INDEX = ATOM1_INDEX          # 7799
P_INDEX = ATOM2_INDEX           # 7840 (H2PO4 P)
THR35_OG1 = 526
GDP_ALPHA_O = (7833, 7834)      # O1A, O2A (terminal alpha oxygens)
GDP_BETA_O = (7837, 7838, 7839)  # O1B, O2B, O3B (terminal beta oxygens)

# ---- targets ----
# Release depth (8 Oct 2026): Pi is pushed to >= 10 A before the episode can succeed, the depth of the shell-repair
# pilot's wall. With the v3 target (8.0 +- 0.6 A, i.e. success at 7.4 A) the learned policy released Pi at 7.4 A and,
# once all bias was removed, Pi fell back to ~5 A within 2 ps although the first shell stayed canonical for 1 ns
# (eval_pi74/eval_s5000.json); the product definition needs Pi separated as well.
# pi13 variant (13 Oct 2026): release depth raised from 10 to 13 A. This is the ONLY change from src/env_protein_mgcv3.py
# (see ENV_DIFF.txt). Reason: pi_depth_check_20261013_01 -- Pi held at 10 A returned to ~7 A after bias removal,
# Pi moved to 13-15 A stayed out (resting near 11.5 A) with the first shell canonical in every frame.
START_CV1_A, TARGET_CV1_A, TARGET_CV1_RADIUS_A = 3.32, 13.50, 0.50
TARGET_CV2 = 0.0                # CN_alpha + (CN_beta-1)^2 = 0: one beta donor, no alpha donor
CV2_TOL = 0.3
START_CV3_A, TARGET_CV3_A = 2.00, 4.50
GATE_CV3_A = 3.5                # Thr35 OG1 clearly outside the 2.6 A first shell
TARGET_WATER_CN, START_WATER_CN = 3.5, 2.0

# ---- switching functions ----
SHELL_R0_A, SHELL_N = 2.6, 12   # GDP donors (same as the pilot's calibrated cutoff/switch)
CN_R0_A, CN_N = 2.6, 16         # waters (same as the 2-CV env)

MAX_ACTIONS_PER_EPISODE = int(os.environ.get("MGCV3_MAX_ACTIONS", "80"))   # 60 -> 80 for the 10 A release depth

STATE_DIM = 11
ACTION_DIM = 9
#                       amp1 sig1 off1  amp2 sig2 off2  amp3 sig3 off3
ACTION_LOW = np.array([1.0, 0.3, -1.5, 1.0, 0.10, -1.0, 1.0, 0.3, -1.5], dtype=np.float32)
ACTION_HIGH = np.array([8.0, 1.0, 1.5, 12.0, 0.50, 1.0, 6.0, 1.0, 1.0], dtype=np.float32)
# amp in kcal/mol; sig/off in A for CV1/CV3 and in coordination units for CV2. CV3 amp is capped at 6 kcal/mol:
# Edina's caution that a hard Mg-Thr35 hill can drag switch I or pull Mg out of place.

_SPAN1 = TARGET_CV1_A - START_CV1_A
_SPAN3 = TARGET_CV3_A - START_CV3_A


def _water_oxygen_indices(psf):
    out = []
    for i, a in enumerate(psf.atom_list):
        rn = getattr(a.residue, "resname", "")
        if rn in ("HOH", "TIP3", "WAT") and a.name in ("O", "OH2"):
            out.append(i)
    return out


def _clipped_gain(before, after, target):
    return min(after, target) - min(before, target)


def _switch(d, r0, n):
    return 1.0 / (1.0 + (np.asarray(d, float) / r0) ** n)


class ProteinMgCV3Env(_BaseEnv):
    """Three additive hill families: CV1 Mg-P, CV2 GDP alpha/beta coordination, CV3 Mg-Thr35."""

    N_BIAS_SLOTS = MAX_ACTIONS_PER_EPISODE

    def __init__(self, rng=None, verbose=True, propagation_steps=PROPAGATION_STEPS, dcdfreq=DCDFREQ):
        self.propagation_steps = int(propagation_steps)
        self.dcdfreq = int(dcdfreq)
        super().__init__(rng=rng, verbose=verbose)
        self._wat_idx = np.asarray(_water_oxygen_indices(self.psf), dtype=int)
        if self._wat_idx.size == 0:
            raise RuntimeError("no water oxygens found -- CN would be meaningless")
        self._check_atoms()
        self.reset()

    def _check_atoms(self):
        names = {i: (self.psf.atom_list[i].residue.resname, self.psf.atom_list[i].name)
                 for i in (THR35_OG1,) + GDP_ALPHA_O + GDP_BETA_O}
        expect = {THR35_OG1: ('THR', 'OG1'), 7833: ('GDP', 'O1A'), 7834: ('GDP', 'O2A'),
                  7837: ('GDP', 'O1B'), 7838: ('GDP', 'O2B'), 7839: ('GDP', 'O3B')}
        if names != expect:
            raise RuntimeError(f"CV atom mismatch: {names}")

    # ---- 6.1 hook: CV2 (CustomCVForce) and CV3 (slot bond force) hill families ----
    def _protein_o_candidates(self):
        """Protein O atoms within 9 A of Mg in the starting structure, except Ser17 OG (wanted ligand) and Thr35 OG1 (CV3)."""
        pos = np.asarray(self._init_positions.value_in_unit(unit.nanometer)) * 10.0
        skip_res = {"GDP", "HOH", "TIP3", "WAT", "H2PO4", "MG", "POT", "CLA", "SOD"}
        out = [i for i, a in enumerate(self.psf.atom_list)
               if a.name.startswith("O") and a.residue.resname not in skip_res and i not in (241, THR35_OG1)
               and np.linalg.norm(pos[i] - pos[MG_INDEX]) <= 9.0]
        return np.asarray(out, dtype=int)

    def _install_bias_forces(self, base_system):
        super()._install_bias_forces(base_system)                     # CV1 hills on (Mg, P)
        n = self.N_BIAS_SLOTS
        self._prot_o = self._protein_o_candidates()
        expr = "+".join(f"A{k}*exp(-(x-m{k})^2/(2*s{k}^2))" for k in range(n)) + "; x=ca+(cb-1)^2+cp"
        f2 = openmm.CustomCVForce(expr)
        for name, atoms in (("ca", GDP_ALPHA_O), ("cb", GDP_BETA_O), ("cp", tuple(int(i) for i in self._prot_o))):
            cv = openmm.CustomBondForce(f"1/(1+(r/{SHELL_R0_A / 10.0})^{SHELL_N})")
            cv.setUsesPeriodicBoundaryConditions(True)
            for o in atoms:
                cv.addBond(MG_INDEX, o, [])
            f2.addCollectiveVariable(name, cv)
        for k in range(n):
            f2.addGlobalParameter(f"A{k}", 0.0)
            f2.addGlobalParameter(f"m{k}", 0.0)
            f2.addGlobalParameter(f"s{k}", 0.2)
        base_system.addForce(f2)
        self._bias_force2 = f2
        self._bias_force3 = self._make_slot_force(MG_INDEX, THR35_OG1, n)
        base_system.addForce(self._bias_force3)
        self._bias_forces.append((self._bias_force3, MG_INDEX, THR35_OG1))

    def _reset_bias_slots(self):
        super()._reset_bias_slots()                                    # CV1 and CV3 slot forces
        ctx = self.sim.context
        for k in range(self.N_BIAS_SLOTS):
            ctx.setParameter(f"A{k}", 0.0)

    def _set_cv2_slot(self, k, amp_kcal, center, sigma):
        ctx = self.sim.context
        ctx.setParameter(f"A{k}", amp_kcal * 4.184)
        ctx.setParameter(f"m{k}", float(center))
        ctx.setParameter(f"s{k}", max(1e-3, float(sigma)))

    # ---- readouts ----
    def _positions_A(self):
        return np.asarray(self.current_positions.value_in_unit(unit.nanometer)) * 10.0

    def _shell(self, pos_A):
        mg = pos_A[MG_INDEX]
        ca = float(np.sum(_switch(np.linalg.norm(pos_A[list(GDP_ALPHA_O)] - mg, axis=1), SHELL_R0_A, SHELL_N)))
        cb = float(np.sum(_switch(np.linalg.norm(pos_A[list(GDP_BETA_O)] - mg, axis=1), SHELL_R0_A, SHELL_N)))
        cp = float(np.sum(_switch(np.linalg.norm(pos_A[self._prot_o] - mg, axis=1), SHELL_R0_A, SHELL_N)))
        cv3 = float(np.linalg.norm(pos_A[THR35_OG1] - mg))
        dw = np.linalg.norm(pos_A[self._wat_idx] - mg, axis=1)
        wcn = float(np.sum(_switch(dw, CN_R0_A, CN_N)))
        return ca, cb, cp, cv3, wcn, int(np.sum(dw <= 2.6))

    def _refresh(self):
        pos_A = self._positions_A()
        self.cn_alpha, self.cn_beta, self.cn_prot, self.current_cv3, self.current_cn, self.n_water = self._shell(pos_A)
        self.current_cv2 = self.cn_alpha + (self.cn_beta - 1.0) ** 2 + self.cn_prot

    def reset(self):
        self.current_cv2, self.current_cv3, self.current_cn = TARGET_CV2, START_CV3_A, START_WATER_CN
        self.cn_alpha, self.cn_beta, self.cn_prot, self.n_water = 0.0, 1.0, 0.0, 2
        self.biases2, self.biases3 = [], []
        super().reset()
        self._refresh()
        self.biases2, self.biases3 = [], []
        self.last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
        return self.observe()

    def observe(self):
        la = np.asarray(getattr(self, "last_action_norm", []), dtype=np.float32)
        amp = [float(la[i]) if la.size > i else 0.0 for i in (0, 3, 6)]
        cv2 = float(getattr(self, "current_cv2", TARGET_CV2))
        cv3 = float(getattr(self, "current_cv3", START_CV3_A))
        cn = float(getattr(self, "current_cn", START_WATER_CN))
        return np.array([
            (self.current_cv1 - START_CV1_A) / _SPAN1,
            (TARGET_CV1_A - self.current_cv1) / _SPAN1,
            cv2 / 2.0,
            (TARGET_CV2 - cv2) / 2.0,
            (cv3 - START_CV3_A) / _SPAN3,
            (TARGET_CV3_A - cv3) / _SPAN3,
            amp[0], amp[1], amp[2],
            cn / 6.0,
            self.action_count / MAX_ACTIONS_PER_EPISODE,
        ], dtype=np.float32)

    def distance_to_target(self):
        return (abs(TARGET_CV1_A - self.current_cv1) + abs(TARGET_CV2 - self.current_cv2)
                + max(0.0, TARGET_CV3_A - self.current_cv3) + max(0.0, 4.0 - self.current_cn))

    def gates(self):
        g1 = self.current_cv1 >= TARGET_CV1_A - TARGET_CV1_RADIUS_A
        g2 = self.cn_alpha < 0.5 and 0.5 <= self.cn_beta < 1.5 and self.cn_prot < 0.5
        g3 = self.current_cv3 >= GATE_CV3_A
        gw = self.current_cn >= TARGET_WATER_CN
        return bool(g1), bool(g2), bool(g3), bool(gw)

    def _action_to_biases(self, a_norm):
        a = np.clip(np.asarray(a_norm, float), -1.0, 1.0)
        v = ACTION_LOW + 0.5 * (a + 1.0) * (ACTION_HIGH - ACTION_LOW)
        amp1, sig1, off1, amp2, sig2, off2, amp3, sig3, off3 = (float(x) for x in v)
        return ((amp1, sig1, self.current_cv1 + off1),
                (amp2, sig2, self.current_cv2 + off2),
                (amp3, sig3, self.current_cv3 + off3))

    def step(self, action_norm):
        a = np.clip(np.asarray(action_norm, float), -1.0, 1.0).astype(np.float32)
        b1, b2, b3 = self._action_to_biases(a)
        self.biases.append(b1); self.biases2.append(b2); self.biases3.append(b3)
        cv1_b, cv2_b, cv3_b, cn_b = self.current_cv1, self.current_cv2, self.current_cv3, self.current_cn

        slot = min(self.action_count, self.N_BIAS_SLOTS - 1)
        self._set_slot(self._bias_force, ATOM1_INDEX, ATOM2_INDEX, slot, amp_kcal=b1[0], center_A=b1[2], sigma_A=b1[1])
        self._bias_force.updateParametersInContext(self.sim.context)
        self._set_cv2_slot(slot, amp_kcal=b2[0], center=b2[2], sigma=b2[1])
        self._set_slot(self._bias_force3, MG_INDEX, THR35_OG1, slot, amp_kcal=b3[0], center_A=b3[2], sigma_A=b3[1])
        self._bias_force3.updateParametersInContext(self.sim.context)

        cv1_traj, final_pos, final_vel = _propagate(self.sim, self.propagation_steps, self.dcdfreq,
                                                    ATOM1_INDEX, ATOM2_INDEX)
        self.current_positions, self.current_velocities = final_pos, final_vel
        self.current_cv1 = float(cv1_traj[-1]) if len(cv1_traj) else cv1_b
        self._refresh()

        g1 = _clipped_gain(cv1_b, self.current_cv1, TARGET_CV1_A) / _SPAN1
        g3 = _clipped_gain(cv3_b, self.current_cv3, TARGET_CV3_A) / _SPAN3
        gw = _clipped_gain(cn_b, self.current_cn, 4.0) / 2.0
        dev2 = abs(self.current_cv2 - TARGET_CV2)
        r1, r2, r3, rw = self.gates()
        reached = bool(r1 and r2 and r3 and rw)
        reward = float(20.0 * g1 + 10.0 * g3 + 20.0 * gw - 5.0 * dev2
                       - 0.03 * (b1[0] + b2[0] + b3[0]) - 0.2
                       + (10.0 if r1 else 0.0) + (10.0 if r3 else 0.0) + (10.0 if rw else 0.0)
                       + (100.0 if reached else 0.0))

        self.action_count += 1
        self.last_action_norm = a
        self.done = reached or self.action_count >= MAX_ACTIONS_PER_EPISODE
        info = {"cv1": self.current_cv1, "cv2": self.current_cv2, "cv3": self.current_cv3, "cn": self.current_cn,
                "cn_alpha": self.cn_alpha, "cn_beta": self.cn_beta, "cn_prot": self.cn_prot, "n_water": self.n_water,
                "reached": reached, "reached1": r1, "reached2": r2, "reached3": r3, "reached_w": rw,
                "amp1": b1[0], "amp2": b2[0], "amp3": b3[0], "n_biases": len(self.biases)}
        return self.observe(), reward, self.done, info


def hand_action_norm(env, hold_cv1_at=None):
    """3-CV expert (the PG recipe of the shell-repair pilot, expressed as hills).

    CV1: push Pi out behind it; stop pushing once Pi is out (the 2-CV overshoot fix).
    CV2 (>= 0, target 0): a hill just above the current value pushes CV2 down, i.e. expels an alpha donor or a
         second beta donor; in tolerance, a preventive hill above builds a wall against GDP entering vacated sites.
    CV3: push Thr35 out gently (4 kcal/mol, 0.6 A behind) until 4.5 A; then a weak hill 1 A AHEAD stops further
         drift (v1 kept pushing outward and Thr35 overshot to 10 A)."""
    cap = TARGET_CV1_A if hold_cv1_at is None else float(hold_cv1_at)
    a1, s1, o1 = (float(ACTION_LOW[0]), 0.6, 0.0) if env.current_cv1 >= cap else (5.0, 0.6, -0.6)
    if env.current_cv2 > CV2_TOL:
        a2, s2, o2 = 12.0, 0.30, 0.30
    else:
        a2, s2, o2 = 6.0, 0.25, 0.40
    a3, s3, o3 = (4.0, 0.6, -0.6) if env.current_cv3 < TARGET_CV3_A else (1.0, 0.5, 1.0)
    real = np.array([a1, s1, o1, a2, s2, o2, a3, s3, o3], dtype=np.float32)
    u = (real - ACTION_LOW) / (ACTION_HIGH - ACTION_LOW)
    return np.clip(2.0 * u - 1.0, -1.0, 1.0).astype(np.float32)
