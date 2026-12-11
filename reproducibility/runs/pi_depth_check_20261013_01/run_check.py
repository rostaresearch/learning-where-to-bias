"""Pi release-depth check (13 Oct 2026). Stand-alone: nothing outside this folder is written or modified.

Question: two successful learned-policy episodes lost the product because Pi returned from ~10 Å to 5–6 Å within
~35–100 ps of bias removal, while the first shell stayed canonical. Does Pi stay out if it is first moved to 13 or 15 Å?

Protocol, per (episode, target):
  1. Build the unchanged 3-CV environment (imported read-only), zero every hill, and load the saved end-of-episode
     coordinates of the episode (shell formed, Pi at ~10.4 Å); new velocities at 300 K.
  2. Push: one half-harmonic lower wall on the Mg–P distance, 0.5*k*(r0-r)^2 for r < r0, k = 20 kcal/mol/Å².
     r0 is ramped linearly from the starting distance to the target in 60 ps and held for 40 ps. No other bias.
  3. Release: k = 0 (and every hill still zero); 500 ps. A frame every 2 ps is scored with the calibrated gate,
     exactly as in src/eval_mgcv3.py.
Control: target "hold" keeps r0 at the starting distance for the same 100 ps, then releases. It separates the effect
of the extra 100 ps of settling from the effect of the larger distance.

  PYTHONPATH=src python reproducibility/runs/pi_depth_check_20261013_01/run_check.py      (resumable: one JSON per run)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import openmm
from openmm import unit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'src'))
PILOT = ROOT / 'reproducibility/runs/shell_repair_pilot_20261005_01'
sys.path.insert(0, str(PILOT))
from env_protein_mgcv3 import ProteinMgCV3Env                      # noqa: E402  (read-only use)
from env_protein import ATOM1_INDEX as MG, ATOM2_INDEX as P_ATOM, T_KELVIN   # noqa: E402
from setup_common import load_basics, measure_frame, BOX_A         # noqa: E402
from shell_gate import PoseReference, frame_metrics, load_gate, evaluate    # noqa: E402
from analyze_pilot import local_gate                                # noqa: E402

MGCV3 = ROOT / 'reproducibility/runs/mgcv3_20261006_01'
OUT = HERE / 'runs'
SOURCES = {   # the two fall-back episodes with saved end-of-episode coordinates (BC s5003 was run before saving existed)
    'BC_s5005': MGCV3 / 'eval/eval_s5005_end_episode_pos_A.npy',
    'DAgger_s5000': MGCV3 / 'eval_dagger/eval_s5000_end_episode_pos_A.npy',
}
ORDER = [('BC_s5005', 13.0), ('DAgger_s5000', 13.0), ('BC_s5005', 15.0), ('DAgger_s5000', 15.0),
         ('BC_s5005', 'hold'), ('DAgger_s5000', 'hold')]
K_WALL = 20.0 * 4.184 * 100.0          # 20 kcal/mol/Å² in kJ/mol/nm²
RAMP_PS, HOLD_PS, RELEASE_PS, FRAME_PS = 60.0, 40.0, 500.0, 2.0
STEPS_PER_FRAME = 1000                 # 2 fs time step
if __import__('os').environ.get('PIDEPTH_SMOKE'):      # 10-ps functional test, written to runs_smoke/
    RAMP_PS, HOLD_PS, RELEASE_PS = 4.0, 2.0, 4.0
    OUT = HERE / 'runs_smoke'; ORDER = ORDER[:1]


def positions_A(ctx):
    return np.asarray(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)) * 10.0


def mg_p(pos):
    d = pos[P_ATOM] - pos[MG]
    d -= BOX_A * np.round(d / BOX_A)
    return float(np.linalg.norm(d))


class Scorer:
    def __init__(self):
        self.config, self.registry = load_basics()
        self.pose = PoseReference(self.registry)
        self.gate = load_gate()
        self.box = np.eye(3) * BOX_A

    def __call__(self, pos, time_ps, phase, r0=None):
        m = frame_metrics(measure_frame(pos, self.box, self.registry, self.config, self.registry.keys), self.pose.measure(pos))
        c = m['counts']
        return {'time_ps': time_ps, 'phase': phase, 'wall_r0_A': r0, 'MgP_A': m['MgP_A'],
                'waters': int(c['water']), 'thr35': int(c['thr35']), 'alpha': int(c['gdp_alpha_terminal']),
                'beta': int(c['gdp_beta_terminal']), 'ser17': int(c['ser17']), 'pi': int(c['pi']),
                'unexpected': int(c['unexpected']),
                'first_shell_canonical': bool(c['water'] == 4 and c['ser17'] == 1 and c['gdp_beta_terminal'] == 1
                                              and sum(v for k, v in c.items() if k not in ('water', 'ser17', 'gdp_beta_terminal')) == 0),
                'local': bool(local_gate(m, self.gate)), 'full': bool(evaluate(m, self.gate)[0]),
                'Mg_displacement_A': m['Mg_displacement_A'], 'GDP_RMSD_A': m['GDP_RMSD_A']}


def main():
    OUT.mkdir(exist_ok=True)
    todo = [(s, t) for s, t in ORDER if not (OUT / f'{s}_to_{t}.json').exists()]
    if not todo:
        print('ALL DONE', flush=True); return
    env = ProteinMgCV3Env(verbose=False)
    wall = openmm.CustomBondForce('0.5*kwall*step(r0wall-r)*(r0wall-r)^2')
    wall.addGlobalParameter('kwall', 0.0); wall.addGlobalParameter('r0wall', 1.0)
    wall.setUsesPeriodicBoundaryConditions(True)
    wall.addBond(int(MG), int(P_ATOM), [])
    env.sim.system.addForce(wall)
    env.sim.context.reinitialize(preserveState=True)
    ctx = env.sim.context
    score = Scorer()
    for k, (src, target) in enumerate(todo):
        t0 = time.time()
        env._reset_bias_slots()                                      # every CV1/CV2/CV3 hill off
        ctx.setParameter('kwall', 0.0)
        ctx.setPositions(np.load(SOURCES[src]).astype(float) / 10.0 * unit.nanometer)
        ctx.setVelocitiesToTemperature(T_KELVIN * unit.kelvin, 20261013 + ORDER.index((src, target)))
        pos = positions_A(ctx)
        start = mg_p(pos)
        goal = start if target == 'hold' else float(target)
        rec = [score(pos, 0.0, 'start')]
        print(f'[{src} -> {target}] start Mg-P {start:.2f} A, waters {rec[0]["waters"]}, canonical {rec[0]["first_shell_canonical"]}', flush=True)
        ctx.setParameter('kwall', K_WALL)
        n_ramp, n_hold, n_rel = (int(round(x / FRAME_PS)) for x in (RAMP_PS, HOLD_PS, RELEASE_PS))
        for i in range(n_ramp + n_hold):
            r0 = start + (goal - start) * min(1.0, (i + 1) / n_ramp)
            ctx.setParameter('r0wall', r0 / 10.0)
            env.sim.step(STEPS_PER_FRAME)
            rec.append(score(positions_A(ctx), FRAME_PS * (i + 1), 'push', r0))
        np.save(OUT / f'{src}_to_{target}_end_push_pos_A.npy', positions_A(ctx).astype(np.float32))
        print(f'   end of push: Mg-P {rec[-1]["MgP_A"]:.2f} A, waters {rec[-1]["waters"]}, canonical {rec[-1]["first_shell_canonical"]}', flush=True)
        ctx.setParameter('kwall', 0.0)
        t_push = FRAME_PS * (n_ramp + n_hold)
        for i in range(n_rel):
            env.sim.step(STEPS_PER_FRAME)
            rec.append(score(positions_A(ctx), t_push + FRAME_PS * (i + 1), 'release'))
        np.save(OUT / f'{src}_to_{target}_end_release_pos_A.npy', positions_A(ctx).astype(np.float32))
        rel = [r for r in rec if r['phase'] == 'release']
        d = np.array([r['MgP_A'] for r in rel])
        out = {'source': src, 'source_file': str(SOURCES[src].relative_to(ROOT)), 'target': target, 'start_MgP_A': start,
               'wall_k_kcal_mol_A2': 20.0, 'ramp_ps': RAMP_PS, 'hold_ps': HOLD_PS, 'release_ps': RELEASE_PS,
               'end_push_MgP_A': [r for r in rec if r['phase'] == 'push'][-1]['MgP_A'],
               'release_MgP_median_A': float(np.median(d)), 'release_MgP_last100ps_median_A': float(np.median(d[-50:])),
               'release_MgP_min_A': float(d.min()),
               'release_first_below_7p4_ps': next((r['time_ps'] - t_push for r in rel if r['MgP_A'] < 7.4), None),
               'release_first_shell_fraction': float(np.mean([r['first_shell_canonical'] for r in rel])),
               'release_local_fraction': float(np.mean([r['local'] for r in rel])),
               'release_full_fraction': float(np.mean([r['full'] for r in rel])),
               'push_first_shell_fraction': float(np.mean([r['first_shell_canonical'] for r in rec if r['phase'] == 'push'])),
               'minutes': (time.time() - t0) / 60, 'records': rec}
        (OUT / f'{src}_to_{target}.json').write_text(json.dumps(out, indent=1))
        print(f'   release {RELEASE_PS:.0f} ps: Mg-P median {out["release_MgP_median_A"]:.1f} A (last 100 ps {out["release_MgP_last100ps_median_A"]:.1f}), '
              f'first shell {out["release_first_shell_fraction"]:.2f}, local gate {out["release_local_fraction"]:.2f}, '
              f'{out["minutes"]:.0f} min', flush=True)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
