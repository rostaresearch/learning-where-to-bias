"""Recompute the numbers the manuscript reports for the final three-CV policy (13-A Pi release) from the stored records.

  python reproducibility/jcim_package_20261210/verify_manuscript_numbers.py                (about 1 min)
  python reproducibility/jcim_package_20261210/verify_manuscript_numbers.py --skip-coords  (without openmm)

Part A runs the checks of the run's own verify_results.py (environment hash, 12/12 demonstrations, network load,
per-episode table, event times, end structures re-measured with the gate code). Its check 6 compares with the earlier
10-A run, which the manuscript does not report and this package does not contain, so it is not run here.
Part B checks the values printed in the manuscript (Table 2, Section 3.5) and the SI (Section S5.2).
Exit code 0 only if every check passes.
"""
import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / 'reproducibility/runs/mgcv3_pi13_20261013_01'

# Table 2 of the manuscript: episode -> (actions, shell, product, Pi distance median, GDP RMSD median)
TABLE2 = {1: (37, '1.00', '0.998', '12.0', '0.99'), 2: (40, '1.00', '1.000', '12.9', '0.50'),
          3: (49, '1.00', '1.000', '11.9', '0.49'), 4: (46, '1.00', '1.000', '10.4', '0.98'),
          5: (52, '1.00', '1.000', '10.3', '0.98'), 6: (44, '1.00', '0.998', '9.2', '0.49'),
          7: (50, '1.00', '1.000', '12.4', '1.00'), 8: (43, '1.00', '0.998', '11.3', '0.54')}


def load_verify():
    spec = importlib.util.spec_from_file_location('verify_results', RUN / 'verify_results.py')
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    return v


def table_s2(v):
    """SI Table S2: gate bounds and their ranges over the eight driven endpoints (before hill removal), measured on the
    saved end-of-episode coordinates with the gate code (needs openmm)."""
    print('B3. SI Table S2: calibrated bounds and the eight driven endpoints')
    pilot = ROOT / 'reproducibility/runs/shell_repair_pilot_20261005_01'
    sys.path[:0] = [str(pilot), str(ROOT / 'src'), str(ROOT / 'reproducibility/runs/canonical_gate_20261005_01')]
    from setup_common import load_basics, measure_frame, BOX_A
    from shell_gate import PoseReference, frame_metrics, load_gate
    config, registry = load_basics(); pose = PoseReference(registry); gate = load_gate()
    ub = gate["upper_bounds"]; check = v.check
    stated = {'beta_max_A': ('2.004', '1.741', '1.868'), 'ser17_A': ('2.412', '1.931', '2.124'),
              'water_max_A': ('2.504', '2.052', '2.322'), 'angle_rms_deg': ('12.593', '4.864', '9.784')}
    ms = []
    for seed in v.SEEDS:
        pos = np.load(RUN / 'eval' / f'eval_s{seed}_end_episode_pos_A.npy').astype(float)
        ms.append(frame_metrics(measure_frame(pos, np.eye(3) * BOX_A, registry, config, registry.keys), pose.measure(pos)))
    for k, (bound, lo, hi) in stated.items():
        vals = [m[k] for m in ms]
        got = (f'{ub[k]:.3f}', f'{min(vals):.3f}', f'{max(vals):.3f}')
        check(got == (bound, lo, hi), f'{k}: bound {got[0]}, endpoints {got[1]}-{got[2]} (stated {bound}, {lo}-{hi})')
    mgp = [m['MgP_A'] for m in ms]
    check((f'{min(mgp):.3f}', f'{max(mgp):.3f}') == ('13.075', '13.705'), f'Mg-P at the endpoints {min(mgp):.3f}-{max(mgp):.3f} A')
    comp = sum(m['counts']['water'] == 4 and m['counts']['thr35'] == 0 for m in ms)
    check(comp == 8, f'four waters and no Thr35 in {comp}/8 endpoints')


def main(skip_coords):
    v = load_verify()
    check = v.check
    print('A. Checks of verify_results.py (13-A run)')
    for step in (v.env_check, v.demo_check, v.net_check, v.table_check, v.event_check):
        step()
    if not skip_coords:
        v.coord_check()

    print('B1. Table 2: test episodes of the final learned policy')
    eps = {s - 4999: v.load_eval(RUN / 'eval', s) for s in v.SEEDS}
    for n, (T, shell, prod, pi, gdp) in TABLE2.items():
        e = eps[n]; b = e['bias_off']
        got = (len(e['steps']), f"{np.mean([f['first_shell_canonical'] for f in b]):.2f}",
               f"{np.mean([f['local'] for f in b]):.3f}", f"{np.median([f['MgP_A'] for f in b]):.1f}",
               f"{np.median([f['GDP_RMSD_A'] for f in b]):.2f}")
        check(got == (T, shell, prod, pi, gdp) and len(b) == 500, f'episode {n} (seed {4999 + n}): {got}')

    print('B2. Section 3.5 and SI S5.2')
    d, reached = pickle.load(open(RUN / 'checkpoints/demos.pkl', 'rb'))
    ex = [len(x['states']) for x in d]
    check(len(d) == 12 and all(reached), f'expert met the stopping criteria in {sum(map(bool, reached))}/{len(d)} demonstrations')
    check(all(e['reached'] for e in eps.values()), f'learned policy met them in {sum(e["reached"] for e in eps.values())}/8 test episodes')
    T = [len(e['steps']) for e in eps.values()]
    check((min(T), max(T)) == (37, 52), f'learned policy used {min(T)}-{max(T)} actions (stated 37-52)')
    check((min(ex), max(ex)) == (38, 51), f'expert used {min(ex)}-{max(ex)} actions (stated 38-51)')
    check(all(e['final']['cv1'] >= 13 for e in eps.values()), 'Mg-P >= 13 A at the end of every episode')
    frames = [f for e in eps.values() for f in e['bias_off']]
    check(all(f['first_shell_canonical'] for f in frames), f'reference shell in all {len(frames)} bias-off frames')
    check({f['waters'] for f in frames} == {4}, 'four first-shell waters in every bias-off frame')
    mn = min(f['MgP_A'] for f in frames)
    meds = [np.median([f['MgP_A'] for f in e['bias_off']]) for e in eps.values()]
    check(f'{mn:.1f}' == '7.7', f'minimum Mg-P after hill removal {mn:.2f} A (stated 7.7)')
    check((f'{min(meds):.1f}', f'{max(meds):.1f}') == ('9.2', '12.9'), f'per-episode Mg-P medians {min(meds):.1f}-{max(meds):.1f} A')
    prod = [np.mean([f['local'] for f in e['bias_off']]) for e in eps.values()]
    check(min(prod) >= 0.998, f'product criterion met in at least {100 * min(prod):.1f}% of frames in every episode (stated 99.8%)')
    fails = sum(not f['local'] for f in frames)
    check(fails == 3, f'{fails} of {len(frames)} frames outside the geometric bounds (SI S5.2: three)')
    gdp = sorted(np.median([f['GDP_RMSD_A'] for f in e['bias_off']]) for e in eps.values())
    check([f'{x:.2f}' for x in (gdp[0], gdp[3], gdp[4], gdp[7])] == ['0.49', '0.54', '0.98', '1.00'],
          f'GDP RMSD medians in two groups: {gdp[0]:.2f}-{gdp[3]:.2f} and {gdp[4]:.2f}-{gdp[7]:.2f} A')

    if not skip_coords:
        table_s2(v)
    print(f'\n{"ALL CHECKS PASSED" if not v.FAILS else f"{len(v.FAILS)} CHECK(S) FAILED"}')
    return 1 if v.FAILS else 0


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main('--skip-coords' in sys.argv[1:]))
