"""Freeze gate_v1.json from bias-free canonical reference runs (100-1000 ps, 6 replicas).

Rule (fixed before computing): upper bound = 99.9th percentile over composition-matching
reference frames + margin (0.10 A for distances/RMSD, 2 deg for angle RMS).
Persistence rule: gate pass fraction over a bias-off window >= 0.80; calibrated so every
reference replica passes. Then score historical endpoint controls as a diagnostic only.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / 'src')]
from mg_coordination import registry_from_psf, measure_frame
from shell_gate import PoseReference, frame_metrics, evaluate

STRIDE = 2
REF = ROOT / 'reproducibility/runs/reference_long_20261003_01/controls'
END = ROOT / 'reproducibility/runs/endpoint_comparison_20261004_01/endpoint_continuations'
FIELDS = {'beta_max_A': .10, 'ser17_A': .10, 'water_max_A': .10, 'angle_rms_deg': 2.,
          'Mg_displacement_A': .10, 'GDP_RMSD_A': .10}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def scan(folder, registry, config, pose, stride):
    rows = []
    for frame in sorted((folder / 'frames').glob('*.npz'))[::stride]:
        with np.load(frame) as z:
            pos, box, t = z['positions_A'], z['box_A'], float(z['time_ps'])
        obs = measure_frame(pos, box, registry, config, registry.keys)
        m = frame_metrics(obs, pose.measure(pos))
        m.update(time_ps=t, frame=frame.name)
        rows.append(m)
    return rows


def main():
    config = json.loads((ROOT / 'reproducibility/coordination_v1.json').read_text())
    registry = registry_from_psf(ROOT / 'src/step3_input.psf', config['selection'])
    pose = PoseReference(registry)
    ref = {}
    for folder in sorted(REF.iterdir()):
        ref[folder.name] = scan(folder, registry, config, pose, STRIDE)
        print(folder.name, len(ref[folder.name]), flush=True)
    good = [r for rows in ref.values() for r in rows if r['composition']]
    bounds, stats = {}, {}
    for f, margin in FIELDS.items():
        v = np.array([r[f] for r in good if r[f] is not None])
        bounds[f] = float(np.percentile(v, 99.9) + margin)
        stats[f] = {'n': int(v.size), 'min': float(v.min()), 'median': float(np.median(v)),
                    'q99_9': float(np.percentile(v, 99.9)), 'max': float(v.max())}
    gate = {'schema': 'canonical_mg_gdp_gate_v1', 'composition_cutoff_A': 2.6, 'Pi_separation_A': 7.4,
            'upper_bounds': bounds, 'persistence_min_fraction': 0.80,
            'calibration': {'source': 'reference_long_20261003_01 (4OBE x3, 6MBT x3, 100-1000 ps, every %d ps)' % (2 * STRIDE),
                            'rule': '99.9th percentile of composition-matching frames + margin', 'margins': FIELDS,
                            'stats': stats, 'composition_matching_frames': len(good),
                            'frames_scanned': sum(len(v) for v in ref.values()),
                            'shell_gate_sha256': sha(HERE / 'shell_gate.py'), 'calibrate_sha256': sha(Path(__file__))},
            'limitations': ['Calibrated on one prepared model with background backbone restraints',
                            'Two template-guided preparations, three velocity seeds each; frames are correlated',
                            'Defines the canonical state in THIS Hamiltonian, not experimental truth']}
    (HERE / 'gate_v1.json').write_text(json.dumps(gate, indent=2))
    summary = {'reference': {}, 'historical_endpoints_diagnostic': {}}
    for name, rows in ref.items():
        passes = [evaluate(r, gate)[0] for r in rows]
        summary['reference'][name] = {'frames': len(rows), 'gate_pass_fraction': float(np.mean(passes)),
                                      'persistence_pass': bool(np.mean(passes) >= gate['persistence_min_fraction'])}
    for folder in sorted(END.iterdir()):
        if not folder.is_dir():
            continue
        rows = scan(folder, registry, config, pose, 5)
        res = [evaluate(r, gate) for r in rows]
        fails = {}
        for ok, why in res:
            for w in why:
                fails[w] = fails.get(w, 0) + 1
        summary['historical_endpoints_diagnostic'][folder.name] = {
            'frames': len(rows), 'gate_pass_fraction': float(np.mean([ok for ok, _ in res])), 'failure_reasons': fails,
            'mean_Mg_displacement_A': float(np.mean([r['Mg_displacement_A'] for r in rows])),
            'mean_GDP_RMSD_A': float(np.mean([r['GDP_RMSD_A'] for r in rows]))}
        print(folder.name, summary['historical_endpoints_diagnostic'][folder.name], flush=True)
    (HERE / 'calibration_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(gate['upper_bounds'], indent=1))
    print(json.dumps(summary['reference'], indent=1))


if __name__ == '__main__':
    main()
