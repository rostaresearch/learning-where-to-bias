"""Score every pilot attempt with the frozen gate_v1 (primary) and local shell gate (secondary)."""
import collections
import csv
import json
import numpy as np
from setup_common import *  # noqa
from shell_gate import evaluate, load_gate

LOCAL_FIELDS = ('beta_max_A', 'ser17_A', 'water_max_A', 'angle_rms_deg')


def local_gate(metrics, gate):
    g = {'upper_bounds': {k: v for k, v in gate['upper_bounds'].items() if k in LOCAL_FIELDS}}
    return evaluate(metrics, g)[0]


def signature(rec):
    return ','.join(sorted(d[1] if d[0] not in ('water',) else 'W' for d in rec['donors']))


def summarize(folder, gate):
    out = json.loads((folder / 'outcome.json').read_text())
    row = {'run': folder.name, 'arm': out['arm'], 'start': out['start'], 'seed': out['seed'], 'status': out['status']}
    if out['status'] != 'completed':
        row['error'] = out.get('error', '')[:200]
        return row, []
    recs = json.loads((folder / 'records.json').read_text())
    for r in recs:
        r['full'] = evaluate(r['metrics'], gate)[0]
        r['local'] = local_gate(r['metrics'], gate)
    drv = [r for r in recs if r['phase'] == 'driven' and r['time_ps'] >= 100 - 1e-6]
    off = [r for r in recs if r['phase'] == 'off']
    late = [r for r in off if r['time_ps'] >= off[-1]['time_ps'] - 200]
    sig = collections.Counter(signature(r) for r in late).most_common(2)
    row.update(
        formation_full=any(r['full'] for r in drv), formation_local=any(r['local'] for r in drv),
        off_full_fraction=round(np.mean([r['full'] for r in off]), 3),
        off_local_fraction=round(np.mean([r['local'] for r in off]), 3),
        off_composition_fraction=round(np.mean([r['metrics']['composition'] for r in off]), 3),
        persistence_full=bool(np.mean([r['full'] for r in off]) >= gate['persistence_min_fraction']),
        persistence_local=bool(np.mean([r['local'] for r in off]) >= gate['persistence_min_fraction']),
        final_full=off[-1]['full'], final_waters=off[-1]['metrics']['counts']['water'],
        final_MgP_A=round(off[-1]['metrics']['MgP_A'], 2),
        final_Mg_disp_A=round(off[-1]['metrics']['Mg_displacement_A'], 2), final_GDP_RMSD_A=round(off[-1]['metrics']['GDP_RMSD_A'], 2),
        late_signature=sig[0][0] if sig else '', late_signature_share=round(sig[0][1] / len(late), 2) if sig else 0,
        max_bias_force=round(max(r.get('bias_max_force', 0) for r in recs), 1),
        max_total_force=round(max(r['max_force'] or 0 for r in recs), 1),
        water_list_violation=(len(out['water_list_violation']) if isinstance(out.get('water_list_violation', []), list) else 'n/a'),
        resumed=bool(out.get('resumed')),
        force_check_rel=out['force_check']['relative'] if isinstance(out.get('force_check'), dict) else None)
    return row, recs


def main(sub='runs'):
    gate = load_gate()
    rows = []
    for folder in sorted((HERE / sub).iterdir()):
        if folder.is_dir() and (folder / 'outcome.json').exists():
            row, _ = summarize(folder, gate)
            rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(HERE / f'{sub}_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    write_json(HERE / f'{sub}_summary.json', rows)
    for r in rows:
        print({k: r.get(k) for k in ('run', 'status', 'formation_full', 'formation_local', 'off_full_fraction',
                                    'off_local_fraction', 'final_waters', 'final_MgP_A', 'late_signature')})


if __name__ == '__main__':
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else 'runs')
