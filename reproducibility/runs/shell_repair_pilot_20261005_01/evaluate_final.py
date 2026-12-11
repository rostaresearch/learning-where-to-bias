"""Final evaluation: per-run table (primary full gate, secondary local gate) + which gate fields fail in bias-off frames."""
import collections
from analyze_pilot import *  # noqa
g = load_gate(); rows = []
for f in sorted((HERE / 'runs').iterdir()):
    if not (f / 'outcome.json').exists():
        continue
    row, recs = summarize(f, g)
    off = [r for r in recs if r['phase'] == 'off']
    if off:
        c = collections.Counter(k for r in off for k, b in g['upper_bounds'].items()
                                if r['metrics'].get(k) is not None and r['metrics'][k] > b)
        c['composition_mismatch'] = sum(not r['metrics']['composition'] for r in off)
        row['off_frames'] = len(off); row['off_ps'] = round(off[-1]['time_ps'] - off[0]['time_ps'] + 2)
        row['fail_fraction_by_field'] = {k: round(v / len(off), 3) for k, v in c.items()}
        row['median_GDP_RMSD_A'] = round(float(np.median([r['metrics']['GDP_RMSD_A'] for r in off])), 2)
        row['median_Mg_disp_A'] = round(float(np.median([r['metrics']['Mg_displacement_A'] for r in off])), 2)
    rows.append(row)
write_json(HERE / 'final_evaluation.json', rows)
print('| run | formed (local) | full gate off | local gate off | late signature | GDP RMSD | fails |')
for r in rows:
    print(f"| {r['run']} | {r.get('formation_local')} | {r.get('off_full_fraction')} | {r.get('off_local_fraction')} | "
          f"{r.get('late_signature')} | {r.get('median_GDP_RMSD_A')} | {r.get('fail_fraction_by_field')} |")
