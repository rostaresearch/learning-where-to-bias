"""Minimum-run queue (PLAN addendum 3). 1) finish EW_learned_0_s2; 2) run_pilot stage q2; 3) conditional runs:
B0 (no shell control, wall only) on any start/seed where an EW or P/PG run persisted (local gate); PG on learned_1 and
endpoint_100ns seed 1 only if a PG learned_0 run persisted. Rules fixed before any q2 result."""
import subprocess, sys, json
from pathlib import Path
HERE = Path(__file__).parent; PY = sys.executable


def sh(*a):
    print('>>', *a, flush=True); subprocess.run([PY, *a], cwd=HERE)


sh('resume_off.py', 'EW_learned_0_s2')
sh('run_pilot.py', 'q2')
sh('analyze_pilot.py', 'runs')
rows = json.loads((HERE / 'runs_summary.json').read_text())
done = {r['run'] for r in rows}
extra = []
for r in rows:
    if r.get('persistence_local') and r['arm'] != 'B0':
        extra.append(('B0', r['start'], r['seed']))
    if r.get('persistence_local') and r['arm'] == 'PG' and r['start'] == 'learned_0':
        extra += [('PG', 'learned_1', 1), ('PG', 'endpoint_100ns', 1)]
extra = [e for i, e in enumerate(extra) if e not in extra[:i] and f'{e[0]}_{e[1]}_s{e[2]}' not in done]
print('conditional runs:', extra, flush=True)
for arm, start, seed in extra:
    sh('run_pilot.py', 'job', arm, start, str(seed))
sh('analyze_pilot.py', 'runs')
print('QUEUE_Q2_DONE', flush=True)
