"""Check every reported number of the 13-A run against the stored records (12 Nov 2026). No MD is run.

  python reproducibility/runs/mgcv3_pi13_20261013_01/verify_results.py          (from the package/project root)
  python reproducibility/runs/mgcv3_pi13_20261013_01/verify_results.py --skip-coords   (without openmm / PSF parsing)

Checks, in order:
  1. Environment: src/env_protein_mgcv3.py has the SHA-256 written in ENV_DIFF.txt, and the 13-A copy in code/ differs
     from it only in the release target (13.5 A) and comment lines.
  2. Expert demonstrations: 12 of 12 reach the gate (demos_index.json and demos.pkl agree).
  3. Trained network: transformer_bc.pt loads into the TransformerAgent used by eval_mgcv3.py; SHA-256 printed.
  4. Per-episode table: actions, first-shell / local-gate / full-gate fractions and the medians of Mg-P, Mg displacement
     and GDP RMSD, recomputed from the 500 bias-off frames of each eval_s*.json, against RESULTS.md and
     Paper A/Draft/Revised_2026-10-28/policy_summary.json (the file the manuscript figures and text use).
  5. Event order (manuscript Figure 12): times recomputed from the per-action records against
     Paper A/Draft/Revised_2026-10-28/inputs/policy_event_times.json.
  6. 10-A versus 13-A comparison table of RESULTS.md, recomputed from both runs' eval folders.
  7. Coordinates: the saved end-of-continuation structure of every episode is measured again with the gate code
     (canonical_gate_20261005_01) and compared with the last stored bias-off frame.
Exit code 0 only if every check passes.
"""
import argparse
import difflib
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
RUN10 = ROOT / 'reproducibility/runs/mgcv3_20261006_01'
DRAFT = ROOT / 'Paper A/Draft/Revised_2026-10-28'
SEEDS = range(5000, 5008)
STEP_PS = 10            # one action = 10 ps of biased MD
FAILS = []


def check(ok, what):
    print(('  ok    ' if ok else '  FAIL  ') + what)
    if not ok:
        FAILS.append(what)
    return ok


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_eval(folder, seed):
    f = folder / f'eval_s{seed}.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None


def episode_row(e):
    """Recompute one row of the RESULTS.md per-seed table from the stored bias-off frames."""
    b = e.get('bias_off') or []
    med = lambda k: float(np.median([r[k] for r in b])) if b else float('nan')
    frac = lambda k: float(np.mean([r[k] for r in b])) if b else 0.0
    return {'T': e['T'], 'reached': e['reached'], 'first_shell': frac('first_shell_canonical'), 'local': frac('local'),
            'full': frac('full'), 'MgP': med('MgP_A'), 'Mgdisp': med('Mg_displacement_A'), 'GDP': med('GDP_RMSD_A')}


def env_check():
    print('1. Environment copy')
    diff_txt = (RUN / 'ENV_DIFF.txt').read_text(encoding='utf-8')
    want = re.search(r'source sha256 ([0-9a-f]{64})', diff_txt).group(1)
    check(sha(ROOT / 'src/env_protein_mgcv3.py') == want, 'src/env_protein_mgcv3.py matches the SHA-256 in ENV_DIFF.txt')
    a = (ROOT / 'src/env_protein_mgcv3.py').read_text(encoding='utf-8').splitlines()
    b = (RUN / 'code/env_protein_mgcv3.py').read_text(encoding='utf-8').splitlines()
    changed = [l[1:].strip() for l in difflib.unified_diff(a, b, lineterm='', n=0)
               if l[:1] in '+-' and not l.startswith(('+++', '---'))]
    code = [l for l in changed if l and not l.startswith('#')]
    check(len(code) == 2 and all(l.startswith('START_CV1_A, TARGET_CV1_A, TARGET_CV1_RADIUS_A') for l in code)
          and code[1].endswith('3.32, 13.50, 0.50') and code[0].endswith('3.32, 10.50, 0.50'),
          f'code/ copy changes only the release target 10.5 -> 13.5 A ({len(changed) - len(code)} comment lines added)')


def demo_check():
    print('2. Expert demonstrations')
    idx = json.loads((RUN / 'checkpoints/demos_index.json').read_text(encoding='utf-8'))
    _, reached = pickle.load(open(RUN / 'checkpoints/demos.pkl', 'rb'))
    check(len(idx) == 12 and all(d['reached'] for d in idx), f'demos_index.json: {sum(d["reached"] for d in idx)}/{len(idx)} reach the gate')
    check(len(reached) == 12 and all(reached), f'demos.pkl: {sum(map(bool, reached))}/{len(reached)} reach the gate')
    print(f'        actions per demonstration: {sorted(d["T"] for d in idx)}')


def net_check():
    print('3. Trained network')
    ck = RUN / 'checkpoints/transformer_bc.pt'
    print(f'        transformer_bc.pt sha256 {sha(ck)}')
    try:
        sys.path[:0] = [str(RUN / 'code'), str(ROOT / 'src')]
        import torch
        from agents import TransformerAgent
        from env_protein_mgcv3 import STATE_DIM, ACTION_DIM, MAX_ACTIONS_PER_EPISODE
        agent = TransformerAgent(STATE_DIM, ACTION_DIM, max_seq_len=MAX_ACTIONS_PER_EPISODE + 1)
        agent.load_state_dict(torch.load(ck, map_location='cpu'))
        n = sum(p.numel() for p in agent.parameters())
        check(True, f'loads into TransformerAgent(state {STATE_DIM}, action {ACTION_DIM}); {n:,} parameters')
    except ImportError as exc:
        print(f'  skip  network load ({exc}); needs torch and openmm')


def table_check():
    print('4. Per-episode table (RESULTS.md, policy_summary.json)')
    rows = {}
    for line in (RUN / 'RESULTS.md').read_text(encoding='utf-8').splitlines():
        m = re.match(r'\|\s*(50\d\d)\s*\|(.*)\|\s*$', line)
        if m:
            rows[int(m.group(1))] = [float(x) for x in m.group(2).split('|')]
    summary = {r['seed']: r for r in json.loads((DRAFT / 'policy_summary.json').read_text(encoding='utf-8'))['BC']}
    for seed in SEEDS:
        e = load_eval(RUN / 'eval', seed)
        r = episode_row(e)
        mine = [r['T'], r['first_shell'], r['local'], r['full'], r['MgP'], r['Mgdisp'], r['GDP']]
        digits = [0, 2, 2, 2, 1, 2, 2]
        rep = rows.get(seed)
        ok_md = rep is not None and all(abs(round(x, d) - y) < 1e-9 for x, d, y in zip(mine, digits, rep))
        s = summary.get(seed, {})
        ok_js = (s.get('T') == r['T'] and s.get('reached') == r['reached']
                 and all(abs(s.get(k, -1) - v) < 1e-9 for k, v in (('off_first_shell', r['first_shell']), ('off_local', r['local']),
                                                                    ('off_full', r['full']), ('off_MgP_median', r['MgP']))))
        check(e['reached'] and len(e['bias_off']) == 500 and ok_md and ok_js,
              f'seed {seed}: {r["T"]} actions, first shell {r["first_shell"]:.3f}, local {r["local"]:.3f}, full {r["full"]:.3f}, '
              f'Mg-P {r["MgP"]:.1f}, Mg disp {r["Mgdisp"]:.2f}, GDP {r["GDP"]:.2f}  (RESULTS.md {"=" if ok_md else "!="}, summary {"=" if ok_js else "!="})')


def events(e):
    """Event times (ps) from the per-action records; definitions match inputs/policy_event_times.json."""
    S = e['steps']
    first = lambda cond: next(((i + 1) * STEP_PS for i, s in enumerate(S) if cond(s)), None)
    return {'thr35': first(lambda s: s['reached3']),          # Thr35 OG1 beyond its CV3 target
            'pi_out': first(lambda s: s['cv1'] >= 4.5),        # Pi leaves the first shell
            'w3': first(lambda s: s['n_water'] >= 3), 'w4': first(lambda s: s['n_water'] >= 4),
            'pi74': first(lambda s: s['cv1'] >= 7.4), 'gate': first(lambda s: s['reached'])}


def event_check():
    print('5. Event order (Figure 12 input)')
    ref = json.loads((DRAFT / 'inputs/policy_event_times.json').read_text(encoding='utf-8'))
    for r in ref:
        e = load_eval(RUN / 'eval', 4999 + r['ep'])
        mine = events(e)
        check(all(mine[k] == r[k] for k in mine), f'episode {r["ep"]} (seed {4999 + r["ep"]}): {mine}')


def comparison_check():
    print('6. 10-A versus 13-A comparison (RESULTS.md)')
    stated = {}
    for line in (RUN / 'RESULTS.md').read_text(encoding='utf-8').splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) == 3 and re.fullmatch(r'\d+/\d+', cells[1] or '') and re.fullmatch(r'\d+/\d+', cells[2] or ''):
            stated[cells[0]] = (cells[1], cells[2])
    for label, folder in (('10 A', RUN10 / 'eval'), ('13 A', RUN / 'eval')):
        es = [e for e in (load_eval(folder, s) for s in SEEDS) if e]
        rs = [episode_row(e) for e in es]
        n = len(es)
        got = {'Policy episodes reaching the gate': sum(r['reached'] for r in rs),
               'First shell canonical ≥ 80% of bias-off frames': sum(r['first_shell'] >= 0.8 for r in rs),
               'Product persists (local gate ≥ 80% of bias-off frames)': sum(r['local'] >= 0.8 for r in rs),
               'Full gate ≥ 80% of bias-off frames': sum(r['full'] >= 0.8 for r in rs)}
        col = 0 if label == '10 A' else 1
        for k, v in got.items():
            want = stated.get(k, ('?', '?'))[col]
            check(want == f'{v}/{n}', f'{label}: {k}: {v}/{n} (stated {want})')


def coord_check():
    print('7. Saved end structures measured again with the gate code')
    pilot = ROOT / 'reproducibility/runs/shell_repair_pilot_20261005_01'
    sys.path[:0] = [str(pilot), str(ROOT / 'src'), str(ROOT / 'reproducibility/runs/canonical_gate_20261005_01')]
    from setup_common import load_basics, measure_frame, BOX_A
    from shell_gate import PoseReference, frame_metrics, load_gate, evaluate
    from analyze_pilot import local_gate
    config, registry = load_basics(); pose = PoseReference(registry); gate = load_gate()
    box = np.eye(3) * BOX_A
    for seed in SEEDS:
        e = load_eval(RUN / 'eval', seed); last = e['bias_off'][-1]
        pos = np.load(RUN / 'eval' / f'eval_s{seed}_end_biasoff_pos_A.npy').astype(float)
        m = frame_metrics(measure_frame(pos, box, registry, config, registry.keys), pose.measure(pos))
        same_flags = (bool(local_gate(m, gate)) == last['local'] and bool(evaluate(m, gate)[0]) == last['full']
                      and int(m['counts']['water']) == last['waters'] and int(m['counts']['thr35']) == last['thr35'])
        dev = max(abs(m[k] - last[k]) for k in ('MgP_A', 'Mg_displacement_A', 'GDP_RMSD_A'))
        check(same_flags and dev < 0.01, f'seed {seed}: local {last["local"]}, full {last["full"]}, {last["waters"]} waters, '
                                         f'Thr35 {last["thr35"]}; largest distance difference {dev:.4f} A')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-coords', action='store_true', help='skip check 7 (needs openmm and reads the 14-MB PSF)')
    a = ap.parse_args()
    for step in (env_check, demo_check, net_check, table_check, event_check, comparison_check):
        step()
    if not a.skip_coords:
        coord_check()
    print(f'\n{"ALL CHECKS PASSED" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED"}')
    sys.exit(1 if FAILS else 0)
