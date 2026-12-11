"""Reference-calibrated canonical Mg-GDP shell gate (v1).

A frame passes only if ALL hold:
  composition  : exactly one terminal beta-O, Ser17 OG, four water O within 2.6 A;
                 no alpha/bridging/other GDP, Thr35, Pi or unexpected donor; Mg-P >= 7.4 A
  donor ranges : every member distance <= calibrated role bound
  geometry     : octahedral angle RMS deviation <= calibrated bound
  Mg position  : Mg displacement after Ras-core CA alignment <= bound (min over templates)
  GDP pose     : GDP heavy-atom RMSD (equivalent terminal O permutations) <= bound
Bounds come from gate_v1.json, frozen by calibrate.py from bias-free reference runs
before any intervention result is inspected.
"""
from itertools import permutations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
TEMPLATES = {'4OBE': ROOT / 'reproducibility/runs/reference_resolution_20261003_01/repair2_4OBE/after_k0.npz',
             '6MBT': ROOT / 'reproducibility/runs/reference_resolution_20261003_01/repair2_6MBT/after_k0.npz'}
EXCLUDED_CORE = lambda r: r in (95, 165) or 12 <= r <= 20 or 30 <= r <= 38 or 60 <= r <= 76


def fit(mobile, target):
    mc, tc = mobile.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (target - tc))
    c = np.eye(3); c[-1, -1] = np.linalg.det(u @ vt)
    rot = u @ c @ vt
    return rot, tc - mc @ rot


def rmsd(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


class PoseReference:
    def __init__(self, registry):
        atoms = registry.atoms
        self.core = [i for i, a in enumerate(atoms) if a['segment'] == 'PROA' and a['atom'] == 'CA' and not EXCLUDED_CORE(int(a['resid']))]
        self.gdp = {a['atom']: i for i, a in enumerate(atoms) if a['residue'] == 'GDP' and a['mass_Da'] > 2}
        self.names = sorted(self.gdp)
        self.idx = [self.gdp[n] for n in self.names]
        self.mg = registry.mg_index
        self.templates = {}
        for name, path in TEMPLATES.items():
            with np.load(path) as z:
                self.templates[name] = z['positions_A'].copy()
        maps = []
        for b in permutations(('O1B', 'O2B', 'O3B')):
            for a in permutations(('O1A', 'O2A')):
                m = dict(zip(('O1B', 'O2B', 'O3B', 'O1A', 'O2A'), b + a))
                maps.append([self.gdp[m.get(n, n)] for n in self.names])
        self.maps = maps

    def measure(self, positions):
        out = {}
        for name, ref in self.templates.items():
            rot, tr = fit(positions[self.core], ref[self.core])
            al = positions @ rot + tr
            out[name] = {'Mg_displacement_A': float(np.linalg.norm(al[self.mg] - ref[self.mg])),
                         'GDP_equivalent_RMSD_A': min(rmsd(al[self.idx], ref[m]) for m in self.maps)}
        return {'Mg_displacement_A': min(v['Mg_displacement_A'] for v in out.values()),
                'GDP_equivalent_RMSD_A': min(v['GDP_equivalent_RMSD_A'] for v in out.values()),
                'per_template': out}


def role_distances(observation):
    d = {'beta': [], 'ser17': [], 'water': []}
    key = {'gdp_beta_terminal': 'beta', 'ser17': 'ser17', 'water': 'water'}
    for donor in observation['donors_within_export_radius']:
        if donor['inside_hard_cutoff'] and donor['group'] in key:
            d[key[donor['group']]].append(donor['distance_A'])
    return d


def frame_metrics(observation, pose):
    rd = role_distances(observation)
    oct_ = observation['octahedral_angle_diagnostic']
    return {'composition': bool(observation['candidate_composition_match']),
            'counts': observation['hard_donor_counts'], 'MgP_A': observation['MgP_A'],
            'beta_max_A': max(rd['beta']) if rd['beta'] else None,
            'ser17_A': max(rd['ser17']) if rd['ser17'] else None,
            'water_max_A': max(rd['water']) if rd['water'] else None,
            'angle_rms_deg': oct_.get('rms_angle_deviation_deg') if oct_.get('available') else None,
            'Mg_displacement_A': pose['Mg_displacement_A'], 'GDP_RMSD_A': pose['GDP_equivalent_RMSD_A']}


def evaluate(metrics, gate):
    if not metrics['composition']:
        return False, ['composition']
    failed = []
    for field, bound in gate['upper_bounds'].items():
        value = metrics[field]
        if value is None or value > bound:
            failed.append(field)
    return not failed, failed


def load_gate():
    return json.loads((HERE / 'gate_v1.json').read_text())
