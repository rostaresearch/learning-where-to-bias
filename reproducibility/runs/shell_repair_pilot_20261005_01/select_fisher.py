"""Protein-only Fisher coordinate (Edina's seed-501 recipe, rebuilt on local data).

Local ensemble  : bias-free endpoint controls (learned_0, learned_1, endpoint_100ns; 3 reps x 100 ps)
Target ensemble : bias-free canonical references (4OBE/6MBT x 3 reps, 100-1000 ps)
Candidates      : PROA heavy atoms of residues 10-80 (P-loop, switch I, switch II); no Mg, GDP, Pi or water.
Restriction     : every pair contains one Thr35 heavy atom (as in Edina's listed seed-501 terms);
                  the unrestricted selection is dominated by Tyr32 graft differences (see REPORT).
Score           : J = (mu_t - mu_l)^2 / (var_t + var_l) per pair distance, residue separation >= 3;
                  keep best pair per partner atom, then top 15 by J (Edina used 15 distances).
Output          : fisher_cv.json with atom pairs, signs, local/target means, J.
"""
import json
from pathlib import Path
import numpy as np
from setup_common import *  # noqa

END = ROOT / 'reproducibility/runs/endpoint_comparison_20261004_01/endpoint_continuations'
REF = ROOT / 'reproducibility/runs/reference_long_20261003_01/controls'
N_SELECT = 15


def frames(folders, stride):
    out = []
    for f in folders:
        for p in sorted((f / 'frames').glob('*.npz'))[::stride]:
            with np.load(p) as z:
                out.append(z['positions_A'])
    return out


def main():
    config, registry = load_basics()
    atoms = registry.atoms
    cand = [i for i, a in enumerate(atoms) if a['segment'] == 'PROA' and 10 <= int(a['resid']) <= 80
            and a['element'] != 'H']
    resid = np.array([int(atoms[i]['resid']) for i in cand])
    iu, ju = np.triu_indices(len(cand), 1)
    keep = (np.abs(resid[iu] - resid[ju]) >= 3) & ((resid[iu] == 35) | (resid[ju] == 35))
    iu, ju = iu[keep], ju[keep]
    local_f = [END / f'{s}_rep{r}' for s in ('learned_0', 'learned_1', 'endpoint_100ns') for r in (1, 2, 3)]
    ref_f = sorted(p for p in REF.iterdir() if p.is_dir())
    def dist_stats(fr):
        s = np.zeros(len(iu)); s2 = np.zeros(len(iu))
        for x in fr:
            c = x[cand]
            d = np.linalg.norm(c[iu] - c[ju], axis=1)   # intra-protein, no wrapping needed (whole molecule)
            s += d; s2 += d * d
        n = len(fr); m = s / n
        return m, s2 / n - m * m, n
    ml, vl, nl = dist_stats(frames(local_f, 2))
    mt, vt, nt = dist_stats(frames(ref_f, 10))
    J = (mt - ml) ** 2 / (vt + vl + 1e-6)
    order = np.argsort(-J)
    chosen, seen = [], set()
    for k in order:
        a, b = cand[iu[k]], cand[ju[k]]
        key = b if int(atoms[a]['resid']) == 35 else a
        if key in seen:
            continue
        seen.add(key)
        chosen.append({'atoms': [int(a), int(b)],
                       'labels': [f"{atoms[a]['residue']}{atoms[a]['resid']}:{atoms[a]['atom']}", f"{atoms[b]['residue']}{atoms[b]['resid']}:{atoms[b]['atom']}"],
                       'local_mean_A': float(ml[k]), 'target_mean_A': float(mt[k]), 'J': float(J[k]),
                       'sign': float(np.sign(mt[k] - ml[k]))})
        if len(chosen) == N_SELECT:
            break
    z_local = sum(c['sign'] * c['local_mean_A'] for c in chosen)
    z_target = sum(c['sign'] * c['target_mean_A'] for c in chosen)
    out = {'pairs': chosen, 'z_local_A': z_local, 'z_target_A': z_target, 'n_local_frames': nl, 'n_target_frames': nt,
           'candidate_atoms': len(cand), 'candidate_pairs': int(len(iu)),
           'recipe': 'Edina seed-501 style: protein-only heavy-atom distances, Fisher J, signed-sum CV z = sum sign_i d_i',
           'script_sha256': sha(Path(__file__))}
    write_json(HERE / 'fisher_cv.json', out)
    for c in chosen:
        print(f"{c['labels'][0]:>14} - {c['labels'][1]:<14} local {c['local_mean_A']:6.2f} target {c['target_mean_A']:6.2f} J {c['J']:8.1f}")
    print('z local', z_local, 'z target', z_target)


if __name__ == '__main__':
    main()
