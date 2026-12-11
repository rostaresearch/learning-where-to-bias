"""Per-frame Mg-site geometry from the saved frames of every pilot run and of the 4OBE/6MBT reference MD.

Output: figures/cache/<name>.npz with time, phase, Mg-donor distances, first-shell water count and water identities.
Distances use the minimum image. A pocket frame holds every atom within 12 A of Mg; an atom absent from it is
>12 A away and stored as NaN (plotted as '>12 A').
"""
import glob
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
sys.path.insert(0, str(PILOT))
from setup_common import load_basics  # noqa: E402
from mg_coordination import minimum_image  # noqa: E402

CUT = 2.6
config, reg = load_basics()
MG = reg.mg_index
IDX = {'thr35': 526, 'ser17': 241, 'O1A': 7833, 'O2A': 7834, 'O1B': 7837, 'O2B': 7838, 'O3B': 7839, 'pi': reg.pi_p_index}
assert reg.atoms[526]['atom'] == 'OG1' and reg.atoms[241]['atom'] == 'OG' and reg.atoms[7833]['atom'] == 'O1A'
WATER_O = np.array([i for i, a in enumerate(reg.atoms) if a['residue'] == 'TIP3' and a['atom'] == 'OH2'])
WATER_RES = {int(i): f"{reg.atoms[i]['segment']}:{reg.atoms[i]['resid']}" for i in WATER_O}
OUT = HERE / 'cache'
OUT.mkdir(exist_ok=True)


def frame_geometry(fn):
    with np.load(fn) as z:
        box = z['box_A']; t = float(z['time_ps'])
        if 'positions_A' in z:
            idx = None; pos = z['positions_A'].astype(np.float64)
        else:
            idx = z['pocket_indices']; pos = z['pocket_positions_A'].astype(np.float64)
    if idx is None:
        get = lambda i: pos[i]  # noqa: E731
        wat = WATER_O; wpos = pos[WATER_O]
    else:
        where = {int(a): k for k, a in enumerate(idx)}
        get = lambda i: pos[where[i]] if i in where else None  # noqa: E731
        m = np.isin(idx, WATER_O); wat = idx[m]; wpos = pos[m]
    mg = get(MG)
    d = {}
    for k, i in IDX.items():
        p = get(i)
        d[k] = np.nan if p is None else float(np.linalg.norm(minimum_image(p - mg, box)))
    dw = np.linalg.norm(minimum_image(wpos - mg, box), axis=1)
    order = np.argsort(dw)
    inside = [int(wat[j]) for j in order if dw[j] <= CUT]
    return t, d, dw[order[:6]], inside


def extract(name, files, phase_of):
    rows, wd, wids = [], [], []
    for fn in files:
        t, d, nearest, inside = frame_geometry(fn)
        rows.append([t, phase_of(t)] + [d[k] for k in IDX]); wd.append(np.pad(nearest, (0, 6 - len(nearest)), constant_values=np.nan))
        wids.append(inside)
    rows = np.array(rows)
    np.savez_compressed(OUT / f'{name}.npz', time_ps=rows[:, 0], phase_off=rows[:, 1],
                        **{f'd_{k}': rows[:, 2 + j] for j, k in enumerate(IDX)}, water_nearest6=np.array(wd),
                        water_ids=json.dumps(wids))
    print(name, len(files), flush=True)


if __name__ == '__main__':
    for run in sorted((PILOT / 'runs').iterdir()):
        if run.is_dir() and not (OUT / f'{run.name}.npz').exists():
            extract(run.name, sorted(glob.glob(str(run / 'frames' / '*.npz'))), lambda t: float(t > 220 + 1e-6))
    ref = PILOT.parent / 'reference_long_20261003_01' / 'controls'
    for rep in sorted(ref.iterdir()):
        if rep.is_dir() and not (OUT / f'REF_{rep.name}.npz').exists():
            extract(f'REF_{rep.name}', sorted(glob.glob(str(rep / 'frames' / '*.npz')))[::5], lambda t: 1.0)
    (OUT / 'water_residues.json').write_text(json.dumps(WATER_RES))
