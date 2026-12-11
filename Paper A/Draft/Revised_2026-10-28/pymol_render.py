"""PyMOL renderings of the Ras Mg site from the real simulation coordinates (9 Oct 2026).

Each state is written as a PDB (Ras chain, GDP, Mg, Pi and the water molecules within 6 Å of Mg) from the full-system
coordinates saved by the runs, using the CHARMM topology for residue and atom names. Structures are superposed on the
Ras Cα core (residues 12–20, 30–40 and 60–76 excluded, as in Edina's render_ras_structures.pml) and rendered with her
preset: transparent Ras cartoon, switch I orange, switch II gold, GDP teal, Pi orange, Mg green, Ser17/Thr35/Asp57
grey sticks, first-shell waters, and dashed Mg–O contacts ≤ 2.6 Å.

  python pymol_render.py            -> figures/pymol/*.png, pdb_states/*.pdb, then figures composed by compose_pymol.py
"""
import glob
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PILOT = ROOT / 'reproducibility/runs/shell_repair_pilot_20261005_01/runs'
REF = ROOT / 'reproducibility/runs/reference_long_20261003_01/controls'
MGCV3 = ROOT / 'reproducibility/runs/mgcv3_pi13_20261013_01'
PDB_DIR = HERE / 'pdb_states'; PNG_DIR = HERE / 'figures' / 'pymol'
MG = 7799


def last_full(run):
    for f in sorted(glob.glob(str(PILOT / run / 'frames' / '*.npz')))[::-1]:
        with np.load(f) as z:
            if 'positions_A' in z.files:
                return f
    raise FileNotFoundError(run)


def first_frame(run):
    return sorted(glob.glob(str(PILOT / run / 'frames' / '*.npz')))[0]


STATES = {   # name: (coordinate file, description)
    'start_learned_0': (lambda: first_frame('PG_learned_0_s1'), 'learned_0 reactant-side start'),
    'P_learned_0_s1': (lambda: last_full('P_learned_0_s1'), 'protein-only drive, 400 ps'),
    'PG_learned_0_s1': (lambda: last_full('PG_learned_0_s1'), 'PG, 1.2 ns (1 ns without bias)'),
    'ref_4OBE': (lambda: sorted(glob.glob(str(REF / '4OBE_rep1' / 'frames' / '*.npz')))[-1], 'reference 4OBE, 1 ns'),
    'PG_learned_0_s2': (lambda: last_full('PG_learned_0_s2'), ''), 'PG_learned_1_s1': (lambda: last_full('PG_learned_1_s1'), ''),
    'PG_endpoint_100ns_s1': (lambda: last_full('PG_endpoint_100ns_s1'), ''), 'EW_learned_0_s2': (lambda: last_full('EW_learned_0_s2'), ''),
    'B0_learned_0_s2': (lambda: last_full('B0_learned_0_s2'), ''), 'P_learned_0_s2': (lambda: last_full('P_learned_0_s2'), ''),
    'EW_learned_1_s1': (lambda: last_full('EW_learned_1_s1'), ''),
    # 28 Oct: GDP-Pi reactant (src/step3_input.pdb coordinates, saved by inputs/ as a position array)
    'reactant': (lambda: str(HERE / 'inputs/reactant_step3_input_pos_A.npy'), 'GDP-Pi reactant, start of every episode'),
    'endpoint_100ns': (lambda: first_frame('PG_endpoint_100ns_s1'), 'two-CV endpoint after 100 ns without adaptive bias'),
}
for sub, tag in (('eval', 'BC'),):     # learned-policy endpoints (13-A run)
    for f in sorted((MGCV3 / sub).glob('eval_s*_end_biasoff_pos_A.npy')):
        seed = f.name.split('_')[1]
        STATES[f'{tag}_{seed}_episode'] = (lambda f=f: str(f).replace('end_biasoff', 'end_episode'), '')
        STATES[f'{tag}_{seed}_biasoff'] = (lambda f=f: str(f), '')


def load_positions(fn):
    if fn.endswith('.npy'):
        return np.load(fn).astype(float)
    with np.load(fn) as z:
        return z['positions_A'].astype(float)


def write_pdb(name, fn, top, box=101.0):
    pos = load_positions(fn)
    mg = pos[MG]
    pos = mg + ((pos - mg + box / 2) % box - box / 2)                 # unwrap around Mg (minimum image)
    atoms = list(top.atoms())
    keep_chain = {0: 'A', 2: 'M', 3: 'G', 4: 'P'}
    lines, serial = [], 0
    for res in top.residues():
        ci = res.chain.index
        if ci in keep_chain:
            chain = keep_chain[ci]
        elif res.name in ('HOH', 'TIP3', 'WAT'):
            o = [a for a in res.atoms() if a.element is not None and a.element.symbol == 'O']
            if not o or np.linalg.norm(pos[o[0].index] - mg) > 6.0:
                continue
            chain = 'W'
        else:
            continue
        # whole residues: undo PBC splits relative to the residue's first atom
        ra = list(res.atoms()); r0 = pos[ra[0].index]
        for a in ra:
            p = r0 + ((pos[a.index] - r0 + box / 2) % box - box / 2)
            serial += 1
            rn = {'H2PO4': 'H2P'}.get(res.name, res.name)[:3]
            el = a.element.symbol if a.element is not None else a.name[0]
            nm = a.name if len(a.name) == 4 else ' ' + a.name
            lines.append('%-6s%5d %-4s %3s %1s%4s    %8.3f%8.3f%8.3f  1.00  0.00          %2s' %
                         ('HETATM' if chain != 'A' else 'ATOM', serial % 100000, nm[:4], rn, chain,
                          str(res.id)[-4:], p[0], p[1], p[2], el.upper()))
    PDB_DIR.mkdir(exist_ok=True)
    (PDB_DIR / f'{name}.pdb').write_text('\n'.join(lines) + '\nEND\n')


PRESET = """
set_color rasblue, [0.55, 0.74, 0.85]
set_color switchorange, [0.95, 0.62, 0.48]
set_color switchgold, [0.97, 0.84, 0.55]
set_color gdpcyan, [0.00, 0.58, 0.58]
set_color phosphorange, [0.88, 0.36, 0.10]
set_color mggreen, [0.10, 0.68, 0.30]
set_color residgrey, [0.50, 0.53, 0.58]
set_color shellgreen, [0.10, 0.55, 0.25]
bg white
set orthoscopic, on
set depth_cue, 0
set ray_shadows, 0
set ray_trace_mode, 1
set ray_trace_color, [0.25, 0.25, 0.25]
set ray_trace_gain, 0.05
set antialias, 2
set ambient, 0.32
set direct, 0.5
set spec_reflect, 0
set cartoon_fancy_helices, on
set cartoon_smooth_loops, on
set cartoon_transparency, 0.35
set cartoon_highlight_color, -1
set stick_radius, 0.2
set sphere_scale, 0.45
set dash_width, 2.4
set dash_gap, 0.2
set dash_length, 0.22
set dash_color, shellgreen
set label_font_id, 7
set label_color, black
set label_outline_color, white
set float_labels, on
set ray_opaque_background, on
"""


def render(names, size=(1500, 1350)):
    import pymol
    pymol.finish_launching(['pymol', '-qc'])
    from pymol import cmd
    for line in PRESET.strip().splitlines():
        cmd.do(line)
    core = 'name CA and chain A and not resi 12-20+30-40+60-76'
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    ref = 'start_learned_0'
    cmd.load(str(PDB_DIR / f'{ref}.pdb'), 'refobj')
    view = None
    for name in names:
        cmd.load(str(PDB_DIR / f'{name}.pdb'), name)
        cmd.pair_fit(f'{name} and {core}', f'refobj and {core}')
        cmd.disable('all'); cmd.enable(name)
        cmd.hide('everything', 'all')
        o = name
        cmd.show('cartoon', f'{o} and chain A')
        cmd.color('rasblue', f'{o} and chain A')
        cmd.color('switchorange', f'{o} and chain A and resi 30-40')
        cmd.color('switchgold', f'{o} and chain A and resi 60-76')
        cmd.set('cartoon_side_chain_helper', 1)
        cmd.show('sticks', f'{o} and chain A and resi 17+35+57 and not name N+C+O')
        cmd.color('residgrey', f'{o} and chain A and resi 17+35+57 and elem C')
        cmd.show('sticks', f'{o} and chain G+P')
        cmd.color('gdpcyan', f'{o} and chain G and elem C+P')
        cmd.color('phosphorange', f'{o} and chain P and elem P')
        cmd.color('red', f'{o} and elem O and not chain A')
        cmd.color('red', f'{o} and chain A and resi 17+35+57 and elem O')
        cmd.color('white', f'{o} and elem H')
        cmd.hide('everything', f'{o} and elem H and not (chain W or (chain A and name HG1+HG))')
        cmd.select('shell', f'{o} and elem O and (not chain M) within 2.6 of ({o} and chain M)')
        cmd.select('fw', f'byres ({o} and chain W and shell)')
        cmd.show('sticks', 'fw')
        cmd.show('spheres', f'{o} and chain M'); cmd.color('mggreen', f'{o} and chain M')
        cmd.distance(f'd_{o}', f'{o} and chain M', 'shell', 2.6, mode=0)
        cmd.hide('labels', f'd_{o}')
        if view is None:
            cmd.orient(f'refobj and (chain M or chain G or (chain A and resi 17+35+57))')
            cmd.center(f'refobj and chain M')
            cmd.zoom(f'refobj and chain M', 15)
            view = cmd.get_view()
        cmd.set_view(view)
        cmd.disable('refobj')
        cmd.png(str(PNG_DIR / f'{name}.png'), width=size[0], height=size[1], dpi=300, ray=1)
        # pixel positions of the atoms to be labelled (labels are drawn by compose_pymol.py at caption size)
        import json
        v = cmd.get_view(); R = np.array(v[0:9]).reshape(3, 3); cam = np.array(v[9:12]); orig = np.array(v[12:15])
        hh = -cam[2] * np.tan(np.radians(float(cmd.get('field_of_view')) / 2)); hw = hh * size[0] / size[1]
        pix = {}
        for lab, sel in (('Thr35', 'chain A and resi 35 and name OG1'), ('Ser17', 'chain A and resi 17 and name OG'),
                         ('Asp57', 'chain A and resi 57 and name CG'), ('Pi', 'chain P and elem P'),
                         ('GDP', 'chain G and name C8'), ('Mg', 'chain M')):
            m = cmd.get_model(f'{o} and {sel}').atom
            if m:
                q = (np.array(m[0].coord) - orig) @ R + cam
                pix[lab] = [(q[0] / hw + 1) / 2 * size[0], (1 - q[1] / hh) / 2 * size[1]]
        (PNG_DIR / f'{name}_labels.json').write_text(json.dumps(pix))
        print('rendered', name, flush=True)
        cmd.delete(f'd_{o}'); cmd.delete('shell'); cmd.delete('fw'); cmd.disable(name)


if __name__ == '__main__':
    from openmm.app import CharmmPsfFile
    top = CharmmPsfFile(str(ROOT / 'src/step3_input.psf')).topology
    names = sys.argv[1:] or list(STATES)
    for n in names:
        write_pdb(n, STATES[n][0](), top)
    render(names)
