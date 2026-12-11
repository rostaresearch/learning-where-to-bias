"""Manuscript-style figures for the shell-repair pilot and the memory ablation (6 Oct 2026).

Inputs: figures/cache/*.npz (extract_traj.py), runs/*/records.json, final_evaluation.json, gate_v1,
memory_ablation_20261005_01/runs/*.json. Outputs: figures/Fig*.png + .pdf, pocket PDB snapshots in figures/pdb/.
"""
import glob
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
sys.path.insert(0, str(PILOT))
from setup_common import load_basics  # noqa: E402
from mg_coordination import minimum_image  # noqa: E402
from shell_gate import load_gate  # noqa: E402

CACHE = HERE / 'cache'
CUT = 2.6
config, REG = load_basics()
MG = REG.mg_index
GATE = load_gate()

# reference palette (dataviz skill, light mode); text never wears series colour
C = {'blue': '#2a78d6', 'orange': '#eb6834', 'aqua': '#1baf7a', 'yellow': '#eda100', 'magenta': '#e87ba4',
     'green': '#008300', 'violet': '#4a3aa7', 'red': '#e34948'}
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
LIG = {'thr35': ('Thr35 OG1', C['orange']), 'alpha': ('GDP α-phosphate O', C['violet']),
       'beta': ('GDP β-phosphate O', C['blue']), 'ser17': ('Ser17 OG', C['aqua'])}
ARM = {'B0': ('No shell control (B0)', MUTED), 'P': ('Protein-only push (P)', C['orange']),
       'PG': ('Protein push + GDP release (PG)', C['blue']), 'EW': ('Direct shell control (EW)', C['violet'])}
START = {'learned_0': 'learned_0', 'learned_1': 'learned_1', 'endpoint_100ns': 'endpoint_100ns'}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6,
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'legend.frameon': False, 'figure.dpi': 150,
                     'savefig.dpi': 300, 'figure.facecolor': 'white', 'axes.facecolor': 'white'})


def save(fig, name):
    fig.savefig(HERE / f'{name}.png', bbox_inches='tight')
    fig.savefig(HERE / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print('wrote', name, flush=True)


def load(name):
    z = np.load(CACHE / f'{name}.npz')
    d = {k: z[k] for k in z.files if k != 'water_ids'}
    d['water_ids'] = json.loads(str(z['water_ids']))
    d['nw'] = np.array([len(x) for x in d['water_ids']])
    d['alpha'] = np.fmin(d['d_O1A'], d['d_O2A'])
    d['beta'] = np.nanmin(np.vstack([d['d_O1B'], d['d_O2B'], d['d_O3B']]), axis=0)
    d['thr35'] = d['d_thr35']; d['ser17'] = d['d_ser17']
    return d


def records(name):
    return json.loads((PILOT / 'runs' / name / 'records.json').read_text())


EVAL = {r['run']: r for r in json.loads((PILOT / 'final_evaluation.json').read_text())}
RUNS = sorted(EVAL, key=lambda n: (['B0', 'P', 'PG', 'EW'].index(EVAL[n]['arm']), list(START).index(EVAL[n]['start']), EVAL[n]['seed']))


def label(n):
    r = EVAL[n]
    return f"{r['arm']} · {r['start']} · seed {r['seed']}"


def shade_driven(ax):
    ax.axvspan(0, 220, color='#f1f0ec', lw=0, zorder=0)


# ---------------------------------------------------------------- Fig 1 / S1: time courses
def timecourse(ax_d, ax_w, n, show_legend=False, title=None):
    d = load(n); t = d['time_ps']
    for a in (ax_d, ax_w):
        shade_driven(a)
    for k, (lab, col) in LIG.items():
        y = np.where(np.isnan(d[k]), 12.0, d[k])
        ax_d.plot(t, np.clip(y, 0, 12), color=col, lw=1.0, label=lab, zorder=3)
    ax_d.axhline(CUT, color=INK2, lw=.6, ls=(0, (3, 2)), zorder=2)
    ax_d.set_ylim(1.5, 9.5); ax_d.set_yticks([2, 4, 6, 8])
    ax_d.grid(axis='y', color=GRID, lw=.5); ax_d.set_axisbelow(True)
    ax_w.step(t, d['nw'], where='post', color=C['aqua'] if False else INK, lw=1.0)
    ax_w.fill_between(t, 0, d['nw'], step='post', color=C['blue'], alpha=.18, lw=0)
    ax_w.axhline(4, color=C['green'], lw=.8, ls=(0, (3, 2)))
    ax_w.set_ylim(0, 5.4); ax_w.set_yticks([0, 2, 3, 4])
    ax_w.grid(axis='y', color=GRID, lw=.5); ax_w.set_axisbelow(True)
    ax_w.set_xlim(0, t.max()); ax_d.set_xlim(0, t.max())
    if title:
        ax_d.set_title(title, loc='left', fontweight='bold')
    return d


def fig1():
    sel = ['B0_learned_0_s1', 'P_learned_0_s1', 'PG_learned_0_s1', 'EW_learned_0_s2']
    titles = ['a  No shell control\n    (B0, seed 1)', 'b  Protein-only push\n    (P, seed 1)',
              'c  Protein push + GDP release\n    (PG, seed 1)', 'd  Direct shell control\n    (EW, seed 2)']
    fig, axs = plt.subplots(2, 4, figsize=(7.4, 3.9), gridspec_kw={'height_ratios': [1.7, 1], 'hspace': .12, 'wspace': .28},
                            sharex='col')
    for j, (n, ti) in enumerate(zip(sel, titles)):
        timecourse(axs[0, j], axs[1, j], n, title=ti)
        axs[1, j].set_xlabel('Time (ps)')
        if j == 0:
            axs[0, j].set_ylabel('Mg–O distance (Å)'); axs[1, j].set_ylabel('First-shell\nwaters')
        xmax = axs[0, j].get_xlim()[1]
        axs[0, j].text(110, 9.0, 'bias on', ha='center', fontsize=6.3, color=INK2)
        axs[0, j].text(220 + (xmax - 220) / 2, 9.0, 'bias off', ha='center', fontsize=6.3, color=INK2)
    axs[0, 0].text(axs[0, 0].get_xlim()[1] * .97, CUT + .12, '2.6 Å cutoff', ha='right', fontsize=6, color=INK2)
    axs[1, 0].text(axs[1, 0].get_xlim()[1] * .97, 4.25, 'canonical: 4', ha='right', fontsize=6, color=C['green'])
    handles = [Line2D([], [], color=c, lw=1.6, label=l) for l, c in LIG.values()]
    fig.legend(handles=handles, loc='upper center', ncol=4, bbox_to_anchor=(.5, 1.04), fontsize=7.5)
    fig.text(.5, -.03, 'All four runs start from the same learned_0 structure. Grey: biased phase (220 ps); then all bias is removed.',
             ha='center', fontsize=6.5, color=INK2)
    save(fig, 'Fig1_Thr35_exit_and_water_entry')


def figS1():
    fig, axs = plt.subplots(6, 4, figsize=(7.6, 11.0), gridspec_kw={'height_ratios': [1.6, 1] * 3, 'hspace': .42, 'wspace': .32})
    for k, n in enumerate(RUNS):
        r, c = divmod(k, 4)
        timecourse(axs[2 * r, c], axs[2 * r + 1, c], n)
        axs[2 * r, c].set_title(label(n), loc='left', fontsize=7, fontweight='bold')
        axs[2 * r, c].tick_params(labelbottom=False)
        res = EVAL[n]
        axs[2 * r, c].text(.98, .97, f"local {res['off_local_fraction']:.2f} · full {res['off_full_fraction']:.2f}",
                           transform=axs[2 * r, c].transAxes, ha='right', va='top', fontsize=6, color=INK2)
        if c == 0:
            axs[2 * r, c].set_ylabel('Mg–O (Å)'); axs[2 * r + 1, c].set_ylabel('Waters')
        if r == 2:
            axs[2 * r + 1, c].set_xlabel('Time (ps)')
    handles = [Line2D([], [], color=c, lw=1.6, label=l) for l, c in LIG.values()]
    fig.legend(handles=handles, loc='upper center', ncol=4, bbox_to_anchor=(.5, .935), fontsize=7.5)
    fig.suptitle('All 12 pilot runs: Mg–ligand distances and first-shell water count (grey = biased phase)', y=.955, fontsize=9)
    save(fig, 'FigS1_all_runs_timecourses')


# ---------------------------------------------------------------- Fig 2: molecular snapshots
ELEM_COL = {'C': '#6b6b6b', 'O': '#e34948', 'N': '#2a78d6', 'P': '#eda100', 'H': '#f2f2f2', 'S': '#d4c400', 'MG': '#1baf7a'}
ELEM_R = {'C': 55, 'O': 60, 'N': 55, 'P': 85, 'H': 18, 'MG': 160}


def frame_atoms(fn):
    with np.load(fn) as z:
        box = z['box_A']
        if 'positions_A' in z:
            pos = z['positions_A'].astype(float); idx = np.arange(len(pos))
        else:
            idx = z['pocket_indices']; pos = z['pocket_positions_A'].astype(float)
    mg = pos[np.flatnonzero(idx == MG)[0]]
    rel = minimum_image(pos - mg, box)
    return idx, rel


def pocket_selection(idx, rel):
    """Mg, Ser17, Thr35, GDP phosphates + ribose, H2PO4, waters with O within 3.0 A (with their H)."""
    keep = []
    dist = np.linalg.norm(rel, axis=1)
    pos_of = {int(i): k for k, i in enumerate(idx)}
    for k, i in enumerate(idx):
        a = REG.atoms[i]
        res, nm = a['residue'], a['atom']
        if i == MG:
            keep.append(k)
        elif a['segment'] == 'PROA' and a['resid'] in ('17', '35') and nm not in ('N', 'C', 'O', 'HN', 'HA') and (nm[0] != 'H' or nm in ('HG1',)):
            keep.append(k)
        elif res == 'GDP' and nm in ('PA', 'O1A', 'O2A', 'O3A', 'PB', 'O1B', 'O2B', 'O3B', "O5'"):
            keep.append(k)
        elif res == 'TIP3' and nm == 'OH2' and dist[k] <= 3.0:
            keep.append(k)
            for h in (i + 1, i + 2):
                if h in pos_of:
                    keep.append(pos_of[h])
    return np.array(sorted(set(keep)))


import matplotlib.patheffects as pe  # noqa: E402
HALO = [pe.withStroke(linewidth=2.2, foreground='white')]
VIEW = None


def view_matrix(X):
    """Fixed orthographic view: look along the smallest principal axis of the reference pocket."""
    _, _, vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    R = vt.copy()
    if np.linalg.det(R) < 0:
        R[2] *= -1
    return R


def draw_pocket(ax, idx, rel, title):
    global VIEW
    sel = pocket_selection(idx, rel)
    I, X0 = idx[sel], rel[sel]
    if VIEW is None:
        VIEW = view_matrix(X0)
    X = X0 @ VIEW.T
    el = [('MG' if i == MG else REG.atoms[i]['element']) for i in I]
    dmg = np.linalg.norm(X0, axis=1)
    segs = []
    for a in range(len(I)):
        for b in range(a + 1, len(I)):
            if MG in (I[a], I[b]):
                continue
            lim = 1.25 if 'H' in (el[a], el[b]) else 1.95
            same = (REG.atoms[I[a]]['resid'] == REG.atoms[I[b]]['resid']
                    and REG.atoms[I[a]]['segment'] == REG.atoms[I[b]]['segment'])
            if same and np.linalg.norm(X0[a] - X0[b]) < lim:
                segs.append((min(X[a, 2], X[b, 2]), a, b))
    for k, i in enumerate(I):
        if i != MG and el[k] == 'O' and dmg[k] <= CUT:
            ax.plot([0, X[k, 0]], [0, X[k, 1]], color=C['green'], lw=1.6, ls=(0, (2.5, 1.5)), zorder=1.5)
    for _, a, b in sorted(segs):
        ax.plot([X[a, 0], X[b, 0]], [X[a, 1], X[b, 1]], color='#8d8c86', lw=2.4, zorder=1, solid_capstyle='round')
    R = {'C': .42, 'O': .45, 'N': .42, 'P': .6, 'H': .2, 'MG': .75}
    zmin, zmax = X[:, 2].min(), X[:, 2].max()
    for k in np.argsort(X[:, 2]):
        depth = (X[k, 2] - zmin) / max(zmax - zmin, 1e-6)
        ax.add_patch(plt.Circle((X[k, 0], X[k, 1]), R.get(el[k], .4) * (.85 + .3 * depth),
                                facecolor=ELEM_COL.get(el[k], '#999'), edgecolor='#2e2e2e', lw=.5, zorder=2 + depth))
    nW = 0
    for k, i in enumerate(I):
        a = REG.atoms[i]; txt = None
        if i == 526:
            txt = 'Thr35'
        elif i == 241:
            txt = 'Ser17'
        elif a['residue'] == 'GDP' and a['atom'] in ('O1A', 'O2A') and dmg[k] <= CUT:
            txt = 'α-O'
        elif a['residue'] == 'GDP' and a['atom'] in ('O1B', 'O2B', 'O3B') and dmg[k] <= CUT:
            txt = 'β-O'
        elif a['residue'] == 'TIP3' and a['atom'] == 'OH2' and dmg[k] <= CUT:
            nW += 1; txt = f'W{nW}'
        elif a['residue'] == 'GDP' and a['atom'] == 'PA':
            txt = 'Pα'
        elif a['residue'] == 'GDP' and a['atom'] == 'PB':
            txt = 'Pβ'
        if txt:
            v = X[k, :2]; nv = np.linalg.norm(v)
            off = v / nv * .8 if nv > .1 else np.array([0, .8])
            ax.text(*(v + off), txt, fontsize=6.8, color=INK, ha='center', va='center', zorder=10, path_effects=HALO,
                    fontweight='bold' if txt in ('Thr35', 'α-O') else 'normal')
    ax.text(0, 0, 'Mg', fontsize=6.3, ha='center', va='center', color='white', fontweight='bold', zorder=11)
    thr = np.linalg.norm(rel[np.flatnonzero(idx == 526)[0]]) if 526 in idx else np.nan
    ax.set_title(title, loc='left', fontweight='bold', fontsize=7.8)
    near = np.linalg.norm(X0, axis=1) <= 5.5
    cx, cy = X[near, 0].mean(), X[near, 1].mean()
    lim = 5.6
    ax.set_xlim(cx - lim, cx + lim); ax.set_ylim(cy - lim, cy + lim); ax.set_aspect('equal'); ax.set_axis_off()
    for t_ in ax.texts:
        t_.set_clip_on(True)
    if 526 in I:
        k = int(np.flatnonzero(I == 526)[0]); v = X[k, :2]
        if abs(v[0] - cx) > lim or abs(v[1] - cy) > lim:
            dvec = (v - [cx, cy]) / np.linalg.norm(v - [cx, cy])
            tip = np.array([cx, cy]) + dvec * lim * .93
            ax.annotate(f'Thr35 OG1\n{thr:.1f} Å away', xy=tip, xytext=tip - dvec * 1.6, fontsize=6.6, ha='center',
                        fontweight='bold', color=INK, arrowprops=dict(arrowstyle='->', color=INK2, lw=.8), zorder=12)
    ax.text(.02, .02, f'{nW} first-shell waters · Mg–Thr35 OG1 {thr:.1f} Å', transform=ax.transAxes, fontsize=6.8, color=INK2)
    return I, X


def write_pdb(path, idx, rel, title):
    sel = pocket_selection(idx, rel)
    lines = [f'REMARK   {title.replace("α", "alpha").replace("β", "beta")}', 'REMARK   coordinates in A, Mg at origin (minimum image); pocket subset only']
    for n, k in enumerate(sel, 1):
        a = REG.atoms[idx[k]]; x, y, z = rel[k]
        el = 'MG' if idx[k] == MG else a['element']
        lines.append('HETATM%5d %-4s %-4s%1s%4s    %8.3f%8.3f%8.3f  1.00  0.00          %2s' %
                     (n, a['atom'][:4], a['residue'][:4], 'A', a['resid'][-4:], x, y, z, el))
    lines.append('END')
    path.write_text('\n'.join(lines) + '\n')


def pocket_rel(fn):
    idx, rel = frame_atoms(fn)
    return rel[pocket_selection(idx, rel)]


def last_frame(run):
    return sorted(glob.glob(str(PILOT / 'runs' / run / 'frames' / '*.npz')))[-1]


def fig2():
    (HERE / 'pdb').mkdir(exist_ok=True)
    panels = [
        ('a  Start (learned_0)', sorted(glob.glob(str(PILOT / 'runs/PG_learned_0_s1/frames/*.npz')))[0], 'start_learned_0'),
        ('b  Protein-only push (P): end', last_frame('P_learned_0_s1'), 'P_learned_0_s1_end'),
        ('c  PG: 1 ns after bias removal', last_frame('PG_learned_0_s1'), 'PG_learned_0_s1_end'),
        ('d  Reference GDP·Mg MD (4OBE)', sorted(glob.glob(str(PILOT.parent / 'reference_long_20261003_01/controls/4OBE_rep1/frames/*.npz')))[-1], 'reference_4OBE_rep1_1ns'),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 6.6))
    global VIEW
    VIEW = view_matrix(pocket_rel(panels[3][1]))
    for ax, (ti, fn, tag) in zip(axs.ravel(), panels):
        idx, rel = frame_atoms(fn)
        draw_pocket(ax, idx, rel, ti)
        write_pdb(HERE / 'pdb' / f'{tag}.pdb', idx, rel, ti)
    leg = [Line2D([], [], marker='o', ls='', color=ELEM_COL[e], mec='#3a3a3a', mew=.4, ms=5, label=l)
           for e, l in [('MG', 'Mg²⁺'), ('O', 'O'), ('P', 'P'), ('C', 'C'), ('H', 'H')]]
    leg.append(Line2D([], [], color=C['green'], ls=(0, (2, 1.5)), lw=1.2, label='Mg–O ≤ 2.6 Å'))
    fig.legend(handles=leg, loc='lower center', ncol=6, bbox_to_anchor=(.5, -.01), fontsize=7)
    fig.subplots_adjust(wspace=.02, hspace=.08, left=0, right=1, top=.96, bottom=.06)
    save(fig, 'Fig2_Mg_site_snapshots')


def figS2():
    """Same view for the final frame of every run that formed the shell, and of the failures (one per arm)."""
    runs = ['PG_learned_0_s1', 'PG_learned_0_s2', 'PG_learned_1_s1', 'PG_endpoint_100ns_s1', 'EW_learned_0_s2',
            'B0_learned_0_s2', 'P_learned_0_s2', 'EW_learned_1_s1']
    fig, axs = plt.subplots(2, 4, figsize=(9.6, 5.2))
    for ax, (k, n) in zip(axs.ravel(), enumerate(runs)):
        idx, rel = frame_atoms(last_frame(n))
        draw_pocket(ax, idx, rel, f'{"abcdefgh"[k]}  {label(n)}')
        write_pdb(HERE / 'pdb' / f'{n}_end.pdb', idx, rel, label(n) + ' final frame')
    fig.subplots_adjust(wspace=.02, hspace=.1, left=0, right=1, top=.92, bottom=0)
    fig.suptitle('Final Mg site of each run (top: shell formed; bottom: failures)', y=.995, fontsize=9)
    save(fig, 'FigS2_final_Mg_sites_all')


# ---------------------------------------------------------------- Fig 3: distance distributions vs reference
def fig3():
    ok = ['PG_learned_0_s1', 'PG_learned_0_s2', 'PG_learned_1_s1', 'PG_endpoint_100ns_s1', 'EW_learned_0_s2']
    fail = ['B0_learned_0_s1', 'B0_learned_0_s2', 'P_learned_0_s1', 'P_learned_0_s2']
    refs = sorted(p.stem for p in CACHE.glob('REF_*.npz'))

    def pool(names, key, last_ps=500):
        out = []
        for n in names:
            d = load(n); m = d['time_ps'] >= d['time_ps'].max() - last_ps
            if key == 'water':
                out.append(d['water_nearest6'][m, :4].ravel())
            else:
                out.append(d[key][m])
        return np.concatenate(out)
    groups = [('Reference MD\n(4OBE, 6MBT)', refs, MUTED), ('Shell repaired\n(PG ×4, EW ×1)', ok, C['blue']),
              ('Not repaired\n(B0 ×2, P ×2)', fail, C['orange'])]
    keys = [('water', 'Four nearest water O'), ('ser17', 'Ser17 OG'), ('beta', 'GDP β-phosphate O'),
            ('alpha', 'GDP α-phosphate O'), ('thr35', 'Thr35 OG1')]
    fig, axs = plt.subplots(1, 5, figsize=(7.4, 2.7), sharey=False)
    rng = np.random.default_rng(1)
    for ax, (k, ti) in zip(axs, keys):
        for g, (gl, names, col) in enumerate(groups):
            v = pool(names, k); v = v[np.isfinite(v)]
            vp = ax.violinplot(v, positions=[g], widths=.8, showextrema=False)
            for b in vp['bodies']:
                b.set_facecolor(col); b.set_alpha(.35); b.set_edgecolor('none')
            ax.plot([g - .18, g + .18], [np.median(v)] * 2, color=INK, lw=1.2)
            ax.text(g, np.median(v), f' {np.median(v):.2f}', fontsize=5.8, color=INK2, va='bottom', ha='left')
        ax.axhline(CUT, color=INK2, lw=.6, ls=(0, (3, 2)))
        ax.set_xticks(range(3)); ax.set_xticklabels(['Ref', 'Repaired', 'Not'], fontsize=6.5)
        ax.set_title(ti, fontsize=7.5); ax.grid(axis='y', color=GRID, lw=.5); ax.set_axisbelow(True)
        ax.set_ylim(1.6, 6.5 if k != 'thr35' else 10)
    axs[0].set_ylabel('Mg–O distance (Å), last 500 ps')
    fig.legend(handles=[Patch(color=c, alpha=.5, label=l.replace('\n', ' ')) for l, _, c in groups], loc='upper center',
               ncol=3, bbox_to_anchor=(.5, 1.07), fontsize=7)
    fig.text(.5, -.04, 'Dashed line: 2.6 Å first-shell cutoff. Reference: 6 × 1 ns MD of 4OBE / 6MBT-based GDP·Mg models '
             '(every 10 ps). Pilot runs: final 500 ps (bias off).', ha='center', fontsize=6.3, color=INK2)
    fig.tight_layout()
    save(fig, 'Fig3_Mg_distances_vs_reference')


# ---------------------------------------------------------------- Fig 4: water residence raster
def fig4():
    runs = ['PG_learned_0_s1', 'PG_learned_0_s2', 'PG_learned_1_s1', 'PG_endpoint_100ns_s1', 'EW_learned_0_s2', 'P_learned_0_s1']
    wres = json.loads((CACHE / 'water_residues.json').read_text())
    fig, axs = plt.subplots(len(runs), 1, figsize=(7.2, 6.4), sharex=True, gridspec_kw={'hspace': .55})
    for ax, n in zip(axs, runs):
        d = load(n); t = d['time_ps']
        ids = sorted({w for f in d['water_ids'] for w in f}, key=lambda w: -sum(w in f for f in d['water_ids']))
        shade_driven(ax)
        for y, w in enumerate(ids):
            occ = np.array([w in f for f in d['water_ids']])
            dt = np.median(np.diff(t))
            starts = t[occ]
            ax.barh(y, np.full(len(starts), dt), left=starts, height=.7, color=C['blue'] if y < 4 else C['yellow'], lw=0)
        ax.set_yticks(range(len(ids))); ax.set_yticklabels([wres[str(w)].replace('SOLV:', 'W').replace('WATA:', 'WA').replace('WATB:', 'WB') for w in ids], fontsize=5.5)
        ax.invert_yaxis(); ax.set_xlim(0, 1220)
        off = d['phase_off'] > 0
        frac4 = np.mean(d['nw'][off] == 4)
        ax.set_title(f'{label(n)}  —  4 waters in {100 * frac4:.0f}% of bias-off frames; '
                     f'{len(ids)} distinct waters ever in the shell', loc='left', fontsize=7.5)
        ax.tick_params(axis='y', length=0)
    axs[-1].set_xlabel('Time (ps)  (grey = biased phase)')
    fig.legend(handles=[Patch(color=C['blue'], label='4 most-resident waters'), Patch(color=C['yellow'], label='other waters (transient)')],
               loc='upper center', ncol=2, bbox_to_anchor=(.5, .95), fontsize=7)
    fig.suptitle('Identity of first-shell waters (Mg–O ≤ 2.6 Å) over time', y=.985, fontsize=9)
    save(fig, 'Fig4_first_shell_water_identity')


# ---------------------------------------------------------------- Fig 5: outcome matrix
def fig5():
    cols = ['Thr35 OG1\nnot bound', 'α-phosphate O\nnot bound', 'β-phosphate O\nbound', 'Ser17 OG\nbound',
            'exactly\n4 waters', 'local shell\ngate', 'full gate\n(+ GDP pose)']
    M = []
    for n in RUNS:
        d = load(n); off = d['phase_off'] > 0
        rec = [r for r in records(n) if r['phase'] == 'off']
        M.append([np.mean(~(d['thr35'][off] <= CUT)), np.mean(~(d['alpha'][off] <= CUT)), np.mean(d['beta'][off] <= CUT),
                  np.mean(d['ser17'][off] <= CUT), np.mean(d['nw'][off] == 4), EVAL[n]['off_local_fraction'], EVAL[n]['off_full_fraction']])
    M = np.array(M)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('seq', ['#f4f3f0', '#cfe0f6', '#7fb0ea', '#2a78d6', '#11407a'])
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=6.5, color='white' if M[i, j] > .6 else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=6.5)
    ax.set_yticks(range(len(RUNS))); ax.set_yticklabels([label(n) for n in RUNS], fontsize=7)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for b in [1.5, 3.5, 7.5]:
        ax.axhline(b, color='white', lw=2.5)
    ax.axvline(4.5, color='white', lw=2.5)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(RUNS)), minor=True)
    ax.grid(which='minor', color='white', lw=1); ax.tick_params(which='minor', length=0)
    ax.set_title('Fraction of bias-off frames meeting each criterion (cutoff 2.6 Å; persistence threshold 0.80)',
                 fontsize=8, pad=34, loc='left')
    save(fig, 'Fig5_outcome_matrix')


# ---------------------------------------------------------------- Fig S3: why the full gate fails (GDP pose)
def figS3():
    runs = ['PG_learned_0_s1', 'PG_learned_0_s2', 'PG_learned_1_s1', 'PG_endpoint_100ns_s1', 'EW_learned_0_s2']
    cols = [C['blue'], C['orange'], C['aqua'], C['violet'], C['magenta']]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for n, c in zip(runs, cols):
        rec = records(n); t = np.array([r['time_ps'] for r in rec])
        for ax, k in zip(axs, ['GDP_RMSD_A', 'Mg_displacement_A']):
            y = np.array([r['metrics'][k] for r in rec])
            w = 10; ys = np.convolve(y, np.ones(w) / w, mode='valid')
            ax.plot(t[w // 2: w // 2 + len(ys)], ys, color=c, lw=1.1, label=label(n))
    for ax, k, ti in zip(axs, ['GDP_RMSD_A', 'Mg_displacement_A'], ['GDP pose RMSD to reference (Å)', 'Mg displacement from reference (Å)']):
        shade_driven(ax)
        ax.axhline(GATE['upper_bounds'][k], color=INK, lw=.8, ls=(0, (3, 2)))
        ax.text(1215, GATE['upper_bounds'][k] + .02, f'gate bound {GATE["upper_bounds"][k]:.2f}', ha='right', va='bottom', fontsize=6.3, color=INK2)
        ax.set_title(ti, loc='left', fontsize=8); ax.set_xlabel('Time (ps)'); ax.set_xlim(0, 1220)
        ax.grid(axis='y', color=GRID, lw=.5); ax.set_axisbelow(True)
    fig.tight_layout()
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(.5, -.13), fontsize=6.8)
    save(fig, 'FigS3_full_gate_GDP_pose')


# ---------------------------------------------------------------- Fig 6: memory ablation
def fig6():
    mem = PILOT.parent / 'memory_ablation_20261005_01'
    d = {}
    for f in glob.glob(str(mem / 'runs' / '*.json')):
        r = json.loads(Path(f).read_text())
        if r['seed'] < 12:
            d[(r['expert'], r['arch'], r['seed'])] = r
    archs = [('tf_full', 'Transformer, full history', C['blue']), ('tf_masked', 'Transformer, history masked', C['aqua']),
             ('mlp', 'MLP (no history)', C['orange'])]
    experts = [('markov', 'Expert uses current state only'), ('escalate', 'Expert needs episode history')]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, metric, yl in [(axs[0], 'success', 'Success rate (60 eval episodes)'), (axs[1], 'amp_rmse', 'Amplitude imitation RMSE')]:
        for e, (ek, el) in enumerate(experts):
            for a, (ak, al, col) in enumerate(archs):
                x0 = e * 4 + a
                v = np.array([d[(ek, ak, s)][metric] for s in range(12)])
                ax.scatter(x0 + np.random.default_rng(a).uniform(-.18, .18, len(v)), v, s=9, color=col, alpha=.55, lw=0)
                b = np.random.default_rng(20261005).choice(v, (10000, len(v))).mean(1)
                ax.errorbar(x0 + .32, v.mean(), yerr=[[v.mean() - np.quantile(b, .025)], [np.quantile(b, .975) - v.mean()]],
                            fmt='o', ms=4, color=col, mec='white', mew=.6, elinewidth=1.2, capsize=0)
            ax.text(e * 4 + 1, -0.13, el, transform=ax.get_xaxis_transform(), ha='center', fontsize=6.8, color=INK2)
        ax.set_xticks([]); ax.set_xlim(-.6, 7); ax.set_ylabel(yl); ax.grid(axis='y', color=GRID, lw=.5); ax.set_axisbelow(True)
        ax.spines['bottom'].set_visible(False)
    axs[0].set_title('a  Task success: no gain from history', loc='left', fontweight='bold')
    axs[1].set_title('b  Imitation: history is used', loc='left', fontweight='bold')
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=c, label=l) for _, l, c in archs], loc='upper center', ncol=3,
               bbox_to_anchor=(.5, 1.06), fontsize=7)
    fig.text(.5, -.08, 'Dots: 12 training seeds; marker and bar: mean and bootstrap 95% CI. Same network for full and masked Transformer.',
             ha='center', fontsize=6.3, color=INK2)
    fig.tight_layout()
    save(fig, 'Fig6_memory_ablation')


if __name__ == '__main__':
    todo = sys.argv[1:] or ['fig1', 'figS1', 'fig2', 'figS2', 'fig3', 'fig4', 'fig5', 'figS3', 'fig6']
    for f in todo:
        globals()[f]()
