"""Compose the PyMOL renderings (figures/pymol/*.png) into Figure 6, Figure S17 and Figure S21.

Labels are drawn here, not by PyMOL, at the caption font size (9.5 pt) with a white halo, placed radially away from the
Mg ion from the projected atom positions saved by pymol_render.py, and nudged apart so that none overlap. Each figure
shows one run per state (the best run of its arm); per-panel facts are measured from the rendered PDB files.
"""
import json
from pathlib import Path
import numpy as np
import figstyle
figstyle.apply()
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PNG, PDB, OUT = HERE / 'figures/pymol', HERE / 'pdb_states', HERE / 'figures'
INK, INK2 = '#111827', '#374151'
FS = 9.5
TITLE_FS = 8.0         # panel titles (a, b, ...): smaller than the labels, per author request 22 Nov 2026
HALO = [pe.withStroke(linewidth=3.0, foreground='white')]


def facts(name):
    xyz, info = [], []
    for l in (PDB / f'{name}.pdb').read_text().splitlines():
        if l.startswith(('ATOM', 'HETATM')):
            info.append((l[12:16].strip(), l[21], l[22:26].strip()))
            xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    xyz = np.array(xyz)
    mg = xyz[[i for i, a in enumerate(info) if a[1] == 'M'][0]]
    d = np.linalg.norm(xyz - mg, axis=1)
    waters = sum(1 for i, a in enumerate(info) if a[1] == 'W' and a[0] in ('OH2', 'O') and d[i] <= 2.6)
    thr = min(d[i] for i, a in enumerate(info) if a[1] == 'A' and a[2] == '35' and a[0] == 'OG1')
    pi = [d[i] for i, a in enumerate(info) if a[1] == 'P' and a[0] == 'P']
    return waters, thr, (pi[0] if pi else None)


def crop_box(names, thr=0.985, pad=14):
    boxes = []
    for n in names:
        im = plt.imread(PNG / f'{n}.png')[..., :3]
        ys, xs = np.where(im.min(axis=2) < thr)
        boxes.append((ys.min(), ys.max(), xs.min(), xs.max()))
    b = np.array(boxes)
    return max(0, b[:, 0].min() - pad), b[:, 1].max() + pad, max(0, b[:, 2].min() - pad), b[:, 3].max() + pad


def place_labels(ax, pix, box, scale):
    """Label each atom radially away from Mg; push overlapping labels apart; leader line when moved far."""
    y0, y1, x0, x1 = box
    mg = np.array(pix.get('Mg', [(x0 + x1) / 2, (y0 + y1) / 2])) - [x0, y0]
    items = []
    for lab in ('Thr35', 'Ser17', 'Asp57', 'Pi', 'GDP'):
        if lab not in pix:
            continue
        p = np.array(pix[lab]) - [x0, y0]
        if not (0 <= p[0] <= x1 - x0 and 0 <= p[1] <= y1 - y0):
            continue
        v = p - mg; n = np.linalg.norm(v); v = v / n if n > 1 else np.array([0, -1.0])
        items.append([lab, p, p + v * (115 if lab in ('GDP', 'Pi') else 95) * scale])
    pos = {it[0]: it for it in items}
    if 'Thr35' in pos and 'Pi' in pos and np.linalg.norm(pos['Thr35'][1] - pos['Pi'][1]) < 260 * scale:
        t = pos['Thr35']                                             # Pi above Thr35: put the Thr35 label to its right
        side = 1.0 if t[1][0] >= pos['Pi'][1][0] else -1.0
        t[2] = t[1] + np.array([side * 165, -75]) * scale
    for _ in range(120):                                              # simple repulsion between label centres
        moved = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                d = items[i][2] - items[j][2]
                if abs(d[0]) < 150 * scale and abs(d[1]) < 55 * scale:
                    step = (d / (np.linalg.norm(d) + 1e-6)) * 8 * scale
                    items[i][2] += step; items[j][2] -= step; moved = True
            for j in range(len(items)):                              # keep labels off the other labelled atoms
                if j != i:
                    d = items[i][2] - items[j][1]
                    if abs(d[0]) < 110 * scale and abs(d[1]) < 45 * scale:
                        items[i][2] += (d / (np.linalg.norm(d) + 1e-6)) * 8 * scale; moved = True
        if not moved:
            break
    for lab, p, q in items:
        q = np.clip(q, [60 * scale, 25 * scale], [x1 - x0 - 60 * scale, y1 - y0 - 25 * scale])
        if np.linalg.norm(q - p) > 40 * scale:
            ax.plot([p[0], q[0]], [p[1], q[1]], color=INK2, lw=0.8, zorder=4)
        ax.text(q[0], q[1], lab, fontsize=FS, fontweight='bold', color=INK, ha='center', va='center',
                path_effects=HALO, zorder=5)


def panel(ax, name, title, box):
    y0, y1, x0, x1 = box
    ax.imshow(plt.imread(PNG / f'{name}.png')[y0:y1, x0:x1]); ax.set_axis_off()
    t = ax.set_title(title, loc='left')
    t.get_fontproperties().set_size(TITLE_FS)      # 22 Nov: panel titles deliberately below figstyle's 9 pt floor
    pix = json.loads((PNG / f'{name}_labels.json').read_text())
    place_labels(ax, pix, box, (x1 - x0) / 1400)
    w, thr, pi = facts(name)
    txt = f'{w} waters · Thr35 {thr:.1f} Å' + (f' · Pi {pi:.1f} Å' if pi and pi < 20 else '')
    ax.text(0.0, -0.015, txt, transform=ax.transAxes, color=INK2, fontsize=FS, va='top')


KEY = [Patch(color='#8cbcd9', label='Ras'), Patch(color='#f29e7a', label='switch I'), Patch(color='#f7d68c', label='switch II'),
       Line2D([], [], color='#009494', lw=3, label='GDP'), Line2D([], [], color='#e05c1a', lw=3, label='Pi'),
       Line2D([], [], marker='o', ls='', color='#1aad4d', ms=8, label='Mg²⁺'),
       Line2D([], [], color='#e34948', lw=3, label='first-shell water'),
       Line2D([], [], color='#808791', lw=3, label='Ser17, Thr35, Asp57'),
       Line2D([], [], color='#1a8c40', lw=2, ls=(0, (1.5, 1)), label='Mg–O ≤ 2.6 Å')]


def grid(names_titles, outname, ncol=2):
    """Explicit inch layout (title, image, facts per row; legend below), so tight_layout cannot move anything."""
    n = len(names_titles); nrow = (n + ncol - 1) // ncol
    box = crop_box([nm for nm, _ in names_titles])
    W, gap, t_in, f_in, leg_in = figstyle.WIDTH_IN, 0.1, 0.3, 0.32, 0.78
    pw = (W - gap * (ncol - 1)) / ncol
    ih = pw * (box[1] - box[0]) / (box[3] - box[2])
    row = t_in + ih + f_in
    H = nrow * row + leg_in
    fig = plt.figure(figsize=(W, H))
    for k, (nm, ti) in enumerate(names_titles):
        r, c = divmod(k, ncol)
        bottom = H - (r * row + t_in + ih)
        ax = fig.add_axes([c * (pw + gap) / W, bottom / H, pw / W, ih / H])
        panel(ax, nm, ti, box)
    fig.legend(handles=KEY, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.02), frameon=False,
               handlelength=1.6, columnspacing=1.4, fontsize=FS)
    fig.savefig(OUT / f'{outname}.png'); plt.close(fig); print('wrote', outname)


def best_policy_episode():
    """Learned-policy episode with saved coordinates and the highest bias-off full-gate fraction (then local gate)."""
    best = None
    run = ROOT / 'reproducibility/runs/mgcv3_pi13_20261013_01'
    dagger_done = len(list((run / 'eval_dagger').glob('eval_s*.json'))) >= 8      # unreported policies are not shown
    for sub, tag in ((('eval_dagger', 'DAgger'),) if dagger_done else ()) + (('eval', 'BC'),):
        for f in sorted((run / sub).glob('eval_s*.json')):
            e = json.loads(f.read_text())
            name = f'{tag}_s{e["seed"]}'
            if e.get('reached') and (PNG / f'{name}_biasoff.png').exists():
                key = (e.get('off_full_fraction', 0), e.get('off_local_fraction', 0))
                if best is None or key > best[0]:
                    best = (key, name)
    return best[1] if best else None


if __name__ == '__main__':
    grid([('start_learned_0', 'a  Start'), ('P_learned_0_s1', 'b  Protein-only drive (P)'),
          ('PG_learned_0_s1', 'c  Protein push + GDP release (PG)'), ('ref_4OBE', 'd  Reference GDP·Mg')], 'Figure_6')
    grid([('B0_learned_0_s2', 'a  No shell control (B0)'), ('P_learned_0_s1', 'b  Protein-only drive (P)'),
          ('PG_learned_0_s1', 'c  Protein push + GDP release (PG)'), ('EW_learned_0_s2', 'd  Direct shell control (EW)')], 'Figure_S17')
    b = best_policy_episode()
    print('learned-policy episode shown:', b)
    if b:
        grid([(f'{b}_episode', 'a  End of the learned-policy episode (bias on)'), (f'{b}_biasoff', 'b  Same trajectory after 1 ns without bias')], 'Figure_S21')
    else:
        print('Figure_S21 skipped: no learned-policy episode with saved coordinates yet')
    # 28 Oct: main-text figure of the learned policy (start -> end of episode -> 1 ns without bias -> reference)
    if b:
        grid([('reactant', 'a  Start: GDP·Mg with Pi bound'), (f'{b}_episode', 'b  Learned policy, end of episode'),
              (f'{b}_biasoff', 'c  After 1 ns without bias'), ('ref_4OBE', 'd  Reference GDP·Mg (no Pi)')], 'Figure_policy_site')
    # 28 Oct: main-text figure of the two-CV outcome (start -> two-CV policy endpoint -> 100 ns later -> reference)
    grid([('reactant', 'a  Start: GDP·Mg with Pi bound'), ('start_learned_0', 'b  Two-CV policy, end of episode'),
          ('endpoint_100ns', 'c  Same structure after 100 ns'), ('ref_4OBE', 'd  Reference GDP·Mg (no Pi)')], 'Figure_twocv_site')
