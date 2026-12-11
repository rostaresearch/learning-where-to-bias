"""Story figures of the 28 Oct rewrite (1 Nov 2026).

Figure_context.png  Ras GTPase cycle (horizontal) above a schematic free-energy profile.
Figure_site.png     GDP·Pi active site of the starting model. Contacts are measured in src/step3_input.pdb
                    (Mg ligands within 2.6 Å; protein N/O within 3.3 Å of a GDP or Pi oxygen).
Figure_method.png   control loop (a) and the contents of one token with the training routes (b).
Figure_masks.png    what each decision can attend to: causal Transformer versus MLP.
Figure_timescales.png  time scales of the simulations and of the experiment on one log axis.
Figure_events.png   order of events in the eight learned-policy test episodes (inputs/policy_event_times.json,
                    taken from the per-action records of reproducibility/runs/mgcv3_pi13_20261013_01/eval).
Every number drawn here is measured from the run records or stated in the manuscript with a citation.
"""
import json
import warnings
from pathlib import Path
import numpy as np
import figstyle
figstyle.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
from scipy.interpolate import PchipInterpolator

warnings.filterwarnings('ignore', message='This figure includes Axes')
HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'
INK, INK2, MUTED = '#1f2937', '#4b5563', '#9ca3af'
BLUE, ORANGE, GREEN, VIOLET, RED, GOLD = '#2a78d6', '#d95926', '#1b8f4a', '#6d5bd0', '#c0392b', '#c98a00'
FILL, O_FC, P_FC, W_FC, AA_FC = '#f3f6fa', '#f6d5d0', '#fbe3c4', '#cfe2f7', '#efeafd'
W = figstyle.WIDTH_IN


def box(ax, x, y, w, h, text, ec=BLUE, fc=FILL, bold=False, size=9, color=INK, lw=1.1, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.08', fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, color=color,
            fontweight='bold' if bold else 'normal', linespacing=1.2)


def tag(ax, x, y, text, ec=VIOLET, fc=AA_FC):
    """Residue label centred at (x, y), sized to its text."""
    w = 0.2 * len(text) + 0.35
    box(ax, x - w / 2, y - 0.27, w, 0.54, text, ec=ec, fc=fc)


def arrow(ax, p, q, color=INK2, lw=1.2, rad=0.0, ls='-', style='-|>'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, color=color, lw=lw, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=1, shrinkB=1))


def letter(fig, x, y, s):
    fig.text(x, y, s, fontweight='bold', fontsize=11, va='top')


def atom(ax, x, y, label, fc, r=0.2, size=9, bold=False):
    ax.add_patch(Circle((x, y), r, fc=fc, ec='#3a3a3a', lw=0.6, zorder=3))
    if label:
        ax.text(x, y, label, ha='center', va='center', fontsize=size, color=INK, zorder=4,
                fontweight='bold' if bold else 'normal')


def bond(ax, p, q, **k):
    ax.plot([p[0], q[0]], [p[1], q[1]], zorder=1, **({'color': INK, 'lw': 1.2} | k))


# ------------------------------------------------------------------ Figures 1 and 2: biological context
# light palette of the active-site sketch: (fill, edge, text)
PAL = {'P': ('#fdebd3', '#d69a4c', '#7a4a10'), 'O': ('#fdeeee', '#d9776b', INK), 'Mg': ('#dff3ea', '#2f9e6e', '#14532d'),
       'W': ('#e3eefb', '#4a86c8', '#1e3a8a'), 'Ras': ('#eeecfb', '#8f86d6', '#3d3399'),
       'GAP': ('#fbecef', '#c76a86', '#8a2346'), 'G': ('#f1efe9', '#a8a29e', INK)}


def soft_box(ax, x, y, w, h, title, sub=None, kind='Ras', hot=False):
    fc, ec, tc = PAL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.12', fc=fc, ec=ec,
                                lw=1.6 if hot else 1.0))
    if sub is None:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=9, color=tc, fontweight='bold')
        return
    ax.text(x + w / 2, y + h - 0.12, title, ha='center', va='top', fontsize=9, color=tc, fontweight='bold', linespacing=1.05)
    ax.text(x + w / 2, y + 0.1, sub, ha='center', va='bottom', fontsize=9, color=tc, linespacing=1.05)


def cycle(ax):
    """Ras GTPase cycle drawn left to right; transitions arc over the states, GAP release returns below."""
    ax.set_xlim(0, 12.7); ax.set_ylim(-0.75, 2.8); ax.axis('off')
    st = [('Ras·GDP', 'off; Thr35\naway from Mg²⁺', 'G'), ('Ras·GTP', 'on; Thr35, Gly60\ngrip γ-phosphate', 'W'),
          ('Ras·GAP·GTP', 'Arg finger and\nGln61 in place', 'W'), ('Ras·GAP·\nGDP·Pi', 'Pi still\nbinds Mg²⁺', 'P'),
          ('Ras·GAP·\nGDP + Pi', 'Pi released;\nshell rebuilt', 'GAP')]
    steps = ['GEF: GDP → GTP', 'GAP binds', 'P–O bond\ncleaved', 'Pi release\n(this work)']
    w, h, y0, slot = 2.3, 1.25, 0.35, 12.7 / 5
    xs = [k * slot + (slot - w) / 2 for k in range(5)]
    for x, (t, s, kind) in zip(xs, st):
        soft_box(ax, x, y0, w, h, t, s, kind=kind, hot=kind == 'GAP')
    for k, s in enumerate(steps):
        hot = k == 3
        c = RED if hot else INK2
        p, q = (xs[k] + w * 0.62, y0 + h + 0.05), (xs[k + 1] + w * 0.38, y0 + h + 0.05)
        arrow(ax, p, q, color=c, lw=1.5 if hot else 1.0, rad=-0.45)
        ax.text((p[0] + q[0]) / 2, y0 + h + 0.5, s, ha='center', va='bottom', fontsize=9, color=c,
                fontweight='bold' if hot else 'normal', linespacing=1.05)
    yb = y0 - 0.45
    ax.plot([xs[4] + w / 2, xs[4] + w / 2, xs[0] + w / 2], [y0 - 0.03, yb, yb], color=INK2, lw=1.0)
    arrow(ax, (xs[0] + w / 2, yb), (xs[0] + w / 2, y0 - 0.03))
    ax.text(slot * 2.5, yb - 0.08, 'GAP leaves; Ras returns to the off state', ha='center', va='top', fontsize=9,
            color=INK2)


def profile(ax):
    """Schematic free energy of the GAP-catalysed reaction (not to scale), styled after the sample sketch."""
    pts = [(0, 0.38), (1, 0.80), (2, 0.24), (3, 0.90), (4, 0.04)]
    xs, ys = zip(*pts)
    x = np.linspace(0, 4, 400)
    ax.plot(x, PchipInterpolator(xs, ys)(x), color=VIOLET, lw=1.8, label='with GAP')
    x0 = np.linspace(0, 2, 200)
    ax.plot(x0, PchipInterpolator([0, 1, 2], [0.38, 1.22, 0.24])(x0), color=MUTED, lw=1.2, ls=(0, (4, 3)),
            label='without GAP (hydrolysis much slower)')
    for (a, b), lab in zip(pts, ['Ras·GAP·GTP', 'hydrolysis TS', 'GDP·Pi', 'release TS', 'GDP + free Pi']):
        ax.plot(a, b, 'o', color=VIOLET, ms=5, zorder=3)
        ax.plot([a, a], [-0.08, b], color=MUTED, lw=0.6, ls=(0, (1, 2)), zorder=0)
        ax.text(a, -0.12, lab, ha='center', va='top', fontsize=9, color=INK2)
    ax.plot([2, 2, 4, 4], [1.1, 1.16, 1.16, 1.1], color=RED, lw=1.1)
    ax.text(3, 1.2, 'simulated here', ha='center', va='bottom', fontsize=9, color=RED, fontweight='bold')
    ax.annotate('', xy=(-0.35, 1.45), xytext=(-0.35, -0.08), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.0))
    ax.text(-0.48, 0.68, 'Free energy (schematic)', rotation=90, ha='center', va='center', fontsize=9, color=INK2)
    ax.set_xlim(-0.6, 4.5); ax.set_ylim(-0.35, 1.72); ax.axis('off')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 0.0), frameon=False, ncol=2, handlelength=2.2, columnspacing=1.5)   # 24 Nov 2026: legend below


def site(ax):
    """GDP·Pi active site of the starting model; every contact measured in src/step3_input.pdb."""
    ax.set_xlim(0, 14.6); ax.set_ylim(-2.25, 6.15); ax.set_aspect('equal'); ax.axis('off')
    bondc = '#57534e'

    def node(p, kind, label='', r=0.22, bold=False):
        fc, ec, tc = PAL[kind]
        ax.add_patch(Circle(p, r, fc=fc, ec=ec, lw=1.0, zorder=3))
        if label:
            ax.text(*p, label, ha='center', va='center', fontsize=9, color=tc, zorder=4, fontweight='bold' if bold else 'normal')

    def res(x, y, text, kind='Ras'):
        fc, ec, tc = PAL[kind]
        w = 0.2 * len(text) + 0.45
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.3), w, 0.6, boxstyle='round,pad=0.0,rounding_size=0.12',
                                    fc=fc, ec=ec, lw=1.0, zorder=3))
        ax.text(x, y, text, ha='center', va='center', fontsize=9, color=tc, zorder=4)
        return w / 2

    soft_box(ax, 0.05, 3.1, 1.95, 0.7, 'Guanosine', kind='G')
    o5, pa, o3a, pb, o3b, pp = (2.6, 3.45), (3.45, 3.45), (4.75, 3.45), (6.0, 3.45), (7.25, 3.45), (9.45, 3.45)
    o1a, o2a, o1b, o2b = (3.45, 4.55), (3.45, 2.35), (6.0, 4.6), (6.0, 2.3)
    o1, o2, o3, o4 = (10.5, 2.95), (9.45, 2.3), (9.45, 4.6), (10.5, 3.95)
    mg = (7.7, 1.15)
    for p, q in ((o5, pa), (pa, o3a), (o3a, pb), (pb, o3b), (pa, o1a), (pa, o2a), (pb, o1b), (pb, o2b),
                 (pp, o1), (pp, o2), (pp, o3), (pp, o4), ((2.0, 3.45), o5)):
        bond(ax, p, q, color=bondc, lw=1.3)
    ax.plot([o3b[0] + 0.22, pp[0] - 0.34], [3.45, 3.45], color=RED, lw=1.1, ls=(0, (1.5, 1.5)), zorder=1)
    # 24 Nov 2026: no distance values in the scheme (the cleaved O3B–P distance, 2.8 Å, is no longer printed)
    for p in (o5, o3a, o1a, o2a, o1b, o2b, o3b, o1, o2, o3, o4):
        node(p, 'O')
    for p, lab in ((pa, 'Pα'), (pb, 'Pβ'), (pp, 'P')):
        node(p, 'P', lab, r=0.34)
    for (x, y), lab, ha, dx, dy in ((o5, "O5′", 'center', 0, -0.45), (o3a, 'O3A', 'center', 0, -0.45),
                                     (o1a, 'O1A', 'left', 0.32, 0), (o2a, 'O2A', 'left', 0.32, 0),
                                     (o1b, 'O1B', 'right', -0.32, 0), (o2b, 'O2B', 'right', -0.32, 0),
                                     (o3b, 'O3B', 'center', 0, -0.45), (o1, 'O1H', 'left', 0.32, 0),
                                     (o2, 'O2', 'left', 0.32, 0), (o3, 'O3', 'right', -0.32, 0), (o4, 'O4H', 'left', 0.32, 0)):
        ax.text(x + dx, y + dy, lab, ha=ha, va='center', fontsize=9, color=INK2, zorder=5,
                bbox=dict(fc='white', ec='none', pad=0.3, alpha=0.9))
    ax.text(1.0, 2.55, 'GDP', ha='center', va='center', fontsize=9, color=INK2, fontweight='bold')
    ax.text(10.05, 1.55, 'Pi (H₂PO₄⁻)', ha='left', va='center', fontsize=9, color=INK2, fontweight='bold')
    # Mg first shell (≤ 2.6 Å)
    s17, t35, w1, w2 = (5.75, 0.3), (9.65, 0.3), (7.1, -0.45), (8.3, -0.45)
    for p in (o2b, o2, s17, t35, w1, w2):
        bond(ax, mg, p, color=GREEN, lw=1.4, ls=(0, (3, 2)))
    node(mg, 'Mg', 'Mg²⁺', r=0.48, bold=True)
    res(*s17, 'Ser17 OG'); res(*t35, 'Thr35 OG1')
    node(w1, 'W', 'W', r=0.27); node(w2, 'W', 'W', r=0.27)
    # protein N/O within 3.3 Å of a GDP or Pi oxygen
    dot = dict(color=MUTED, lw=0.9, ls=(0, (1, 1.5)))
    partners = [((12.95, 2.45), 'Arg789 (GAP)', [o1], 'GAP'), ((12.95, 3.45), 'Gln61', [o1, o4], 'Ras'),
                ((12.95, 4.45), 'Thr35 N, O', [o4], 'Ras'), ((10.9, 5.6), 'Gly60 N', [o3], 'Ras'),
                ((7.85, 5.6), 'Lys16 NZ', [o1b, o3], 'Ras'), ((7.25, 4.6), 'Gly13 N', [o3b], 'Ras'),
                ((4.7, 5.6), 'P-loop NH', [o1a, o1b], 'Ras')]
    for (x, y), lab, tos, kind in partners:
        hw = 0.1 * len(lab) + 0.225
        for t in tos:
            sx = x - hw if t[0] < x - hw else (x + hw if t[0] > x + hw else x)
            sy = y if sx != x else (y - 0.3 if t[1] < y else y + 0.3)
            bond(ax, (sx, sy), t, **dot)
        res(x, y, lab, kind)
    # legend in two centred rows
    from matplotlib.lines import Line2D
    dots = [Line2D([], [], ls='', marker='o', ms=8, mfc=PAL[k][0], mec=PAL[k][1], label=lab)
            for k, lab in (('P', 'P'), ('O', 'O'), ('Mg', 'Mg²⁺'), ('W', 'water'), ('Ras', 'Ras residue'), ('GAP', 'GAP residue'))]
    lines = [Line2D([], [], color=c, lw=1.4, ls=ls, label=lab) for ls, c, lab in
             (((0, (3, 2)), GREEN, 'Mg²⁺ ligand'), ((0, (1, 1.5)), MUTED, 'H-bond or salt bridge'),
              ((0, (1.5, 1.5)), RED, 'cleaved P–O bond'))]
    kw = dict(frameon=False, loc='center', handletextpad=0.4, columnspacing=1.4, labelcolor=INK2)
    ax.add_artist(ax.legend(handles=dots, ncol=6, bbox_to_anchor=(0.5, 0.13), bbox_transform=ax.transAxes, **kw))
    ax.legend(handles=lines, ncol=3, bbox_to_anchor=(0.5, 0.04), bbox_transform=ax.transAxes, handlelength=2.4, **kw)


def figure_context():
    fig = plt.figure(figsize=(W, 5.0))
    a = fig.add_axes([0.0, 0.53, 1.0, 0.45]); cycle(a)
    b = fig.add_axes([0.0, 0.0, 1.0, 0.5]); profile(b)
    letter(fig, 0.0, 0.995, 'a'); letter(fig, 0.0, 0.51, 'b')
    fig.savefig(OUT / 'Figure_context.png', bbox_inches='tight'); plt.close(fig); print('wrote Figure_context')


def figure_site():
    fig = plt.figure(figsize=(W, 3.8))
    site(fig.add_axes([0.0, 0.0, 1.0, 1.0]))
    fig.savefig(OUT / 'Figure_site.png', bbox_inches='tight'); plt.close(fig); print('wrote Figure_site')


# ------------------------------------------------------------------ method figure
def loop(ax):
    ax.set_xlim(0, 16); ax.set_ylim(0, 4.7); ax.axis('off')
    box(ax, 0.4, 3.65, 3.5, 0.95, 'Expert rule\n(demonstrations)', ec=GOLD, fc='#fbf1e2')
    box(ax, 4.4, 3.65, 3.5, 0.95, 'Behavior cloning\n(fit expert actions)', ec=GOLD, fc='#fbf1e2')
    arrow(ax, (3.95, 4.12), (4.35, 4.12)); arrow(ax, (6.15, 3.62), (6.15, 3.08), ls=(0, (3, 2)))
    ax.text(6.3, 3.35, 'weights then fixed', fontsize=9, color=INK2, va='center')
    row = [(0.4, 'Observation oₜ\nCVs, water CN,\nlast hills, time', GREEN, '#e8f6ee'),
           (4.4, 'Transformer policy\nreads oₜ and the\nepisode history', VIOLET, AA_FC),
           (8.4, 'Action aₜ\none Gaussian hill\nper CV (h, σ, c)', ORANGE, '#fdf0e8'),
           (12.4, 'MD (OpenMM)\nunder the sum\nof all hills', BLUE, '#e8f1fb')]
    for x, t, ec, fc in row:
        box(ax, x, 1.75, 3.5, 1.3, t, ec=ec, fc=fc)
    for x in (3.9, 7.9, 11.9):
        arrow(ax, (x + 0.05, 2.4), (x + 0.45, 2.4))
    ax.plot([13.4, 13.4, 2.15], [1.72, 1.3, 1.3], color=INK2, lw=1.2)
    arrow(ax, (2.15, 1.3), (2.15, 1.72))
    ax.text(7.6, 1.42, 'next decision, until the success criterion', ha='center', va='bottom',
            fontsize=9, color=INK2)
    arrow(ax, (15.3, 1.72), (15.3, 0.98), color=GREEN)
    box(ax, 6.2, 0.05, 9.7, 0.9, 'On success: remove every hill, continue MD without bias\nand score each frame with the reference shell criterion',
        ec=GREEN, fc='white')


def decision(ax):
    """What one token contains (eq 2) and how the policy was trained; three-CV controller."""
    ax.set_xlim(0, 16); ax.set_ylim(-0.1, 7.9); ax.axis('off')
    head = dict(fontsize=9, fontweight='bold', color=INK, va='bottom')
    # state grouped by meaning (24 Nov 2026: no counts or run parameters printed in Figure 3)
    ax.text(0.3, 7.25, 'State oₜ', **head)
    groups = [(3, 'CV1–3', '#cfe9d9', GREEN), (3, 'to target', '#e5f4ea', GREEN), (3, 'last heights', '#fde3d3', ORANGE),
              (1, 'CN', '#dbe8f8', BLUE), (1, 't', '#ececec', MUTED)]
    x, cw = 0.3, 0.78
    for n, lab, fc, ec in groups:
        for k in range(n):
            ax.add_patch(FancyBboxPatch((x + k * cw, 6.35), cw - 0.1, 0.72, boxstyle='round,pad=0.0,rounding_size=0.08',
                                        fc=fc, ec=ec, lw=0.9))
        ax.text(x + (n * cw - 0.1) / 2, 6.22, lab, ha='center', va='top', fontsize=9, color=INK2)
        x += n * cw + 0.12
    xs_end = x
    # previous action: one Gaussian hill per CV with its three parameters
    ax.text(0.3, 4.95, 'Previous action aₜ₋₁', **head)
    g = np.linspace(-1.2, 1.2, 120)
    for k, cv in enumerate(('CV1', 'CV2', 'CV3')):
        x0, y0 = 1.55 + k * 3.0, 3.25
        ax.plot([x0 - 1.3, x0 + 1.3], [y0, y0], color=INK2, lw=0.9)
        ax.fill_between(x0 + g, y0, y0 + 1.15 * np.exp(-g ** 2 / (2 * 0.35 ** 2)), color='#fde3d3', lw=0)
        ax.plot(x0 + g, y0 + 1.15 * np.exp(-g ** 2 / (2 * 0.35 ** 2)), color=ORANGE, lw=1.4)
        ax.annotate('', xy=(x0, y0 + 1.15), xytext=(x0, y0), arrowprops=dict(arrowstyle='<->', color=INK2, lw=0.8))
        ax.text(x0 - 0.12, y0 + 0.3, 'h', ha='right', fontsize=9, color=INK2, style='italic')
        yh = y0 + 1.15 * np.exp(-0.5)
        ax.plot([x0 - 0.35, x0 + 0.35], [yh, yh], color=INK2, lw=0.8)
        ax.text(x0 + 0.45, yh, 'σ', fontsize=9, color=INK2, va='center')
        ax.plot([x0, x0], [y0 - 0.12, y0], color=INK2, lw=0.8)
        ax.text(x0, y0 - 0.15, 'c', ha='center', va='top', fontsize=9, color=INK2, style='italic')
        ax.text(x0 - 1.3, y0 + 1.0, cv, ha='left', va='center', fontsize=9, color=ORANGE, fontweight='bold')
    # previous reward
    ax.text(0.3, 1.85, 'Previous reward rₜ₋₁', **head)
    ax.add_patch(FancyBboxPatch((0.3, 1.0), 0.68, 0.72, boxstyle='round,pad=0.0,rounding_size=0.08', fc='#ececec', ec=MUTED, lw=0.9))
    ax.text(1.25, 1.36, 'progress score; read as an input, never maximized', va='center', fontsize=9, color=INK2)
    # the token and where it goes
    tx = 11.3
    # 24 Nov 2026: no equation or figure references; larger text in the token box
    box(ax, tx, 3.2, 4.5, 1.7, 'Token xₜ\nWₒoₜ + Wₐaₜ₋₁\n+ Wᵣrₜ₋₁ + pₜ', ec=VIOLET, fc=AA_FC, size=11)
    box(ax, tx, 5.95, 4.5, 1.0, 'Causal Transformer\n→ action aₜ', ec=VIOLET, fc='white')
    arrow(ax, (tx + 2.25, 4.95), (tx + 2.25, 5.9), color=VIOLET)
    for y in (6.71, 3.85, 1.36):
        x1 = xs_end if y > 6 else (9.2 if y > 3 else 9.6)
        arrow(ax, (x1, y), (tx - 0.05, 4.05 + (y - 3.85) * 0.25), color=INK2, lw=1.0)
    # training routes
    for x, mark, t, ec, fc, ls in ((0.3, '✓', 'Behavior cloning\nall policies shown', VIOLET, AA_FC, '-'),
                                   (5.6, '✓', 'DAgger\nbenchmarks and SI only', VIOLET, 'white', '-'),
                                   (10.9, '✗', 'RL from the reward\nnot used', MUTED, 'white', (0, (3, 2)))):
        ax.add_patch(FancyBboxPatch((x, -0.05), 4.9, 0.85, boxstyle='round,pad=0.0,rounding_size=0.35', fc=fc, ec=ec,
                                    lw=1.0, ls=ls))
        ax.text(x + 0.45, 0.375, mark, ha='center', va='center', fontsize=11, color=ec, fontweight='bold')
        ax.text(x + 2.7, 0.375, t, ha='center', va='center', fontsize=9, color=INK, linespacing=1.1)


def figure_method():
    fig = plt.figure(figsize=(W, 6.6))
    a = fig.add_axes([0.0, 0.55, 1.0, 0.44]); loop(a)
    b = fig.add_axes([0.0, 0.0, 1.0, 0.5]); decision(b)
    letter(fig, 0.0, 0.995, 'a'); letter(fig, 0.0, 0.515, 'b')
    fig.savefig(OUT / 'Figure_method.png', bbox_inches='tight'); plt.close(fig); print('wrote Figure_method')


def figure_masks():
    """What each decision can attend to: causal Transformer (all earlier decisions) versus MLP (current only)."""
    n = 6
    fig, axs = plt.subplots(1, 2, figsize=(W * 0.8, 3.0))
    for ax, kind in zip(axs, ('T', 'M')):
        for i in range(n):
            for j in range(n):
                ok = (j <= i) if kind == 'T' else (j == i)
                c = ('#6d5bd0' if i == n - 1 else '#cfc8f6') if ok else '#f1efe9'
                ax.add_patch(FancyBboxPatch((j + 0.06, n - 1 - i + 0.06), 0.82, 0.82, boxstyle='round,pad=0.0,rounding_size=0.12',
                                            fc=c, ec='none'))
        ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_aspect('equal')
        ax.set_xticks(np.arange(n) + 0.47); ax.set_xticklabels([str(k + 1) for k in range(n)])
        ax.set_yticks(np.arange(n) + 0.47); ax.set_yticklabels([str(n - k) for k in range(n)])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel('decision attended to')
        ax.set_title('Causal Transformer' if kind == 'T' else 'MLP', fontsize=9.5, loc='left')
    axs[0].set_ylabel('current decision')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc='#6d5bd0', label='current decision (row 6)'), Patch(fc='#cfc8f6', label='visible to the decision'),
                        Patch(fc='#f1efe9', label='not visible')],
               loc='lower center', bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, handlelength=1.2, columnspacing=1.2)
    fig.savefig(OUT / 'Figure_masks.png', bbox_inches='tight'); plt.close(fig); print('wrote Figure_masks')


def figure_timescales():
    """Time scales on one log axis, labelled alternately above and below, after the sample sketch."""
    fig, ax = plt.subplots(figsize=(W, 3.0))
    lo, hi = 1e-15, 10.0
    ax.set_xscale('log'); ax.set_xlim(lo / 2, hi * 2); ax.set_ylim(-2.7, 2.1); ax.axis('off')
    ax.plot([lo, hi], [0, 0], color=INK2, lw=1.0, zorder=1)
    for x, lab in ((1e-15, 'fs'), (1e-12, 'ps'), (1e-9, 'ns'), (1e-6, 'µs'), (1e-3, 'ms'), (1.0, 's')):
        ax.plot([x, x], [-0.07, 0.07], color=INK2, lw=0.8)
        ax.text(x, -0.18, lab, ha='center', va='top', fontsize=9, color=MUTED, zorder=2,
                bbox=dict(fc='white', ec='none', pad=0.5))
    # Pi release with GAP (experiment): a band, not a point
    ax.add_patch(Rectangle((1e-2, -0.09), 1 - 1e-2, 0.18, color=RED, alpha=0.75, lw=0, zorder=2))
    # 24 Nov 2026: no numbers printed; each label gives only the order of magnitude (positions on the axis unchanged)
    ev = [(2e-15, 'MD step · fs', 0.85, BLUE, False, 'left'), (1e-11, 'one decision · ps', -0.75, VIOLET, True, 'center'),
          (4.5e-10, 'episode · sub-ns', 1.55, VIOLET, True, 'center'),
          (1e-9, 'test without bias · ns', -1.45, GREEN, False, 'center'),
          (1.5e-6, 'Mg²⁺ water exchange · ~µs', 0.85, INK2, False, 'center'),
          (0.1, 'Pi release with GAP · ms–s', 1.55, RED, True, 'center')]
    for x, lab, y, c, bold, ha in ev:
        ax.plot([x, x], [0, y - 0.08 * np.sign(y)], color=MUTED, lw=0.7, zorder=0)
        if x < 1e-2:
            ax.plot(x, 0, 'o', color=c, ms=7, zorder=3)
        ax.text(x * (0.4 if ha == 'left' else 1), y, lab, ha=ha, va='bottom' if y > 0 else 'top',
                fontsize=9.5 if bold else 9, color=c if bold else INK2, fontweight='bold' if bold else 'normal')
    ax.text(0.5, -0.5, 'time (log scale) →', ha='center', va='top', fontsize=9, color=INK2)
    ax.plot([2e-15, 1.5e-9], [-2.15, -2.15], color=VIOLET, lw=2.4, solid_capstyle='butt')
    ax.text(1e-15, -2.3, 'one learned-policy trajectory: episode plus test without bias, on the order of nanoseconds', ha='left',
            va='top', fontsize=9, color=INK2)
    fig.savefig(OUT / 'Figure_timescales.png', bbox_inches='tight'); plt.close(fig); print('wrote Figure_timescales')


# ------------------------------------------------------------------ order of events in the test episodes
def figure_events():
    ev = json.loads((HERE / 'inputs/policy_event_times.json').read_text())
    keys = [('thr35', 'Thr35 OG1 ≥ 3.5 Å from Mg', 'D', VIOLET, 0.0), ('pi_out', 'Pi leaves the first shell (Mg–P ≥ 4.5 Å)', '^', ORANGE, 0.28),
            ('w3', 'third water binds', 'o', '#8cbcf0', 0.0), ('w4', 'fourth water binds', 'o', BLUE, -0.28),
            ('pi74', 'Mg–P ≥ 7.4 Å', '|', INK2, 0.0), ('gate', 'success criterion (Mg–P ≥ 13 Å)', 's', INK, 0.0)]
    fig, ax = plt.subplots(figsize=(W, 3.7))
    n = len(ev)
    for k, e in enumerate(ev):
        y = n - k
        ax.plot([0, e['gate']], [y, y], color='#d1d5db', lw=1.0, zorder=1)
        for key, lab, m, c, dy in keys:
            ax.plot(e[key], y + dy, m, color=c, ms=12 if m == '|' else 6.5, mew=2 if m == '|' else 0.6,
                    mec=c if m == '|' else 'white', zorder=4 if dy > 0 else 3, label=lab if k == 0 else None)
    ax.set_yticks(range(1, n + 1)); ax.set_yticklabels([str(n + 1 - k) for k in range(1, n + 1)])
    ax.set_ylabel('Test episode'); ax.set_xlabel('Time under learned control (ps)')
    ax.set_xlim(0, 560); ax.set_ylim(0.5, n + 0.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.savefig(OUT / 'Figure_events.png', bbox_inches='tight'); plt.close(fig); print('wrote Figure_events')


if __name__ == '__main__':
    figure_context(); figure_site(); figure_method(); figure_masks(); figure_timescales(); figure_events()
