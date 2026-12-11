"""Manuscript-layout versions of the shell-repair pilot and memory-ablation figures (6 Oct 2026).

Same data and helper functions as reproducibility/runs/shell_repair_pilot_20261005_01/figures; layout rules from
figstyle.py: no figure title, >= 9 pt text at printed size, at most two panel columns, printed width 6.6 in
(Figure 5: 9.0 in, landscape page). Output goes straight into figures/ with the manuscript numbering.
"""
import glob
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PFIG = ROOT / 'reproducibility/runs/shell_repair_pilot_20261005_01/figures'
sys.path.insert(0, str(PFIG))
import make_figures as M  # noqa: E402
import make_fig_ms_style as MS  # noqa: E402
import figstyle  # noqa: E402
figstyle.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = HERE / 'figures'
W = 6.6
LEG = [Line2D([], [], color=c, lw=1.8, label=l) for l, c in M.LIG.values()]


def save(fig, name):
    fig.savefig(OUT / f'{name}.png')
    plt.close(fig)
    print('wrote', name, flush=True)


# ---------------------------------------------------------------- Figure 5 (landscape): manuscript-Fig-5 layout
def fig5():
    fig, axs = plt.subplots_native(3, 2, figsize=(9.2, 5.35), layout='constrained')
    MS.panel(axs[0, 0], 'thr35', 'Distance (Å)', 'a  Mg–Thr35 OG1: Thr35 exit', M.CUT, (1.5, 8))
    MS.panel(axs[0, 1], 'alpha', 'Distance (Å)', 'b  Mg–GDP α-phosphate O: release', M.CUT, (1.5, 5))
    MS.panel(axs[1, 0], 'cn', 'Water CN', 'c  Water in: continuous coordination', 3.5, (1.5, 4.5))
    MS.panel(axs[1, 1], 'nw', 'Waters', 'd  Water in: integer count (≤ 2.6 Å)', 4, (1.5, 4.6))
    MS.panel(axs[2, 0], 'pi', 'Distance (Å)', 'e  Mg–P(Pi) separation', 7.4, (5, 16))
    ax = axs[2, 1]
    crit = list(MS.criteria(M.RUNS[0]))
    short = ['Thr35 out', 'α-O out', '4 waters', 'Persists']
    for a, (arm, lab, col) in enumerate(MS.ARMS):
        rs = MS.runs_of(arm)
        for c, name in enumerate(crit):
            k = sum(bool(MS.criteria(n)[name]) for n in rs); nn = len(rs)
            p, lo, hi = MS.wilson(k, nn); x = c + (a - 1.5) * .19
            ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt='o', color=col, ms=5, capsize=3, lw=1.3)
            ax.text(x, hi + .05, f'{k}/{nn}', ha='center', fontsize=9, rotation=90, va='bottom')
    ax.set_xticks(range(len(crit))); ax.set_xticklabels(short); ax.set_ylim(-.05, 1.6); ax.set_yticks([0, .5, 1])
    ax.set_ylabel('Fraction'); ax.set_title('f  Runs reaching each criterion', loc='left')
    for s_ in ('top', 'right'):
        ax.spines[s_].set_visible(False)
    for a_ in axs.flat[:5]:
        t_ = a_.get_title(); a_.set_title(''); a_.set_title(t_, loc='left'); a_.set_xlabel('Time (ps)')
    for a_ in axs.flat[:4]:
        a_.set_xlabel('')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, [x.split(':')[0] for x in l], loc='outside lower center', ncol=4, frameon=False)   # 24 Nov 2026: legend below
    save(fig, 'Figure_5')


# ---------------------------------------------------------------- Figure 6: Mg-site snapshots
def snapshots(panels, name, view_from=None):
    fig, axs = plt.subplots(2, 2, figsize=(W, 7.0))
    if view_from is not None:
        M.VIEW = M.view_matrix(M.pocket_rel(view_from))
    for ax, (ti, fn) in zip(axs.ravel(), panels):
        idx, rel = M.frame_atoms(fn)
        M.draw_pocket(ax, idx, rel, ti)
    leg = [Line2D([], [], marker='o', ls='', color=M.ELEM_COL[e], mec='#3a3a3a', mew=.4, ms=6, label=l)
           for e, l in [('MG', 'Mg²⁺'), ('O', 'O'), ('P', 'P'), ('C', 'C'), ('H', 'H')]]
    leg.append(Line2D([], [], color=M.C['green'], ls=(0, (2, 1.5)), lw=1.4, label='Mg–O ≤ 2.6 Å'))
    fig.legend(handles=leg, loc='upper center', ncol=6, bbox_to_anchor=(.5, 1.0), frameon=False, handletextpad=.3, columnspacing=1)
    fig.subplots_adjust(wspace=.03, hspace=.12, left=0, right=1, top=.93, bottom=.01)
    save(fig, name)


REF = sorted(glob.glob(str(ROOT / 'reproducibility/runs/reference_long_20261003_01/controls/4OBE_rep1/frames/*.npz')))[-1]


def fig6():
    snapshots([('a  Start (learned_0)', sorted(glob.glob(str(M.PILOT / 'runs/PG_learned_0_s1/frames/*.npz')))[0]),
               ('b  Protein-only drive (P), end', M.last_frame('P_learned_0_s1')),
               ('c  PG, 1 ns after bias removal', M.last_frame('PG_learned_0_s1')),
               ('d  Reference GDP·Mg (4OBE)', REF)], 'Figure_6', view_from=REF)


def figS17():
    snapshots([(f'{"abcd"[k]}  {M.label(n)}', M.last_frame(n)) for k, n in
               enumerate(['PG_learned_0_s1', 'PG_learned_0_s2', 'PG_learned_1_s1', 'PG_endpoint_100ns_s1'])], 'Figure_S17')


def figS18():
    snapshots([(f'{"abcd"[k]}  {M.label(n)}', M.last_frame(n)) for k, n in
               enumerate(['EW_learned_0_s2', 'B0_learned_0_s2', 'P_learned_0_s2', 'EW_learned_1_s1'])], 'Figure_S18')


# ---------------------------------------------------------------- Figure 7: water identity

def below_axes(fig, gap_in=0.08):
    """24 Nov 2026: y (figure fraction) just under the lowest axis decoration, for a legend placed below the panels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    y = min(ax.get_tightbbox(r).y0 for ax in fig.axes)
    return (y - gap_in * fig.dpi) / fig.bbox.height


def fig7():
    runs = ['PG_learned_0_s1', 'PG_learned_0_s2', 'PG_learned_1_s1', 'PG_endpoint_100ns_s1', 'EW_learned_0_s2', 'P_learned_0_s1']
    wres = json.loads((M.CACHE / 'water_residues.json').read_text())
    fig, axs = plt.subplots(len(runs), 1, figsize=(W, 9.0), sharex=True, gridspec_kw={'hspace': .65})
    for k, (ax, n) in enumerate(zip(axs, runs)):
        d = M.load(n); t = d['time_ps']
        ids = sorted({w for f in d['water_ids'] for w in f}, key=lambda w: -sum(w in f for f in d['water_ids']))
        M.shade_driven(ax)
        dt = np.median(np.diff(t))
        for y, w in enumerate(ids):
            occ = np.array([w in f for f in d['water_ids']])
            ax.barh(y, np.full(occ.sum(), dt), left=t[occ], height=.72, color=M.C['blue'] if y < 4 else M.C['yellow'], lw=0)
        ax.set_yticks(range(len(ids)))
        ax.set_yticklabels([wres[str(w)].replace('SOLV:', 'W').replace('WATA:', 'WA').replace('WATB:', 'WB') for w in ids])
        ax.invert_yaxis(); ax.set_xlim(0, 1220); ax.tick_params(axis='y', length=0)
        frac4 = np.mean(d['nw'][d['phase_off'] > 0] == 4)
        ax.set_title(f'{"abcdef"[k]}  {M.label(n)}: four waters in {100 * frac4:.0f}% of bias-off frames', loc='left')
    axs[-1].set_xlabel('Time (ps)')
    fig.legend(handles=[Patch(color=M.C['blue'], label='four most-resident waters'), Patch(color=M.C['yellow'], label='transient waters')],
               loc='upper center', ncol=2, bbox_to_anchor=(.5, below_axes(fig)), frameon=False)   # 24 Nov 2026: legend below
    save(fig, 'Figure_7')


# ---------------------------------------------------------------- S13 / S14: time courses, two columns
def blocks(runs, name, height, titles=None, gate_text=False):
    nrow = (len(runs) + 1) // 2
    fig = plt.figure(figsize=(W, height))
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    outer = GridSpec(nrow, 2, figure=fig, hspace=.55, wspace=.25)
    for k, n in enumerate(runs):
        inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[k // 2, k % 2], height_ratios=[1.55, 1], hspace=.12)
        c = k % 2
        ad = fig.add_subplot(inner[0]); aw = fig.add_subplot(inner[1], sharex=ad)
        M.timecourse(ad, aw, n)
        ad.set_title(titles[k] if titles else f'{chr(97 + k)}  {M.label(n)}', loc='left')
        ad.tick_params(labelbottom=False)
        if gate_text:
            res = M.EVAL[n]
            ad.text(.98, .95, f"local {res['off_local_fraction']:.2f}, full {res['off_full_fraction']:.2f}", transform=ad.transAxes,
                    ha='right', va='top', color=M.INK2)
        ad.set_ylabel('Mg–O (Å)' if c == 0 else ''); aw.set_ylabel('')
        aw.set_yticks([0, 2, 4])
        if k >= len(runs) - 2:
            aw.set_xlabel('Time (ps)')
    fig.legend(handles=LEG, loc='upper center', ncol=2, bbox_to_anchor=(.5, below_axes(fig)), frameon=False)   # 24 Nov 2026: legend below
    save(fig, name)


def figS13():
    blocks(['B0_learned_0_s1', 'P_learned_0_s1', 'PG_learned_0_s1', 'EW_learned_0_s2'], 'Figure_S13', 6.6,
           titles=['a  B0, seed 1', 'b  P, seed 1', 'c  PG, seed 1', 'd  EW, seed 2'])


def figS14():
    blocks(M.RUNS, 'Figure_S14', 9.0, gate_text=True)


# ---------------------------------------------------------------- S15: distances vs reference, 3 × 2
def figS15():
    ok = ['PG_learned_0_s1', 'PG_learned_0_s2', 'PG_learned_1_s1', 'PG_endpoint_100ns_s1', 'EW_learned_0_s2']
    fail = ['B0_learned_0_s1', 'B0_learned_0_s2', 'P_learned_0_s1', 'P_learned_0_s2']
    refs = sorted(p.stem for p in M.CACHE.glob('REF_*.npz'))

    def pool(names, key):
        out = []
        for n in names:
            d = M.load(n); m = d['time_ps'] >= d['time_ps'].max() - 500
            out.append(d['water_nearest6'][m, :4].ravel() if key == 'water' else d[key][m])
        v = np.concatenate(out)
        return v[np.isfinite(v)]
    groups = [('Reference', refs, M.MUTED), ('Repaired', ok, M.C['blue']), ('Not repaired', fail, M.C['orange'])]
    keys = [('water', 'a  Four nearest waters'), ('ser17', 'b  Ser17 OG'), ('beta', 'c  β-phosphate O'),
            ('alpha', 'd  α-phosphate O'), ('thr35', 'e  Thr35 OG1')]
    fig, axs = plt.subplots(3, 2, figsize=(W, 7.6))
    for ax, (k, ti) in zip(axs.flat, keys):
        for g, (gl, names, col) in enumerate(groups):
            v = pool(names, k)
            vp = ax.violinplot(v, positions=[g], widths=.8, showextrema=False)
            for b in vp['bodies']:
                b.set_facecolor(col); b.set_alpha(.4); b.set_edgecolor('none')
            med = np.median(v)
            ax.plot([g - .2, g + .2], [med] * 2, color=M.INK, lw=1.3)
            ax.text(g + .22, med, f'{med:.2f}', va='center', ha='left', color=M.INK2)
        ax.axhline(M.CUT, color=M.INK2, lw=.7, ls=(0, (3, 2)))
        ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups]); ax.set_xlim(-.6, 2.9)
        ax.set_title(ti, loc='left'); ax.set_ylabel('Mg–O (Å)'); ax.grid(axis='y', color=M.GRID, lw=.5); ax.set_axisbelow(True)
        ax.set_ylim(1.6, 6.5 if k != 'thr35' else 10)
    axs.flat[5].axis('off')
    axs.flat[5].legend(handles=[Patch(color=c, alpha=.5, label=l) for l, _, c in
                                [('Reference MD (4OBE, 6MBT; 6 × 1 ns)', 0, M.MUTED), ('Repaired: PG ×4, EW ×1', 0, M.C['blue']),
                                 ('Not repaired: B0 ×2, P ×2', 0, M.C['orange'])]], loc='center', frameon=False)
    save(fig, 'Figure_S15')


# ---------------------------------------------------------------- S16: outcome matrix
def figS16():
    cols = ['Thr35\nout', 'α-O\nout', 'β-O\nbound', 'Ser17\nbound', 'Four\nwaters', 'Local\ngate', 'Full\ngate']
    Mx = []
    for n in M.RUNS:
        d = M.load(n); off = d['phase_off'] > 0
        Mx.append([np.mean(~(d['thr35'][off] <= M.CUT)), np.mean(~(d['alpha'][off] <= M.CUT)), np.mean(d['beta'][off] <= M.CUT),
                   np.mean(d['ser17'][off] <= M.CUT), np.mean(d['nw'][off] == 4), M.EVAL[n]['off_local_fraction'], M.EVAL[n]['off_full_fraction']])
    Mx = np.array(Mx)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('seq', ['#f4f3f0', '#cfe0f6', '#7fb0ea', '#2a78d6', '#11407a'])
    fig, ax = plt.subplots(figsize=(W, 5.6))
    ax.imshow(Mx, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]):
            ax.text(j, i, f'{Mx[i, j]:.2f}', ha='center', va='center', color='white' if Mx[i, j] > .6 else M.INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols)
    ax.set_yticks(range(len(M.RUNS))); ax.set_yticklabels([M.label(n).replace(' · seed ', ' s') for n in M.RUNS])
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for b in [1.5, 3.5, 7.5]:
        ax.axhline(b, color='white', lw=2.5)
    ax.axvline(4.5, color='white', lw=2.5)
    save(fig, 'Figure_S16')


# ---------------------------------------------------------------- S19: GDP pose / Mg position
def figS19():
    runs = ['PG_learned_0_s1', 'PG_learned_0_s2', 'PG_learned_1_s1', 'PG_endpoint_100ns_s1', 'EW_learned_0_s2']
    cols = [M.C['blue'], M.C['orange'], M.C['aqua'], M.C['violet'], M.C['magenta']]
    fig, axs = plt.subplots(2, 1, figsize=(W, 5.6), sharex=True)
    for n, c in zip(runs, cols):
        rec = M.records(n); t = np.array([r['time_ps'] for r in rec])
        for ax, k in zip(axs, ['GDP_RMSD_A', 'Mg_displacement_A']):
            y = np.array([r['metrics'][k] for r in rec]); w = 10; ys = np.convolve(y, np.ones(w) / w, mode='valid')
            ax.plot(t[w // 2: w // 2 + len(ys)], ys, color=c, lw=1.2, label=M.label(n))
    for ax, k, ti in zip(axs, ['GDP_RMSD_A', 'Mg_displacement_A'], ['a  GDP pose RMSD (Å)', 'b  Mg displacement (Å)']):
        M.shade_driven(ax)
        ax.axhline(M.GATE['upper_bounds'][k], color=M.INK, lw=.9, ls=(0, (3, 2)))
        ax.set_title(ti, loc='left'); ax.set_xlim(0, 1220); ax.grid(axis='y', color=M.GRID, lw=.5); ax.set_axisbelow(True)
    axs[1].set_xlabel('Time (ps)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(.5, -.09), frameon=False)
    save(fig, 'Figure_S18')


# ---------------------------------------------------------------- S20: memory ablation
def figS20():
    mem = ROOT / 'reproducibility/runs/memory_ablation_20261005_01'
    d = {}
    for f in glob.glob(str(mem / 'runs' / '*.json')):
        r = json.loads(Path(f).read_text())
        if r['seed'] < 12:
            d[(r['expert'], r['arch'], r['seed'])] = r
    archs = [('tf_full', 'Transformer, full history', M.C['blue']), ('tf_masked', 'Transformer, history masked', M.C['aqua']),
             ('mlp', 'MLP', M.C['orange'])]
    experts = [('markov', 'Markov expert'), ('escalate', 'History-dependent\nexpert')]
    fig, axs = plt.subplots(2, 1, figsize=(W, 6.2))
    for ax, metric, yl, ti in [(axs[0], 'success', 'Success fraction', 'a  Task success'),
                               (axs[1], 'amp_rmse', 'Imitation RMSE', 'b  Amplitude imitation error')]:
        for e, (ek, el) in enumerate(experts):
            for a, (ak, al, col) in enumerate(archs):
                x0 = e * 4 + a
                v = np.array([d[(ek, ak, s)][metric] for s in range(12)])
                ax.scatter(x0 + np.random.default_rng(a).uniform(-.18, .18, len(v)), v, s=14, color=col, alpha=.55, lw=0)
                b = np.random.default_rng(20261005).choice(v, (10000, len(v))).mean(1)
                ax.errorbar(x0 + .34, v.mean(), yerr=[[v.mean() - np.quantile(b, .025)], [np.quantile(b, .975) - v.mean()]],
                            fmt='o', ms=5, color=col, mec='white', mew=.6, elinewidth=1.3, capsize=0)
        ax.set_xticks([1, 5]); ax.set_xticklabels([e[1] for e in experts]); ax.set_xlim(-.6, 7)
        ax.set_ylabel(yl); ax.set_title(ti, loc='left'); ax.grid(axis='y', color=M.GRID, lw=.5); ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=c, label=l) for _, l, c in archs], loc='upper center', ncol=3,
               bbox_to_anchor=(.5, below_axes(fig)), frameon=False, columnspacing=1)   # 24 Nov 2026: legend below
    save(fig, 'Figure_S19')


if __name__ == '__main__':
    # Figures 6 and S17 come from compose_pymol.py; figS19 and figS20 save as Figure_S18 and Figure_S19
    for f in (sys.argv[1:] or ['fig5', 'fig7', 'figS13', 'figS14', 'figS15', 'figS16', 'figS19', 'figS20']):
        globals()[f]()
