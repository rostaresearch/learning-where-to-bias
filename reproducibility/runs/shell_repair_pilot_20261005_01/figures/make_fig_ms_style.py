"""Shell-repair pilot drawn in the style of manuscript Figure 5 (all-path mean ± population SD + criterion attainment).

Panels a–e: per-protocol thin individual paths, thick mean, band = population SD over the runs present at each time
(failed runs stop at 420 ps because their bias-off phase was 200 ps). Panel f: final-state attainment with 95% Wilson CI.
Continuous water coordination uses the same switching function as the shell-control bias: s(r) = 1/(1+(r/2.6 Å)^12),
summed over the six nearest water oxygens.
"""
import numpy as np
import matplotlib.pyplot as plt
from make_figures import load, EVAL, RUNS, save, CUT  # noqa: F401

NAVY, AX = '#1f3550', '#6b7280'
ARMS = [('B0', 'No shell control (B0)', '#8c8c8c'), ('P', 'Protein-only push (P)', '#D55E00'),
        ('PG', 'Protein push + GDP release (PG)', '#0072B2'), ('EW', 'Direct shell control (EW)', '#7B3294')]
plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 9, 'axes.edgecolor': AX, 'xtick.color': AX,
                     'ytick.color': AX, 'axes.labelcolor': '#1f2937', 'axes.titlecolor': NAVY,
                     'axes.titleweight': 'bold', 'axes.titlesize': 10.5, 'legend.frameon': False})
GRID_T = np.arange(0, 1222, 2.0)


def series(d):
    wd = d['water_nearest6']
    cn = np.nansum(1 / (1 + (wd / CUT) ** 12), axis=1)
    return {'pi': d['d_pi'], 'thr35': d['thr35'], 'alpha': d['alpha'], 'cn': cn, 'nw': d['nw'].astype(float)}


def runs_of(arm):
    return [n for n in RUNS if EVAL[n]['arm'] == arm]


def panel(ax, key, ylab, title, thr=None, ylim=None):
    for arm, lab, col in ARMS:
        Y = []
        for n in runs_of(arm):
            d = load(n); s = series(d)[key]; t = d['time_ps']
            ax.plot(t[t <= 420], s[t <= 420], color=col, lw=.6, alpha=.25)
            ax.plot(t[t >= 420], s[t >= 420], color=col, lw=.9, alpha=.75)
            y = np.interp(GRID_T, t, s, right=np.nan); Y.append(y)
        Y = np.array(Y)
        m, sd = Y.mean(0), Y.std(0)
        ok = np.all(np.isfinite(Y), axis=0)
        ax.fill_between(GRID_T[ok], (m - sd)[ok], (m + sd)[ok], color=col, alpha=.15, lw=0)
        ax.plot(GRID_T[ok], m[ok], color=col, lw=2.2, label=f'{lab}: {len(Y)} runs')
    ax.axvspan(0, 220, color='#f2f2ef', lw=0, zorder=0)
    ax.axvline(420, color='#b0b0b0', lw=.8, ls=':')
    if thr is not None:
        ax.axhline(thr, color='#6b6b6b', lw=1.1, ls='--')
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(0, 1220); ax.set_xlabel('Time (ps)  [grey: bias on]'); ax.set_ylabel(ylab); ax.set_title(title)
    for s_ in ('top', 'right'):
        ax.spines[s_].set_visible(False)


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def criteria(n):
    d = load(n); s = series(d); last = d['time_ps'] >= d['time_ps'].max() - 100
    return {'Thr35 out\n(> 2.6 Å)': np.all(~(s['thr35'][last] <= CUT)),
            'α-phosphate O\nout (> 2.6 Å)': np.all(~(s['alpha'][last] <= CUT)),
            'Water in:\n4 first-shell W': np.all(s['nw'][last] == 4),
            'Canonical shell\npersists (≥ 0.80)': EVAL[n]['off_local_fraction'] >= .8}


def main():
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))
    panel(axs[0, 0], 'thr35', 'Mg–Thr35 OG1 distance (Å)', 'a  Thr35 exit: all-path mean ± population SD', CUT, (1.5, 8))
    panel(axs[0, 1], 'alpha', 'Mg–GDP α-phosphate O distance (Å)', 'b  α-phosphate release', CUT, (1.5, 5))
    panel(axs[0, 2], 'cn', 'Continuous water coordination', 'c  Water in: continuous CN', 3.5, (1.5, 4.5))
    panel(axs[1, 0], 'nw', 'First-shell waters (Mg–O ≤ 2.6 Å)', 'd  Water in: integer count', 4, (1.5, 4.6))
    panel(axs[1, 1], 'pi', 'Mg–P(Pi) distance (Å)', 'e  Pi kept away (wall ≥ 10 Å while bias on)', 7.4, (5, 16))
    ax = axs[1, 2]
    crit = list(criteria(RUNS[0]))
    for a, (arm, lab, col) in enumerate(ARMS):
        rs = runs_of(arm)
        for c, name in enumerate(crit):
            k = sum(bool(criteria(n)[name]) for n in rs); nn = len(rs)
            p, lo, hi = wilson(k, nn); x = c + (a - 1.5) * .18
            ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt='o', color=col, ms=7, capsize=4, lw=1.6)
            ax.text(x, hi + .04, f'{k}/{nn}', ha='center', fontsize=8)
    ax.set_xticks(range(len(crit))); ax.set_xticklabels(crit, fontsize=8.5); ax.set_ylim(-.05, 1.18)
    ax.set_ylabel('Fraction of runs'); ax.set_title('f  Final-state attainment; 95% Wilson CI')
    for s_ in ('top', 'right'):
        ax.spines[s_].set_visible(False)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(.5, .965), fontsize=9.5)
    fig.suptitle('Mg-shell repair pilot: Thr35 exit and fourth-water entry (12 runs, 3 starting structures)', y=.995, fontsize=12)
    fig.text(.5, -.01, 'Thick: mean; band: population SD over all runs of a protocol (0–420 ps, all 12 runs present). Runs without shell formation '
             'stop at 420 ps (dotted line); beyond it, the runs that continue to 1.2 ns are shown individually. Panel f uses the last 100 ps of each run; persistence = local shell gate in ≥ 80% of '
             'bias-off frames.', ha='center', fontsize=8.5, color='#374151', wrap=True)
    fig.tight_layout(rect=(0, .03, 1, .94))
    save(fig, 'Fig7_manuscript_style_water_in')


if __name__ == '__main__':
    main()
