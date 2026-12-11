"""SI Figure S13: the eight learned-policy test episodes during the 1 ns continuation after every Gaussian hill is
removed. Data: the 500 bias-off frames (every 2 ps) stored in reproducibility/runs/mgcv3_pi13_20261013_01/eval/.

  python reproducibility/jcim_package_20261210/figure_S13.py   -> figures_JCIM/regenerated/Figure_S13.png

The submitted figure was drawn by a coauthor from these records; this script draws the same quantities (same panels,
band and episodes) in the style of the other figures. It also prints the numbers quoted in SI Section S5.2.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / 'reproducibility/runs/mgcv3_pi13_20261013_01/eval'
SEEDS = range(5000, 5008)                      # test episode n = seed - 4999


def records():
    out = {}
    for s in SEEDS:
        e = json.loads((EVAL / f'eval_s{s}.json').read_text())
        t = np.array([f['time_ps'] for f in e['bias_off']])
        out[s - 4999] = dict(t=t, mgp=np.array([f['MgP_A'] for f in e['bias_off']]),
                             waters=np.array([f['waters'] for f in e['bias_off']]))
    return out


def main(path=ROOT / 'figures_JCIM/regenerated/Figure_S13.png'):
    sys.path.insert(0, str(ROOT / 'Paper A/Draft/Revised_2026-10-28'))
    import figstyle
    figstyle.apply()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    r = records()
    t = r[1]['t']
    assert all(np.array_equal(v['t'], t) for v in r.values())
    mgp = np.array([r[n]['mgp'] for n in sorted(r)])
    shown = [1, 3, 5, 7]
    cols = ['#0b3c5d', '#1d6fa3', '#3a9ad9', '#7cc4f0']
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
    ax = axs[0]
    ax.fill_between(t, mgp.min(0), mgp.max(0), color='#dbe9f6', lw=0)
    for n, c in zip(shown, cols):
        ax.plot(t, r[n]['mgp'], color=c, lw=.8)
    ax.axhline(7.4, color='0.4', ls='--', lw=.9)
    ax.set(xlim=(0, 1000), xlabel='Time after hill removal (ps)', ylabel='Mg–P distance (Å)')
    ax.set_title('a  Phosphate separation', loc='left')
    ax = axs[1]
    for n in sorted(r):
        ax.plot(t, r[n]['waters'], color='#1d6fa3', lw=1)
    ax.set(xlim=(0, 1000), ylim=(2.5, 5.5), yticks=[3, 4, 5], xlabel='Time after hill removal (ps)',
           ylabel='First-shell water count')
    ax.set_title('b  Mg²⁺ hydration', loc='left')
    handles = [Patch(color='#dbe9f6', label='All eight (range)')] + \
              [Line2D([], [], color=c, lw=1.2, label=f'Episode {n}') for n, c in zip(shown, cols)]
    fig.legend(handles=handles, loc='lower center', ncol=5, bbox_to_anchor=(.5, -.06), frameon=False, columnspacing=1)
    fig.tight_layout(rect=(0, .06, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)

    # numbers quoted in SI S5.2
    print(f'frames per episode: {len(t)} ({t[0]:.0f}-{t[-1]:.0f} ps)')
    print(f'minimum Mg-P over all frames: {mgp.min():.2f} A; per-episode medians {np.median(mgp, 1).min():.1f}-'
          f'{np.median(mgp, 1).max():.1f} A')
    print('first-shell waters in every frame:', sorted({int(w) for v in r.values() for w in v['waters']}))


if __name__ == '__main__':
    main()
