"""Learned 3-CV policy figures (18 Oct 2026, 13-A release). Data: reproducibility/runs/mgcv3_pi13_20261013_01/checkpoints/demos.pkl
(12 expert demonstrations) and reproducibility/runs/mgcv3_pi13_20261013_01/eval/ (BC policy, seeds 5000-5007).

Figure_9.png   episode time courses: CV1 (Mg-P), CV2 (GDP/protein donor term), CV3 (Mg-Thr35), water CN vs action
Figure_10.png  1-ns bias-off test of every success (Mg-P, first-shell waters) and attainment with 95% Wilson intervals
"""
import glob, json, pickle, re
from pathlib import Path
import numpy as np
import figstyle
figstyle.apply()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / 'reproducibility/runs/mgcv3_pi13_20261013_01'
OUT = HERE / 'figures'
INK2, GREY = '#4b5563', '#9ca3af'
COL = {'expert': '#9ca3af', 'BC': '#2a78d6', 'DAgger': '#6d5bd0'}
LABEL = {'expert': 'Expert', 'BC': 'Learned policy', 'DAgger': 'DAgger policy'}   # 28 Oct: plain labels
START1, TARGET1, START3, TARGET3 = 3.32, 13.5, 2.0, 4.5


def demos():
    with (RUN / 'checkpoints/demos.pkl').open('rb') as cache:
        demonstrations, reached = pickle.load(cache)
    index = json.loads((RUN / 'checkpoints/demos_index.json').read_text(encoding='utf-8'))
    log = (RUN / 'demos.log').read_text(encoding='utf-8')
    records = re.findall(
        r'\[demo 1/1\] T=(\d+) reached=(True|False) CV1=([\d.]+) CV2=([\d.]+) '
        r'CV3=([\d.]+) CN=([\d.]+)[^\n]*\nsaved [^\n]*?demo_s(\d+)\.pkl reached=(True|False)',
        log,
    )
    terminal = {
        int(seed): (int(actions), ok == 'True', [float(v) for v in (cv1, cv2, cv3, cn)])
        for actions, ok, cv1, cv2, cv3, cn, seed, saved_ok in records
        if ok == saved_ok
    }
    if len(records) != len(terminal) or len(terminal) != len(index):
        raise ValueError("The expert terminal log and demonstration index do not agree.")

    out = []
    for demo, success, entry in zip(demonstrations, reached, index, strict=True):
        actions, terminal_success, last = terminal[entry['seed']]
        states = np.asarray(demo['states'], dtype=float)
        if (actions != len(states) or actions != entry['T']
                or terminal_success != bool(success) or terminal_success != entry['reached']):
            raise ValueError(f"Expert seed {entry['seed']} disagrees with its terminal record.")
        # Training observations are saved before each action. The next observation
        # records the previous block's outcome, and the log supplies the final one.
        after_blocks = states[1:, [0, 2, 4, 9]] * [TARGET1 - START1, 2, TARGET3 - START3, 6]
        after_blocks += [START1, 0, START3, 0]
        series = np.vstack((after_blocks, last))
        episode = dict(zip(('cv1', 'cv2', 'cv3', 'cn'), series.T, strict=True))
        episode['reached'] = terminal_success
        out.append(episode)
    return out


def evals(sub):
    out = []
    for f in sorted(glob.glob(str(RUN / sub / 'eval_s*.json'))):
        e = json.load(open(f))
        st = e['steps']
        e.update({k: np.array([x[k] for x in st]) for k in ('cv1', 'cv2', 'cv3', 'cn')})
        out.append(e)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0, c - h), min(1, c + h)


def fig9(groups):
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 5.6), sharex=True)
    spec = [('cv1', 'a  CV1, Pi release: Mg–P (Å)', [7.4, 13.0], (2.5, 16)), ('cv2', 'b  CV2, competing donors', [0.3], (-0.05, 1.2)),
            ('cv3', 'c  CV3, Thr35 release: Mg–OG1 (Å)', [3.5], (1.5, 8)), ('cn', 'd  Mg–water coordination number', [3.5], (1.5, 4.4))]
    for ax, (k, ti, lines, yl) in zip(axs.flat, spec):
        for name, eps in groups:
            for e in eps:
                y = e[k]; x = np.arange(1, len(y) + 1)
                ax.plot(x, y, color=COL[name], lw=0.8 if name == 'expert' else 1.3, alpha=0.55 if name == 'expert' else 0.9,
                        marker='o', markevery=[len(y) - 1], markersize=3,
                        ls='-' if e['reached'] else (0, (2, 1.5)))
        for v in lines:
            ax.axhline(v, color='#4b5563', lw=0.8, ls=(0, (3, 2)))
        ax.set_title(ti, loc='left'); ax.set_ylim(*yl); ax.grid(axis='y', color='#e5e7eb', lw=0.5); ax.set_axisbelow(True)
    for ax in axs[1]:
        ax.set_xlabel('Action (10 ps each)')
    h = [Line2D([], [], color=COL[n], lw=1.6, label=f'{LABEL[n]} ({len(e)} {"demonstrations" if n == "expert" else "test episodes"})') for n, e in groups]
    if any(not e['reached'] for _, eps in groups for e in eps):
        h.append(Line2D([], [], color='#4b5563', lw=1.2, ls=(0, (2, 1.5)), label='dashed: did not reach the gate'))
    fig.legend(handles=h, loc='upper center', ncol=2, bbox_to_anchor=(0.5, -0.01), frameon=False)   # 24 Nov 2026: legend below
    fig.savefig(OUT / 'Figure_9.png'); plt.close(fig); print('wrote Figure_9')


def fig10(groups, expert_n, expert_k):
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 6.08), layout='constrained')   # 24 Nov: +0.28 in for the legend below
    for name, eps in groups:
        for e in eps:
            if 'bias_off' not in e:
                continue
            t = np.array([r['time_ps'] for r in e['bias_off']])
            axs[0, 0].plot(t, [r['MgP_A'] for r in e['bias_off']], color=COL[name], lw=0.9, alpha=0.85)
            axs[0, 1].step(t, [r['waters'] for r in e['bias_off']], where='post', color=COL[name], lw=1.6, alpha=0.85, zorder=3)
    axs[0, 0].axhline(7.4, color='#4b5563', lw=0.8, ls=(0, (3, 2)))
    axs[0, 0].set_ylim(bottom=7.0)
    axs[0, 0].set_title('a  Pi stays away from Mg', loc='left'); axs[0, 0].set_ylabel('Distance (Å)'); axs[0, 0].set_xlabel('Time (ps)')
    axs[0, 1].axhline(4, color='#1b8f4a', lw=0.6, ls=(0, (1, 3)), zorder=1)
    axs[0, 1].set_title('b  Four waters stay bound', loc='left'); axs[0, 1].set_ylim(1.5, 4.6); axs[0, 1].set_xlabel('Time (ps)')
    # per-episode bias-off fractions
    ax = axs[1, 0]; x = 0; ticks, labels = [], []
    for name, eps in groups:
        if name == 'expert':
            continue
        for e in eps:
            if 'bias_off' in e:
                ax.bar(x - 0.27, e['off_first_shell_fraction'], 0.26, color=COL[name], alpha=0.40)
                ax.bar(x, e['off_local_fraction'], 0.26, color=COL[name])
                ax.bar(x + 0.27, e['off_full_fraction'], 0.26, color='#1e3a5f')
            else:
                ax.text(x, 0.03, '×', ha='center', color='#c0392b', fontsize=11, fontweight='bold')
            ticks.append(x); labels.append(str(len(labels) + 1)); x += 1
        x += 0.6
    ax.axhline(0.8, color='#4b5563', lw=0.8, ls=(0, (3, 2))); ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_title('c  Frames meeting each criterion', loc='left'); ax.set_ylabel('Fraction of frames')
    ax.set_xlabel('Test episode')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COL['BC'], alpha=0.4, label='Shell'), Patch(color=COL['BC'], label='Product'),
                       Patch(color='#1e3a5f', label='Full gate')], loc='upper center', ncol=3, fontsize=7.5, frameon=False,
              bbox_to_anchor=(0.5, 1.0))
    # attainment with Wilson CI
    ax = axs[1, 1]
    crits = ['Reached\ngate', 'Shell\nkept', 'Product\nkept', 'Full\ngate']
    rows = [('expert', [(expert_k, expert_n), (np.nan, 0), (np.nan, 0), (np.nan, 0)])]
    for name, eps in groups:
        if name == 'expert':
            continue
        n = len(eps)
        k1 = sum(e['reached'] for e in eps)
        k2 = sum(e.get('off_first_shell_fraction', 0) >= 0.8 for e in eps)
        k3 = sum(e.get('off_local_fraction', 0) >= 0.8 for e in eps)
        k4 = sum((e.get('off_full_fraction') or 0) >= 0.8 for e in eps)
        rows.append((name, [(k1, n), (k2, n), (k3, n), (k4, n)]))
    for i, (name, vals) in enumerate(rows):
        for c, (k, n) in enumerate(vals):
            if not n:
                continue
            p, lo, hi = wilson(k, n); xx = c + (i - (len(rows) - 1) / 2) * 0.22
            ax.errorbar(xx, p, yerr=[[p - lo], [hi - p]], fmt='o', color=COL[name], ms=5, capsize=3, lw=1.3)
            ax.text(xx, hi + 0.04, f'{k}/{n}', ha='center', rotation=90, va='bottom', fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(crits); ax.set_ylim(-0.05, 1.55); ax.set_yticks([0, 0.5, 1])
    ax.set_title('d  Episodes meeting each criterion', loc='left'); ax.set_ylabel('Fraction of episodes')
    h = [Line2D([], [], color=COL[n], marker='o', ls='', label=LABEL[n]) for n, _ in rows]
    fig.legend(handles=h, loc='outside lower center', ncol=3, frameon=False)   # 24 Nov 2026: legend below
    fig.savefig(OUT / 'Figure_10.png'); plt.close(fig); print('wrote Figure_10')


if __name__ == '__main__':
    dm = demos()
    groups = [('expert', dm), ('BC', evals('eval'))]
    dg = evals('eval_dagger')
    if len(dg) >= 8:          # a partly evaluated DAgger policy is not reported
        groups.append(('DAgger', dg))
    fig9(groups)
    fig10(groups, len(dm), sum(d['reached'] for d in dm))
    summary = {n: [{'seed': e.get('seed'), 'reached': e['reached'], 'T': len(e['cv1']),
                    'off_first_shell': e.get('off_first_shell_fraction'), 'off_local': e.get('off_local_fraction'),
                    'off_full': e.get('off_full_fraction'), 'off_MgP_median': e.get('off_MgP_median_A')} for e in eps]
               for n, eps in groups if n != 'expert'}
    summary['expert'] = {'n': len(dm), 'reached': sum(d['reached'] for d in dm)}
    (HERE / 'policy_summary.json').write_text(json.dumps(summary, indent=1))


def figS22():
    """Final Mg site of learned-policy episodes: end of the driven episode and end of the 1-ns bias-off continuation."""
    import sys
    sys.path.insert(0, str(ROOT / 'reproducibility/runs/shell_repair_pilot_20261005_01/figures'))
    import make_figures as M
    from mg_coordination import minimum_image
    pairs = []
    for sub, name in (('eval_dagger', 'DAgger'), ('eval', 'BC')):
        for f in sorted((RUN / sub).glob('eval_s*_end_biasoff_pos_A.npy')):
            seed = f.name.split('_')[1][1:]
            ep = RUN / sub / f'eval_s{seed}_end_episode_pos_A.npy'
            if ep.exists():
                pairs.append((name, seed, ep, f))
    if not pairs:
        print('Figure_S22 skipped: no saved coordinates yet'); return
    pairs = pairs[:2]
    fig, axs = plt.subplots(len(pairs), 2, figsize=(6.6, 3.4 * len(pairs)), squeeze=False)
    k = 0
    for (name, seed, ep, off), row in zip(pairs, axs):
        for fn, ax, when in ((ep, row[0], 'end of policy episode'), (off, row[1], 'after 1 ns without bias')):
            pos = np.load(fn).astype(float)
            idx = np.arange(len(pos)); rel = minimum_image(pos - pos[M.MG], np.eye(3) * 101.0)
            M.draw_pocket(ax, idx, rel, f'{"abcd"[k]}  {name} seed {seed}: {when}'); k += 1
    fig.subplots_adjust(wspace=.03, hspace=.12, left=0, right=1, top=.95, bottom=.02)
    fig.savefig(OUT / 'Figure_S22.png'); plt.close(fig); print('wrote Figure_S22')

