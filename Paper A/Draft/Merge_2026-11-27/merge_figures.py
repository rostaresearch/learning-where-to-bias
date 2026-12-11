"""Figures for the 27 Nov 2026 merge: Edina's 9 Nov comprehensive revision is the base; the author's 24 Nov figure
changes are carried onto it.

Each figure is produced by the unchanged 24 Nov scripts in ../Revised_2026-10-28, loaded with a few literal source
replacements that apply Edina's edits to the same figure (her wording or her panel design). Every replacement must
match exactly once, so a script change cannot slip through silently. Output: ./figures/

  python merge_figures.py verify   regenerate with no replacements into ./verify/ and compare with the 24 Nov images
  python merge_figures.py          write the merged figures into ./figures/
"""
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE.parent / 'Revised_2026-10-28'
sys.path.insert(0, str(REV))


def load(path, name, out, patches=()):
    src = Path(path).read_text(encoding='utf-8')
    for old, new in patches:
        n = src.count(old)
        if n != 1:
            raise SystemExit(f'{name}: patch target found {n} times: {old!r}')
        src = src.replace(old, new)
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    exec(compile(src, str(path), 'exec'), mod.__dict__)
    mod.OUT = out
    return mod


# ---- Edina's edits (9 Nov) on the figures the author also changed (24 Nov) -------------------------------------------

# Main Figure 2 (24 Nov: Figure 3). Edina renamed the state to the observation, the token to z_t (eq 2 of her text) and
# labelled the last state cell "time". The 24 Nov version keeps its own change: no counts, run parameters or references.
METHOD = [("ax.text(0.3, 7.25, 'State oₜ', **head)", "ax.text(0.3, 7.25, 'Observation oₜ', **head)"),
          ("(1, 't', '#ececec', MUTED)", "(1, 'time', '#ececec', MUTED)"),
          ("'Token xₜ\\nWₒoₜ", "'Token zₜ\\nWₒoₜ")]

# Main Figure 4 (Edina's SI Figure S3; 24 Nov main Figure 4, redesigned). Tokens are z_t in Edina's eq 2.
MASKS = [("TOK = ['x₁', 'x₂', 'x₃', '⋯', 'xₜ₋₁', 'xₜ', 'xₜ₊₁', 'xₜ₊₂']",
          "TOK = ['z₁', 'z₂', 'z₃', '⋯', 'zₜ₋₁', 'zₜ', 'zₜ₊₁', 'zₜ₊₂']"),
         # Edina's term for what the MLP reads is the observation o_t (her eq 2 and Figure S3 caption)
         ("'MLP: each decision reads only the current state'", "'MLP: each decision reads only the current observation'")]

# Main Figure 5 (24 Nov: Figure 7). Edina's panel f: observed fractions only (no Wilson bars for n = 2 and 4), count
# above each point, y ticks 0, 0.5, 1. The 24 Nov version keeps its own change: legend below the panels.
TARGETED = [("            ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt='o', color=col, ms=5, capsize=3, lw=1.3)\n"
             "            ax.text(x, hi + .05, f'{k}/{nn}', ha='center', fontsize=9, rotation=90, va='bottom')",
             "            ax.plot(x, p, 'o', color=col, ms=5)\n"
             "            ax.text(x, p + .05, f'{k}/{nn}', ha='center', fontsize=9, rotation=90, va='bottom')"),
            ("ax.set_ylim(-.05, 1.6); ax.set_yticks([0, .5, 1])",
             "ax.set_ylim(-.05, 1.18); ax.set_yticks([0, .5, 1]); ax.set_yticklabels(['0', '0.5', '1'])")]

# SI Figure S9 (24 Nov: S7). Edina removed the "local …, full …" text from every panel.
RUNS12 = [("blocks(M.RUNS, 'Figure_S14', 9.0, gate_text=True)", "blocks(M.RUNS, 'Figure_S14', 9.0, gate_text=False)")]

# Main Figure 7 (24 Nov: Figure 10). Edina's panel b title.
TIMECOURSE = [("'b  CV2, competing donors'", "'b  CV2, competing oxygens'")]


def run(out, merged, part):
    out.mkdir(exist_ok=True)
    p = (lambda x: x) if merged else (lambda x: ())
    if part == 'story':
        sf = load(REV / 'story_figures.py', 'story_figures', out, p(METHOD))
        sf.figure_method(); sf.figure_site(); sf.figure_timescales()
    elif part == 'masks':
        f4 = load(REV / 'proposals/figure4_redesign.py', 'figure4_redesign', out, p(MASKS))
        f4.figure(out / 'Figure_4_redesign.png')
    elif part == 'ms':
        ms = load(REV / 'ms_figures.py', 'ms_figures', out, p(TARGETED + RUNS12))
        ms.fig5(); ms.fig7(); ms.figS14(); ms.figS20()
    elif part == 'policy':
        pf = load(REV / 'policy_figures.py', 'policy_figures', out, p(TIMECOURSE))
        groups = [('expert', pf.demos()), ('BC', pf.evals('eval'))]
        dg = pf.evals('eval_dagger')
        if len(dg) >= 8:          # same rule as policy_figures.py
            groups.append(('DAgger', dg))
        pf.fig9(groups)


if __name__ == '__main__':
    # one process per script, as when each script is run on its own (they set matplotlib state on import)
    import subprocess
    if len(sys.argv) > 2:
        run(HERE / sys.argv[1], sys.argv[1] == 'figures', sys.argv[2])
    else:
        dest = 'verify' if sys.argv[1:] == ['verify'] else 'figures'
        for part in ('story', 'masks', 'ms', 'policy'):
            subprocess.run([sys.executable, __file__, dest, part], check=True)
