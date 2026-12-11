"""Regenerate the results figures of the JCIM submission (manuscript and SI of 10 Dec 2026) from the packaged data.

  python reproducibility/jcim_package_20261210/make_figures.py          all figures
  python reproducibility/jcim_package_20261210/make_figures.py ms       one group: legacy, ms, policy, events, pymol, s13

Output: figures_JCIM/regenerated/Figure_<manuscript number>.png. No MD, no training; about 2 min on a laptop.

The plotting code is the code that drew each figure, left unchanged in its original place. Each group runs in its own
process, because the scripts set matplotlib state when they are imported. Where a coauthor edited a figure after it was
drawn (a panel title, a removed label), the same literal source replacements that carried those edits into the
submitted figure are applied (merge_figures.py), so a regenerated figure can differ from the submitted one only in
layout. figures_JCIM/submitted/ holds the figures exactly as submitted, for comparison.

Not regenerated here (see README.md): schematic figures (1, 2, 6, S2, S3, S15); Figures 4 and 9, whose final
renders were made in PyMOL by a coauthor from the structures in pdb_states/ (pymol_render.py renders the same
structures); Figure S14 (stability controls, not in this package); Figure S16 and Table S7 (bias reconstruction by a
coauthor, not in this package).
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REV = ROOT / 'Paper A/Draft/Revised_2026-10-28'
MERGE = ROOT / 'Paper A/Draft/Merge_2026-11-27'
DEST = ROOT / 'figures_JCIM/regenerated'

# file written by the original script -> manuscript number
NAMES = {
    'legacy': {'Figure_2.png': 'Figure_3', 'Figure_3.png': 'Figure_S1', 'Figure_S1.png': 'Figure_S4',
               'Figure_4.png': 'Figure_S7', 'Figure_S9.png': 'Figure_S8', 'corrected/Figure_5_all_paths.png': 'Figure_S6'},
    'ms': {'Figure_5.png': 'Figure_5', 'Figure_S14.png': 'Figure_S9', 'Figure_7.png': 'Figure_S10',
           'Figure_S15.png': 'Figure_S11', 'Figure_S19.png': 'Figure_S5'},
    'policy': {'Figure_9.png': 'Figure_7'},
    'events': {'Figure_events.png': 'Figure_8'},
    'pymol': {'Figure_S17.png': 'Figure_S12'},
    's13': {'Figure_S13.png': 'Figure_S13'},
}


# Label edits made by a coauthor in the submitted figures, applied as literal source replacements (each must match
# exactly once). They change units, titles and axis labels only, never the data.
FIG3_S7_S8 = [  # Figure 3: potentials in kcal/mol (1 kcal = 4.184 kJ), as in the text; S7 and S8: axis label and title
    ('s1.background_U(x) for x in xx]', 's1.background_U(x)/4.184 for x in xx]'),
    ("ylabel='Potential (kJ mol⁻¹)')", "ylabel='Potential (kcal mol⁻¹)')"),
    ('U=np.array([[s2.background_U(x,y) for x in xs] for y in xs])',
     'U=np.array([[s2.background_U(x,y) for x in xs] for y in xs])/4.184'),
    ("colorbar(im,ax=axs[1,0],label='Potential (kJ mol⁻¹)'", "colorbar(im,ax=axs[1,0],label='Potential (kcal mol⁻¹)'"),
    ("xlabel='Mg–donor distance (Å)'", "xlabel='Mg–O distance (Å)'"),
    ("title='b  Logged GDP donors'", "title='b  GDP oxygen distances'")]
FIG7 = [  # Figure 7: panel titles, y labels and the CV2 range of the submitted figure
    ("spec = [('cv1', 'a  CV1, Pi release: Mg–P (Å)', [7.4, 13.0], (2.5, 16)), ('cv2', 'b  CV2, competing donors', [0.3], (-0.05, 1.2)),\n"
     "            ('cv3', 'c  CV3, Thr35 release: Mg–OG1 (Å)', [3.5], (1.5, 8)), ('cn', 'd  Mg–water coordination number', [3.5], (1.5, 4.4))]",
     "spec = [('cv1', 'a  Phosphate separation', [7.4, 13.0], (2, 16), 'Mg–P distance (Å)'),\n"
     "            ('cv2', 'b  Competing oxygens', [0.3], (0, 0.33), 'Competing-oxygen score'),\n"
     "            ('cv3', 'c  Thr35 separation', [3.5], (1.8, 8), 'Mg–Thr35 OG1 distance (Å)'),\n"
     "            ('cn', 'd  Water coordination', [3.5], (1.5, 4.5), 'Mg–water coordination number')]"),
    ('for ax, (k, ti, lines, yl) in zip(axs.flat, spec):', 'for ax, (k, ti, lines, yl, ylab) in zip(axs.flat, spec):'),
    ("ax.set_title(ti, loc='left'); ax.set_ylim(*yl);", "ax.set_title(ti, loc='left'); ax.set_ylim(*yl); ax.set_ylabel(ylab);")]
FIG8 = [("'Pi leaves the first shell (Mg–P ≥ 4.5 Å)'", "'Mg–P ≥ 4.5 Å'")]


def part(name, out):
    sys.path[:0] = [str(REV), str(MERGE), str(ROOT / 'reproducibility')]
    from merge_figures import load, TARGETED, RUNS12
    if name == 'legacy':
        # as regen_legacy_figures.py: the 6 Oct style and panel titles, the builder's figures, then the recovery figures
        import figstyle
        figstyle.apply()
        import matplotlib.axes as maxes
        titles = {'Mg_P': 'a  Mg–P', 'CN_water': 'b  Continuous water coordination', 'Mg_Thr35': 'c  Mg–Thr35',
                  'Mg_O1A': 'd  Mg–GDP O1A', 'a  All-path mean ± population SD': 'a  Mg–P',
                  'b  All-path mean ± population SD': 'b  Mg–O3B', 'c  All-path mean ± population SD': 'c  Continuous Cw (not a count)',
                  'd  Any-time criterion attainment; 95% Wilson CI': 'd  Any-time attainment (95% CI)'}
        orig = maxes.Axes.set_title
        maxes.Axes.set_title = lambda self, label, *a, **k: orig(self, titles.get(label, label), *a, **k)
        B = load(REV / 'build_revision.py', 'build_revision', out, FIG3_S7_S8)
        B.FIG = out
        B.figures()
        from analyze_paths import run_ablation
        for sub in ('corrected', 'tables', 'reports'):
            (out / sub).mkdir(exist_ok=True)
        run_ablation(out)
    elif name == 'ms':
        ms = load(REV / 'ms_figures.py', 'ms_figures', out, TARGETED + RUNS12)
        ms.fig5(); ms.fig7(); ms.figS14(); ms.figS15(); ms.figS20()
    elif name == 'policy':
        pf = load(REV / 'policy_figures.py', 'policy_figures', out, FIG7)
        pf.fig9([('expert', pf.demos()), ('BC', pf.evals('eval'))])
    elif name == 'events':
        sf = load(REV / 'story_figures.py', 'story_figures', out, FIG8)
        sf.figure_events()
    elif name == 'pymol':
        cp = load(REV / 'compose_pymol.py', 'compose_pymol', out)
        cp.grid([('B0_learned_0_s2', 'a  No shell control (B0)'), ('P_learned_0_s1', 'b  Protein-only drive (P)'),
                 ('PG_learned_0_s1', 'c  Protein-distance + GDP coordination'), ('EW_learned_0_s2', 'd  Direct shell control (EW)')],
                'Figure_S17')
    elif name == 's13':
        sys.path.insert(0, str(HERE))
        import figure_S13
        figure_S13.main(out / 'Figure_S13.png')


if __name__ == '__main__':
    if len(sys.argv) == 3:                      # child process: one group into a scratch folder
        part(sys.argv[1], Path(sys.argv[2]))
        sys.exit(0)
    groups = sys.argv[1:] or list(NAMES)
    DEST.mkdir(parents=True, exist_ok=True)
    failed = []
    for g in groups:
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, __file__, g, tmp], cwd=ROOT)
            if r.returncode:
                failed.append(g)
                continue
            for src, dst in NAMES[g].items():
                shutil.copy(Path(tmp) / src, DEST / f'{dst}.png')
                print(f'{g:7s} {dst}')
    print('figures in', DEST.relative_to(ROOT), '' if not failed else f'; FAILED: {", ".join(failed)}')
    sys.exit(1 if failed else 0)
