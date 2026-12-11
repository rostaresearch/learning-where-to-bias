"""Build the reviewer reproducibility package for the JCIM submission (manuscript and SI of 10 Dec 2026).

  python reproducibility/jcim_package_20261210/build_package.py submitted <JCIM review zip>   1. extract submitted figures
  python reproducibility/jcim_package_20261210/make_figures.py                               2. regenerate figures
  python reproducibility/jcim_package_20261210/build_package.py                               3. write the zip

Output: RasPi_JCIM_reproducibility_20261210.zip (+ .sha256) in the project root. Project-relative paths are kept, so
every script runs from the extracted folder. Results only: no manuscript text, drafts or document builders, and no
schematic figures. The final Ras policy is the 13-A run (mgcv3_pi13_20261013_01); the earlier 10-A run is left out.
Raw MD frames and OpenMM checkpoints are left out for size.
"""
import fnmatch
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOP = 'RasPi_JCIM_reproducibility_20261210'
OUT = ROOT / f'{TOP}.zip'
RUNS = 'reproducibility/runs'
REV = 'Paper A/Draft/Revised_2026-10-28'
SKIP_DIRS = {'__pycache__', 'frames', 'regen', 'qa', 'runs_smoke', 'runs_smoke2', '.git'}
SKIP_FILES = ['*.chk', '*.pyc', '*.lock', 'CAPTIONS*.md', 'TASK_STATUS.md', 'FOR_ARASH_*.md']   # internal notes

# (path relative to the project root, recurse?, extra file patterns to leave out)
INCLUDE = [
    # code: environments, agents, training, evaluation, CHARMM inputs
    ('src', True, ['src/figures/*']),
    ('reproducibility', False, ['build_*package*.py', 'TASK_STATUS.md', 'CAPTIONS_AND_MANUSCRIPT_CHANGES.md',
                                'MODEL_METHODS_DRAFT.md', 'issue_resolution_register.csv']),
    ('reproducibility/jcim_package_20261210', True, []),
    # analytical benchmarks (Figure 3, S1, S4, S5; Table S1)
    ('shared_and_support/scratch/transformer_1d_benchmark', True, []),
    ('shared_and_support/scratch/transformer_2d_benchmark', True, []),
    ('shared_and_support/scratch/ras_pathway_conservation', True, []),
    ('results_analytical_2d_n20', True, []),
    (f'{RUNS}/memory_ablation_20261005_01', True, []),
    (f'{RUNS}/recovery_20260924_03/code', True, []),
    (f'{RUNS}/recovery_20260924_03/tables', True, []),
    (f'{RUNS}/recovery_20260924_03/corrected', True, []),
    ('Paper A/Draft/Draft_by_Edina/data', True, []),
    # two-CV Ras policy (Section 3.2, Table S3, Figures S6-S8)
    ('results_protein_mcv', True, []),
    ('checkpoints', True, []),
    # targeted shell-repair runs (Section 3.3, Figures 4b-c, 5, S9-S12, Table S4) and the release-depth test (Table S5)
    (f'{RUNS}/shell_repair_pilot_20261005_01', True, ['*/figures/*.png', '*/figures/*.pdf', '*.cmd', '*.ps1']),
    (f'{RUNS}/pi_depth_check_20261013_01', True, []),
    # shell calibration (Table S2), serialized OpenMM system, GDP·Mg pose templates
    (f'{RUNS}/canonical_gate_20261005_01', True, []),
    (f'{RUNS}/model_20261003_setup_01', True, []),
    (f'{RUNS}/reference_resolution_20261003_01/repair2_4OBE/after_k0.npz', False, []),
    (f'{RUNS}/reference_resolution_20261003_01/repair2_6MBT/after_k0.npz', False, []),
    # final three-CV policy, 13-A release (Sections 3.4-3.5, Figures 7-9, S13, Table 2)
    (f'{RUNS}/mgcv3_pi13_20261013_01', True, []),
    # figure scripts and their inputs (structures, renders); no manuscript text or document builders
    *[(f'{REV}/{f}', False, []) for f in ('figstyle.py', 'build_revision.py', 'ms_figures.py', 'policy_figures.py',
                                          'story_figures.py', 'compose_pymol.py', 'pymol_render.py')],
    ('reproducibility/runs/reference_long_20261003_01/controls/4OBE_rep1/frames/450.npz', False, []),   # reference frame that ms_figures.py loads on import
    (f'{REV}/policy_summary.json', False, []),               # read by verify_results.py
    (f'{REV}/inputs', True, []),
    (f'{REV}/pdb_states', True, []),
    (f'{REV}/figures/pymol', True, []),
    ('Paper A/Draft/Merge_2026-11-27/merge_figures.py', False, []),
    ('figures_JCIM', True, []),
]

# submitted figures: order in the document -> manuscript number; None = schematic, left out
MAIN_SCHEMATIC = {1: 'Figure_1', 2: 'Figure_2', 6: 'Figure_6', 10: 'TOC'}
SI_SCHEMATIC = {2, 3, 15}


def submitted(review_zip):
    """Extract the figures as submitted (manuscript and SI docx in the coauthor's review zip) into figures_JCIM/submitted."""
    dest = ROOT / 'figures_JCIM/submitted'
    dest.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(review_zip)
    for doc, si in (('Manuscript_JCIM.docx', False), ('Supporting_Information.docx', True)):
        d = zipfile.ZipFile(io.BytesIO(z.read(doc)))
        x = d.read('word/document.xml').decode('utf8')
        rels = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', d.read('word/_rels/document.xml.rels').decode('utf8')))
        order = []
        for rid in re.findall(r'r:embed="(rId\d+)"', x):
            if rels[rid] not in order:
                order.append(rels[rid])
        for k, target in enumerate(order, 1):
            if si:
                if k in SI_SCHEMATIC:
                    continue
                name = f'Figure_S{k}'
            else:
                if k in MAIN_SCHEMATIC:
                    continue
                name = f'Figure_{k}'
            (dest / f'{name}.png').write_bytes(d.read('word/' + target))
            print('submitted', name)


def collect():
    files = []
    for rel, recurse, skip in INCLUDE:
        p = ROOT / rel
        if p.is_file():
            files.append(p)
            continue
        if not p.is_dir():
            raise FileNotFoundError(rel)
        for f in (p.rglob('*') if recurse else p.glob('*')):
            r = f.relative_to(ROOT).as_posix()
            if (f.is_file() and not any(fnmatch.fnmatch(f.name, s) for s in SKIP_FILES)
                    and not (set(f.relative_to(ROOT).parts[:-1]) & SKIP_DIRS)
                    and not any(fnmatch.fnmatch(f.name, s) or fnmatch.fnmatch(r, s) for s in skip)):
                files.append(f)
    return sorted(set(files))


def build():
    files = collect()
    manifest = []
    with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(ROOT / 'README.md', f'{TOP}/README.md')
        z.write(HERE / 'requirements.txt', f'{TOP}/requirements.txt')
        z.write(ROOT / 'LICENSE', f'{TOP}/LICENSE')
        for f in files:
            rel = f.relative_to(ROOT).as_posix()
            z.write(f, f'{TOP}/{rel}')
            manifest.append({'path': rel, 'bytes': f.stat().st_size, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()})
        z.writestr(f'{TOP}/MANIFEST.json', json.dumps(manifest, indent=1))
    total = sum(m['bytes'] for m in manifest)
    print(f'{len(files)} files, {total / 1e6:.0f} MB unpacked, {OUT.stat().st_size / 1e6:.0f} MB zipped -> {OUT.name}')
    (ROOT / (OUT.name + '.sha256')).write_text(hashlib.sha256(OUT.read_bytes()).hexdigest() + '  ' + OUT.name + '\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['submitted']:
        submitted(sys.argv[2])
    else:
        build()
