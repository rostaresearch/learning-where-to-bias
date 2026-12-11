"""Run an unchanged src/ script against the pi13 environment of this folder.

  python reproducibility/runs/mgcv3_pi13_20261013_01/launch.py <script in src/> [script arguments]

The scripts in src/ import `env_protein_mgcv3`. This launcher puts code/ (the 13-Å copy) ahead of src/ on the module
path, so the same collection, training and evaluation code runs with the deeper release target, and nothing in src/
is edited. It refuses to continue unless the loaded environment is the pi13 copy with the 13.5-Å target.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / 'src'

if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.path[:0] = [str(HERE / 'code'), str(SRC)]
    import env_protein_mgcv3 as E
    assert Path(E.__file__).resolve().parent == HERE / 'code', f'wrong environment module: {E.__file__}'
    assert E.TARGET_CV1_A == 13.5 and E.TARGET_CV1_RADIUS_A == 0.5, (E.TARGET_CV1_A, E.TARGET_CV1_RADIUS_A)
    print(f'[pi13] env {E.__file__}; Pi target {E.TARGET_CV1_A} A, success at >= {E.TARGET_CV1_A - E.TARGET_CV1_RADIUS_A} A, '
          f'max {E.MAX_ACTIONS_PER_EPISODE} actions', flush=True)
    script = SRC / sys.argv[1]
    if sys.argv[1] == '--check':
        sys.exit(0)
    sys.argv = [str(script)] + sys.argv[2:]
    runpy.run_path(str(script), run_name='__main__')
