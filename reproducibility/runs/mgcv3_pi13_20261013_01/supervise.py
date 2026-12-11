"""Run the 13-Å repeat to completion, restarting any step that dies (every step is resumable per seed).

Chain: 12 expert demonstrations (seeds 1000-1011) -> assemble -> behavior cloning (80 epochs) -> greedy evaluation on
seeds 5000-5007, each success followed by 1 ns with all bias removed. Same seeds, epochs and scripts as the 10-Å run
(mgcv3_20261006_01); only the release target differs. Everything is written inside this folder.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
PY = sys.executable
CK = RUN / 'checkpoints'
LOG = RUN / 'supervise.log'


def log(msg):
    with open(LOG, 'a') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')


def run_until(name, args, done, logfile, max_tries=10):
    for k in range(max_tries):
        if done():
            log(f'{name}: complete'); return True
        log(f'{name}: attempt {k + 1}')
        with open(RUN / logfile, 'a') as out:
            rc = subprocess.run([PY, str(RUN / 'launch.py')] + args, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                env={**os.environ, 'PYTHONUNBUFFERED': '1'}).returncode
        log(f'{name}: exit code {rc}')
        time.sleep(20)
    ok = done(); log(f'{name}: complete' if ok else f'{name}: gave up'); return ok


def n(folder, pattern):
    return len(list((RUN / folder).glob(pattern)))


if __name__ == '__main__':
    CK.mkdir(exist_ok=True)
    log('supervisor start')
    ok = run_until('expert demos', ['collect_mgcv3_demos.py', '--seeds', '1000-1011', '--out', str(CK / 'demos')],
                   lambda: n('checkpoints/demos', 'demo_s*.pkl') >= 12, 'demos.log')
    ok = ok and run_until('assemble demos', ['collect_mgcv3_demos.py', '--assemble', '--out', str(CK / 'demos')],
                          lambda: (CK / 'demos.pkl').exists(), 'demos.log', 3)
    ok = ok and run_until('BC training', ['train_mgcv3_bc.py', '--skip-collect', '--demo-cache', str(CK / 'demos.pkl'),
                                          '--out', str(CK / 'transformer_bc.pt'), '--bc-epochs', '80', '--eval', '0',
                                          '--max-actions', '80'],
                          lambda: (CK / 'transformer_bc.pt').exists(), 'train_bc.log', 3)
    ok = ok and run_until('BC eval', ['eval_mgcv3.py', '--ckpt', str(CK / 'transformer_bc.pt'), '--seeds', '5000-5007',
                                      '--bias-off-ps', '1000', '--out', str(RUN / 'eval')],
                          lambda: n('eval', 'eval_s*.json') >= 8, 'eval.log')
    log('ALL DONE' if ok else 'STOPPED: a step did not complete')
