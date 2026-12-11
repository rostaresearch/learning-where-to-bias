"""Prespecified analysis: paired (same seed) differences, bootstrap 95% CI (10,000 resamples). Seeds 0-11 (PLAN: n reduced 20 -> 12)."""
import json, glob, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; SEEDS = range(12)
d = collections.defaultdict(dict)
for f in glob.glob(str(HERE / 'runs' / '*.json')):
    r = json.loads(Path(f).read_text()); d[(r['expert'], r['arch'])][r['seed']] = r
rng = np.random.default_rng(20261005)


def ci(x):
    x = np.asarray(x); b = rng.choice(x, (10000, len(x))).mean(1)
    return [round(float(x.mean()), 4), round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)]


out = {'n_seeds_planned': 20, 'n_seeds_used': len(SEEDS), 'arms': {}, 'paired': {}}
for k, v in sorted(d.items()):
    s = [v[i] for i in SEEDS if i in v]
    out['arms']['/'.join(k)] = {'n': len(s), 'success_mean_ci': ci([x['success'] for x in s]),
                                'amp_rmse_mean_ci': ci([x['amp_rmse'] for x in s]), 'n_params': s[0]['n_params']}
for e in ('markov', 'escalate'):
    for a, b in (('tf_full', 'tf_masked'), ('tf_full', 'mlp'), ('tf_masked', 'mlp')):
        common = [i for i in SEEDS if i in d[(e, a)] and i in d[(e, b)]]
        out['paired'][f'{e}: {a} - {b}'] = {
            'n': len(common),
            'success_diff_ci': ci([d[(e, a)][i]['success'] - d[(e, b)][i]['success'] for i in common]),
            'amp_rmse_diff_ci': ci([d[(e, a)][i]['amp_rmse'] - d[(e, b)][i]['amp_rmse'] for i in common])}
# interaction: does history help more on the history-dependent expert?
common = [i for i in SEEDS if all(i in d[(e, a)] for e in ('markov', 'escalate') for a in ('tf_full', 'tf_masked'))]
out['paired']['interaction (escalate - markov) of (tf_full - tf_masked) success'] = {'n': len(common), 'ci': ci(
    [(d[('escalate', 'tf_full')][i]['success'] - d[('escalate', 'tf_masked')][i]['success'])
     - (d[('markov', 'tf_full')][i]['success'] - d[('markov', 'tf_masked')][i]['success']) for i in common])}
(HERE / 'analysis.json').write_text(json.dumps(out, indent=1))
for k, v in out['arms'].items(): print(k, v)
for k, v in out['paired'].items(): print(k, v)
