"""Controlled test of whether Transformer history matters (T14), 2-D analytical benchmark.

Prespecified design (5 Oct 2026, before any run):
  Architectures (same BC + DAgger recipe as results_analytical_2d_n20):
    tf_full   : TransformerAgent v1, full causal history (published model)
    tf_masked : IDENTICAL network and parameter count; every token attends only to itself,
                previous action/reward inputs zeroed and positional index fixed -> Markovian
    mlp       : MLPAgent (published baseline)
  Experts:
    markov    : published hand policy (hill 0.6 nm behind particle, amp 12 kJ/mol) - depends only on
                the current, fully observed position
    escalate  : same placement, but amplitude escalates with the number of consecutive previous actions
                whose progress was < 0.1 nm (amp = 10 + 5*n_stuck, max 20; chosen so expert success
                (0.79/100 eps) matches the markov expert (0.81) - selected on expert success only, before training). The accumulated bias is not in
                the observation, so the correct action requires episode history.
  20 training seeds each (seed k shared across arms -> identical demo RNG and env RNG streams).
  Primary outcome: final greedy success over 60 evaluation episodes (training seed = unit).
  Secondary: amplitude-imitation RMSE on 30 held-out expert episodes (normalized action units).
  Inference: paired (same seed) differences tf_full - tf_masked, bootstrap 95% CI, 10,000 resamples.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'src'))
os.environ['CUDA_VISIBLE_DEVICES'] = ''


def build(arch):
    import torch
    from agents import MLPAgent, TransformerAgent
    from env import STATE_DIM, ACTION_DIM, MAX_ACTIONS_PER_EPISODE

    class MaskedTransformer(TransformerAgent):
        def _encode(self, hs, ha, hr, lengths):
            B, T, _ = hs.shape
            x = self.state_proj(hs) + self.action_proj(torch.zeros_like(ha)) + self.reward_proj(torch.zeros_like(hr))
            x = x + self.pos_embed(torch.zeros(T, dtype=torch.long, device=x.device)).unsqueeze(0)
            only_self = ~torch.eye(T, dtype=torch.bool, device=x.device)
            h = self.encoder(x, mask=only_self)
            return h[torch.arange(B), (lengths - 1).clamp(min=0)]

    if arch == 'mlp':
        return MLPAgent(STATE_DIM, ACTION_DIM)
    cls = TransformerAgent if arch == 'tf_full' else MaskedTransformer
    return cls(STATE_DIM, ACTION_DIM, max_seq_len=MAX_ACTIONS_PER_EPISODE + 1)


class Expert:
    """Stateful per-episode expert; label(pos, d_history) uses only quantities the expert may know."""
    def __init__(self, kind):
        self.kind = kind

    def action(self, pos, dist_history):
        import surface as S
        direction = pos - S.TARGET
        d = float(np.linalg.norm(direction))
        unit = direction / d if d > 1e-3 else np.array([1.0, 0.0])
        bx, by = np.clip(pos + 0.6 * unit, S.BOX_LOW, S.BOX_HIGH)
        if self.kind == 'markov':
            amp = 12.0
        else:
            stuck = 0
            for a, b in zip(dist_history[-2::-1], dist_history[:0:-1]):   # walk back over (d_{k-1}, d_k)
                if a - b < 0.1:
                    stuck += 1
                else:
                    break
            amp = min(20.0, 10.0 + 5.0 * stuck)
        return np.array([bx, by, amp, np.log(0.6)], dtype=np.float32)


def episode(env, agent, expert, max_T, mode, rng, jitter=0.05):
    """mode: 'expert' (expert acts, jittered placement), 'dagger' (agent acts, expert labels), 'greedy'."""
    import torch
    from train import scale_action, unscale_action, agent_mu
    env.reset()
    S_, A_, R_, L_ = [], [], [], []
    last_a = np.zeros(4, np.float32); last_r = 0.0; dist = [env.distance_to_target()]; info = {'reached': False}
    for t in range(max_T):
        S_.append(env.observe()); A_.append(last_a.copy()); R_.append([last_r])
        label = scale_action(expert.action(env.pos.copy(), dist)).astype(np.float32); L_.append(label)
        if mode == 'expert':
            a = label.copy(); a[:2] += 0.02 * rng.standard_normal(2)
        else:
            with torch.no_grad():
                a = agent_mu(agent, torch.tensor(np.array([S_])), torch.tensor(np.array([A_])),
                             torch.tensor(np.array([R_]), dtype=torch.float32), torch.tensor([t + 1])).numpy()[0]
            if mode == 'dagger':
                a = a + jitter * rng.standard_normal(4)
        a = np.clip(a, -1, 1).astype(np.float32)
        _, r, done, info = env.step(unscale_action(a))
        dist.append(env.distance_to_target()); last_a = a; last_r = float(r)
        if done:
            break
    return {'states': np.array(S_, np.float32), 'prev_acts': np.array(A_, np.float32),
            'prev_rews': np.array(R_, np.float32), 'actions_norm': np.array(L_, np.float32), 'T': len(S_),
            'reached': bool(info.get('reached', False))}


def run(job):
    arch, kind, seed, cfg = job
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
    from env import Env2D, MAX_ACTIONS_PER_EPISODE as T
    import train
    train.print = lambda *a, **k: None
    train.DEVICE = torch.device('cpu')   # force CPU (GPU reserved for MD)
    from train import bc_pretrain, agent_mu
    rng = np.random.default_rng(seed + 999)
    env = Env2D(rng=np.random.default_rng(seed)); expert = Expert(kind)
    agent = build(arch); opt = torch.optim.Adam(agent.parameters(), lr=1e-3, eps=1e-5)
    t0 = time.time()
    demos = [episode(env, None, expert, T, 'expert', rng) for _ in range(cfg['seed_demos'])]
    expert_success = float(np.mean([d['reached'] for d in demos]))
    bc_pretrain(agent, demos, opt, epochs=cfg['bc_epochs'])
    for _ in range(cfg['iters']):
        demos += [episode(env, agent, expert, T, 'dagger', rng) for _ in range(cfg['eps_per_iter'])]
        bc_pretrain(agent, demos, opt, epochs=cfg['retrain_epochs'])
    eval_env = Env2D(rng=np.random.default_rng(10_000 + seed))
    success = float(np.mean([episode(eval_env, agent, expert, T, 'greedy', rng)['reached'] for _ in range(cfg['eval'])]))
    held = [episode(Env2D(rng=np.random.default_rng(20_000 + seed + k)), None, expert, T, 'expert', np.random.default_rng(k))
            for k in range(30)]
    err = []
    with torch.no_grad():
        for d in held:
            for t in range(d['T']):
                mu = agent_mu(agent, torch.tensor(d['states'][None, :t + 1]), torch.tensor(d['prev_acts'][None, :t + 1]),
                              torch.tensor(d['prev_rews'][None, :t + 1]), torch.tensor([t + 1])).numpy()[0]
                err.append(mu[2] - d['actions_norm'][t, 2])
    res = {'arch': arch, 'expert': kind, 'seed': seed, 'success': success, 'amp_rmse': float(np.sqrt(np.mean(np.square(err)))),
           'expert_demo_success': expert_success, 'n_params': sum(p.numel() for p in agent.parameters()), 'wall_s': time.time() - t0}
    (HERE / 'runs').mkdir(exist_ok=True)
    (HERE / 'runs' / f'{kind}_{arch}_s{seed}.json').write_text(json.dumps(res))
    print(json.dumps(res), flush=True)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=20); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    cfg = dict(seed_demos=80, bc_epochs=80, iters=8, eps_per_iter=20, retrain_epochs=15, eval=60)
    if a.smoke:
        cfg = dict(seed_demos=4, bc_epochs=2, iters=1, eps_per_iter=2, retrain_epochs=1, eval=3)
    (HERE / 'config.json').write_text(json.dumps({'cfg': cfg, 'seeds': a.seeds}, indent=1))
    jobs = [(arch, kind, s, cfg) for s in range(a.seeds) for kind in ('markov', 'escalate')
            for arch in ('tf_full', 'tf_masked', 'mlp')
            if a.smoke or not (HERE / 'runs' / f'{kind}_{arch}_s{s}.json').exists()]
    with Pool(a.workers) as p:
        p.map(run, jobs, chunksize=1)
