"""One DAgger round for the 3-CV policy (8 Oct 2026), mirroring train_mgcv_dagger.py.

Roll out the CURRENT (BC) policy with mild action noise, label every visited state with the UNCHANGED expert
(hand_action_norm), aggregate with the 12 expert demos, fine-tune the BC checkpoint. Rollouts are saved one file per
seed (resumable; seeds can be split across machines); --retrain runs the aggregation + fine-tune. Evaluation is done
with eval_mgcv3.py on the same seeds as the BC policy (paired comparison).

  PYTHONPATH=src python src/train_mgcv3_dagger.py --rollouts 10101-10106     # policy rollouts + expert labels
  PYTHONPATH=src python src/train_mgcv3_dagger.py --retrain                  # aggregate + fine-tune -> checkpoint
"""
import argparse, glob, json, os, pickle
import numpy as np
import torch

from env_protein_mgcv3 import ProteinMgCV3Env, hand_action_norm, STATE_DIM, ACTION_DIM, MAX_ACTIONS_PER_EPISODE
from agents import TransformerAgent
from train import bc_pretrain, agent_mu, DEVICE


def rollout_and_relabel(env, agent, seed, noise_std):
    env.rng = np.random.default_rng(seed); rng = np.random.default_rng(seed + 7); env.reset()
    S, A, R, Y, info = [], [], [], [], {'reached': False}
    last_a = np.zeros(ACTION_DIM, np.float32); last_r = 0.0
    for t in range(MAX_ACTIONS_PER_EPISODE):
        S.append(env.observe()); A.append(last_a.copy()); R.append([last_r]); Y.append(hand_action_norm(env))
        tens = [torch.from_numpy(np.array(x, np.float32)).unsqueeze(0).to(DEVICE) for x in (S, A, R)]
        with torch.no_grad():
            mu = agent_mu(agent, *tens, torch.tensor([t + 1], device=DEVICE)).cpu().numpy()[0]
        a = np.clip(mu + noise_std * rng.standard_normal(ACTION_DIM), -1, 1).astype(np.float32)
        _, r, done, info = env.step(a)
        last_a, last_r = a, float(r)
        if done:
            break
    demo = {'states': np.array(S, np.float32), 'prev_acts': np.array(A, np.float32), 'prev_rews': np.array(R, np.float32),
            'actions_norm': np.array(Y, np.float32), 'T': len(S)}
    return demo, bool(info.get('reached', False)), {k: float(info[k]) for k in ('cv1', 'cv2', 'cv3', 'cn')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rollouts', default='10101-10106')
    ap.add_argument('--retrain', action='store_true')
    ap.add_argument('--noise', type=float, default=0.05)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--bc-checkpoint', default='checkpoints/transformer_mgcv3_bc.pt')
    ap.add_argument('--demo-cache', default='checkpoints/mgcv3_demos.pkl')
    ap.add_argument('--roll-dir', default='checkpoints/mgcv3_dagger_rollouts')
    ap.add_argument('--out', default='checkpoints/transformer_mgcv3_dagger.pt')
    a = ap.parse_args()
    os.makedirs(a.roll_dir, exist_ok=True)
    agent = TransformerAgent(STATE_DIM, ACTION_DIM, max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    agent.load_state_dict(torch.load(a.bc_checkpoint, map_location=DEVICE, weights_only=True))
    if not a.retrain:
        agent.eval(); env = ProteinMgCV3Env(verbose=False)
        lo, hi = (int(x) for x in a.rollouts.split('-'))
        for seed in range(lo, hi + 1):
            fn = os.path.join(a.roll_dir, f'rollout_s{seed}.pkl')
            if os.path.exists(fn):
                print('done already:', fn); continue
            demo, reached, fin = rollout_and_relabel(env, agent, seed, a.noise)
            pickle.dump({'seed': seed, 'demo': demo, 'policy_reached': reached, 'final': fin}, open(fn, 'wb'))
            print(f'[rollout s{seed}] T={demo["T"]} policy_reached={reached} final={fin}', flush=True)
        return
    with open(a.demo_cache, 'rb') as f:
        demos, exp_reached = pickle.load(f)
    rolls = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(os.path.join(a.roll_dir, 'rollout_s*.pkl')))]
    data = demos + [r['demo'] for r in rolls]
    print(f'aggregate: {len(demos)} expert demos + {len(rolls)} relabelled policy rollouts = '
          f'{sum(d["T"] for d in data)} labelled states')
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    agent.train(); bc_pretrain(agent, data, opt, epochs=a.epochs)
    with torch.no_grad():
        agent.log_std.fill_(-1.5)
    torch.save(agent.state_dict(), a.out)
    json.dump({'expert_demos': len(demos), 'expert_success': int(sum(exp_reached)),
               'rollouts': [{'seed': r['seed'], 'T': r['demo']['T'], 'policy_reached': r['policy_reached'], 'final': r['final']}
                            for r in rolls], 'epochs': a.epochs, 'noise': a.noise, 'checkpoint': a.out},
              open(os.path.splitext(a.out)[0] + '_log.json', 'w'), indent=1)
    print('saved', a.out)


if __name__ == '__main__':
    main()
