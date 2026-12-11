"""
DAgger (Dataset Aggregation) training for the Transformer policy on the 2D env.

Mechanics:
  0) seed dataset = N hand-policy demos (deterministic / lightly-jittered)
  1) BC-pretrain the agent on the dataset
  2) loop K iterations:
       a) roll out the *current* agent for E episodes (with mild noise so we
          actually visit states the agent would land in)
       b) at every visited state, ASK THE EXPERT (hand policy) what action
          it would take. Use *those* actions as the training labels for the
          visited states.
       c) append (visited_states, expert_labels) to the dataset
       d) retrain the agent on the aggregated dataset for a small number
          of epochs
       e) evaluate (greedy) success rate; log

This addresses the failure mode of vanilla BC: BC sees only states the
expert visits, then at deployment lands in slightly different states and
its mistakes compound. DAgger covers those compounding-error states by
construction.

Usage:
  python train_dagger.py --agent transformer --iters 8 --episodes-per-iter 20
"""
import os, json, argparse, csv, time
import numpy as np
import torch
import torch.nn as nn

from env import (Env2D, ACTION_LOW, ACTION_HIGH, ACTION_DIM, STATE_DIM,
                 MAX_ACTIONS_PER_EPISODE)
from agents import MLPAgent, TransformerAgent
import surface as S
from train import (collect_demos, bc_pretrain, agent_mu, scale_action,
                   unscale_action, pad_batch)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


import os as _os
EXPERT_AMP = float(_os.environ.get("EXPERT_AMP", "12.0"))   # pathway-preservation:
# a gentler expert (smaller amp) deposits less bias, so the cloned policy
# preserves the reactive route better. Default 12 = original (barrier-height).


def expert_action_from_pos(pos, amp=EXPERT_AMP, sigma=0.6, offset=0.6):
    """Deterministic hand-policy action at a given particle position.
    Identical to sanity_handpolicy.hand_action but state-driven, so we can
    label any state encountered during rollout — not just env.pos."""
    direction = pos - S.TARGET
    d = float(np.linalg.norm(direction))
    unit = direction / d if d > 1e-3 else np.array([1.0, 0.0])
    bx, by = pos + offset * unit
    bx = float(np.clip(bx, S.BOX_LOW, S.BOX_HIGH))
    by = float(np.clip(by, S.BOX_LOW, S.BOX_HIGH))
    return np.array([bx, by, amp, np.log(sigma)], dtype=np.float32)


def rollout_and_relabel(env, agent, max_T, action_jitter_std=0.05):
    """Roll out the CURRENT policy with mild Gaussian noise. At every state
    visited, compute what the EXPERT would do, and store that as the label.
    Return a demo-shaped dict ready to be appended to the aggregated set."""
    env.reset()
    states     = []
    prev_acts  = []
    prev_rews  = []
    expert_acts_norm = []
    last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
    last_reward = 0.0
    info = {"reached": False}
    for t in range(max_T):
        state = env.observe()
        states.append(state)
        prev_acts.append(last_action_norm.copy())
        prev_rews.append([last_reward])

        # --- expert label at this state ---
        expert_a_real = expert_action_from_pos(env.pos)
        expert_acts_norm.append(scale_action(expert_a_real).astype(np.float32))

        # --- current policy action with small noise (so we see varied states) ---
        h_s = torch.from_numpy(np.array(states,     dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_a = torch.from_numpy(np.array(prev_acts,  dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_r = torch.from_numpy(np.array(prev_rews,  dtype=np.float32)).unsqueeze(0).to(DEVICE)
        lengths = torch.tensor([t+1], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            mu = agent_mu(agent, h_s, h_a, h_r, lengths)
        a_norm = mu.cpu().numpy()[0]
        if action_jitter_std > 0:
            a_norm = a_norm + action_jitter_std * np.random.randn(ACTION_DIM)
        a_norm = np.clip(a_norm, -1.0, 1.0).astype(np.float32)

        a_real = unscale_action(a_norm)
        _, r, done, info = env.step(a_real)
        last_action_norm = a_norm
        last_reward = float(r)
        if done:
            break

    return {
        "states":       np.array(states, dtype=np.float32),
        "prev_acts":    np.array(prev_acts, dtype=np.float32),
        "prev_rews":    np.array(prev_rews, dtype=np.float32),
        "actions_norm": np.array(expert_acts_norm, dtype=np.float32),
        "T":            len(states),
        "reached":      bool(info.get("reached", False)),
        "final_d":      env.distance_to_target(),
    }


def evaluate(env, agent, n_episodes=30, greedy=True):
    """Greedy (or lightly-stochastic) evaluation. Returns summary dict."""
    successes = 0
    final_ds = []
    rewards  = []
    Ts       = []
    for ep in range(n_episodes):
        env.reset()
        states    = []
        prev_acts = []
        prev_rews = []
        last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
        last_reward = 0.0
        ep_reward = 0.0
        info = {"reached": False}
        for t in range(MAX_ACTIONS_PER_EPISODE):
            states.append(env.observe())
            prev_acts.append(last_action_norm.copy())
            prev_rews.append([last_reward])
            h_s = torch.from_numpy(np.array(states,    dtype=np.float32)).unsqueeze(0).to(DEVICE)
            h_a = torch.from_numpy(np.array(prev_acts, dtype=np.float32)).unsqueeze(0).to(DEVICE)
            h_r = torch.from_numpy(np.array(prev_rews, dtype=np.float32)).unsqueeze(0).to(DEVICE)
            lengths = torch.tensor([t+1], dtype=torch.long, device=DEVICE)
            with torch.no_grad():
                if greedy:
                    a_norm = agent_mu(agent, h_s, h_a, h_r, lengths).cpu().numpy()[0]
                else:
                    a, _, _ = agent.act(h_s, h_a, h_r, lengths, training=True)
                    a_norm = a.cpu().numpy()[0]
            a_norm = np.clip(a_norm, -1.0, 1.0).astype(np.float32)
            a_real = unscale_action(a_norm)
            _, r, done, info = env.step(a_real)
            ep_reward += r
            last_action_norm = a_norm
            last_reward = float(r)
            if done:
                break
        successes += int(info.get("reached", False))
        final_ds.append(env.distance_to_target())
        rewards.append(ep_reward)
        Ts.append(t + 1)
    return {
        "success_rate":  successes / n_episodes,
        "mean_final_d":  float(np.mean(final_ds)),
        "mean_reward":   float(np.mean(rewards)),
        "mean_T":        float(np.mean(Ts)),
        "n":             n_episodes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent",            choices=["mlp", "transformer"], default="transformer")
    parser.add_argument("--seed-demos",       type=int, default=120)
    parser.add_argument("--seed-bc-epochs",   type=int, default=80)
    parser.add_argument("--iters",            type=int, default=10)
    parser.add_argument("--episodes-per-iter", type=int, default=25)
    parser.add_argument("--retrain-epochs",   type=int, default=15)
    parser.add_argument("--eval-episodes",    type=int, default=40)
    parser.add_argument("--lr",               type=float, default=1e-3)
    parser.add_argument("--seed",             type=int, default=0)
    parser.add_argument("--tag",              default="dagger")
    parser.add_argument("--out-dir",          default="results")
    parser.add_argument("--action-jitter",    type=float, default=0.05)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out = os.path.join(args.out_dir, f"{args.agent}_{args.tag}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    env = Env2D(rng=np.random.default_rng(args.seed))
    if args.agent == "mlp":
        agent = MLPAgent(STATE_DIM, ACTION_DIM).to(DEVICE)
    else:
        agent = TransformerAgent(STATE_DIM, ACTION_DIM,
                                  max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    n_params = sum(p.numel() for p in agent.parameters())
    print(f"DAgger  agent={args.agent}  device={DEVICE}  params={n_params}")

    # ---------- seed dataset: hand-policy demos ----------
    print(f"\n[seed] collecting {args.seed_demos} hand-policy demos...")
    demos = collect_demos(env, n_episodes=args.seed_demos,
                          rng=np.random.default_rng(args.seed + 999),
                          jitter_amp=0.8, jitter_sigma=0.08, jitter_offset=0.08)
    print(f"[seed] BC-pretraining on {sum(d['T'] for d in demos)} timesteps...")
    bc_pretrain(agent, demos, optimizer, epochs=args.seed_bc_epochs)
    with torch.no_grad():
        agent.log_std.fill_(-1.5)

    log = []
    t0 = time.time()

    # initial eval (after seed BC, before any DAgger)
    e0 = evaluate(env, agent, n_episodes=args.eval_episodes, greedy=True)
    print(f"\n[iter  0] (seed BC only)  success={e0['success_rate']:.3f}  "
          f"reward={e0['mean_reward']:+.1f}  final_d={e0['mean_final_d']:.3f}  "
          f"T={e0['mean_T']:.1f}  elapsed={time.time()-t0:.1f}s")
    log.append({"iter": 0, "n_demos": sum(d["T"] for d in demos), **e0})

    # ---------- DAgger iterations ----------
    for it in range(1, args.iters + 1):
        # (a) roll out current agent, (b) label with expert
        new_demos = []
        n_reached_during = 0
        for _ in range(args.episodes_per_iter):
            d = rollout_and_relabel(env, agent, MAX_ACTIONS_PER_EPISODE,
                                     action_jitter_std=args.action_jitter)
            n_reached_during += int(d["reached"])
            new_demos.append(d)
        demos.extend(new_demos)
        # (c) retrain on aggregated dataset
        bc_pretrain(agent, demos, optimizer, epochs=args.retrain_epochs)
        # (d) eval
        e = evaluate(env, agent, n_episodes=args.eval_episodes, greedy=True)
        rec = {"iter": it, "n_demos": sum(d["T"] for d in demos),
                "rollout_success": n_reached_during / args.episodes_per_iter,
                **e}
        log.append(rec)
        print(f"[iter {it:2d}] rollout_success={rec['rollout_success']:.2f}  "
              f"eval_success={e['success_rate']:.3f}  "
              f"reward={e['mean_reward']:+.1f}  final_d={e['mean_final_d']:.3f}  "
              f"T={e['mean_T']:.1f}  "
              f"|D|={rec['n_demos']}  "
              f"elapsed={time.time()-t0:.1f}s")

    # ---------- save log + checkpoint ----------
    with open(os.path.join(out, "log.csv"), "w", newline="") as f:
        keys = list(log[0].keys())
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(log)
    torch.save(agent.state_dict(), os.path.join(out, "agent.pt"))
    print(f"\nDone. Wrote {out}/")


if __name__ == "__main__":
    main()
