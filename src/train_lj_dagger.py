"""BC + DAgger pipeline for LJ13. Clone of train_protein_dagger.py with env swap."""
import os, json, argparse, csv, time, pickle
import numpy as np
import torch
import torch.nn as nn

from env_lj import (LJ13Env as ProteinEnv,   # alias for code reuse
                    ACTION_DIM, STATE_DIM, MAX_ACTIONS_PER_EPISODE,
                    ACTION_LOW, ACTION_HIGH, TARGET_RMSD_NM)
from agents import TransformerAgent, MLPAgent
from hand_policy_lj import hand_action_norm, real_to_norm
from train import bc_pretrain, agent_mu, pad_batch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def scale_action(a_real):
    a01 = (a_real - ACTION_LOW) / (ACTION_HIGH - ACTION_LOW)
    return (2.0 * a01 - 1.0).clip(-1.0, 1.0)


def unscale_action(a_norm):
    a01 = 0.5 * (a_norm + 1.0)
    return ACTION_LOW + a01 * (ACTION_HIGH - ACTION_LOW)


def collect_demo_episode(env, rng, jitter=True):
    env.reset()
    states     = []
    prev_acts  = []
    prev_rews  = []
    actions_norm = []
    last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
    last_reward = 0.0
    info = {"reached": False}
    for t in range(MAX_ACTIONS_PER_EPISODE):
        states.append(env.observe())
        prev_acts.append(last_action_norm.copy())
        prev_rews.append([last_reward])
        # Jittered hand policy for diversity
        if jitter:
            amp    = float(np.clip(1.3 + 0.15 * rng.standard_normal(), 0.3, 1.5))
            sigma  = float(np.clip(0.40 + 0.05 * rng.standard_normal(), 0.20, 0.50))
            offset = float(np.clip(0.4 + 0.10 * rng.standard_normal(), -0.8, 0.8))
        else:
            amp, sigma, offset = 1.3, 0.40, 0.4
        a = real_to_norm(amp, sigma, offset)
        actions_norm.append(a)
        _, r, done, info = env.step(a)
        last_action_norm = a
        last_reward = float(r)
        if done:
            break
    return {
        "states":       np.array(states,       dtype=np.float32),
        "prev_acts":    np.array(prev_acts,    dtype=np.float32),
        "prev_rews":    np.array(prev_rews,    dtype=np.float32),
        "actions_norm": np.array(actions_norm, dtype=np.float32),
        "T":            len(states),
        "reached":      bool(info["reached"]),
        "final_cv1":    env.current_cv1,   # = env.current_rmsd
    }


def rollout_and_relabel(env, agent, rng, action_jitter_std=0.05):
    env.reset()
    states     = []
    prev_acts  = []
    prev_rews  = []
    expert_acts_norm = []
    last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
    last_reward = 0.0
    info = {"reached": False}
    for t in range(MAX_ACTIONS_PER_EPISODE):
        states.append(env.observe())
        prev_acts.append(last_action_norm.copy())
        prev_rews.append([last_reward])
        expert_a = hand_action_norm(env.current_rmsd)
        expert_acts_norm.append(expert_a.astype(np.float32))

        h_s = torch.from_numpy(np.array(states,    dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_a = torch.from_numpy(np.array(prev_acts, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_r = torch.from_numpy(np.array(prev_rews, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        lengths = torch.tensor([t+1], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            mu = agent_mu(agent, h_s, h_a, h_r, lengths)
        a_norm = mu.cpu().numpy()[0]
        if action_jitter_std > 0:
            a_norm = a_norm + action_jitter_std * rng.standard_normal(ACTION_DIM)
        a_norm = np.clip(a_norm, -1.0, 1.0).astype(np.float32)
        _, r, done, info = env.step(a_norm)
        last_action_norm = a_norm
        last_reward = float(r)
        if done:
            break
    return {
        "states":       np.array(states,           dtype=np.float32),
        "prev_acts":    np.array(prev_acts,        dtype=np.float32),
        "prev_rews":    np.array(prev_rews,        dtype=np.float32),
        "actions_norm": np.array(expert_acts_norm, dtype=np.float32),
        "T":            len(states),
        "reached":      bool(info["reached"]),
        "final_cv1":    env.current_rmsd,
    }


def evaluate(env, agent, n_episodes, greedy=True):
    successes = 0
    finals = []
    Ts = []
    for ep in range(n_episodes):
        env.reset()
        states    = []
        prev_acts = []
        prev_rews = []
        last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
        last_reward = 0.0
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
            _, r, done, info = env.step(a_norm)
            last_action_norm = a_norm
            last_reward = float(r)
            if done:
                break
        successes += int(info.get("reached", False))
        finals.append(env.current_rmsd)
        Ts.append(t + 1)
    return {
        "success_rate": successes / n_episodes,
        "mean_final_rmsd": float(np.mean(finals)),
        "mean_T": float(np.mean(Ts)),
        "n": n_episodes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent",             choices=["mlp", "transformer"], default="transformer")
    parser.add_argument("--seed-demos",        type=int, default=20)
    parser.add_argument("--seed-bc-epochs",    type=int, default=80)
    parser.add_argument("--iters",             type=int, default=5)
    parser.add_argument("--episodes-per-iter", type=int, default=10)
    parser.add_argument("--retrain-epochs",    type=int, default=20)
    parser.add_argument("--eval-episodes",     type=int, default=10)
    parser.add_argument("--lr",                type=float, default=1e-3)
    parser.add_argument("--seed",              type=int, default=0)
    parser.add_argument("--tag",               default="dagger")
    parser.add_argument("--out-dir",           default="results_lj")
    parser.add_argument("--action-jitter",     type=float, default=0.05)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + 999)

    out = os.path.join(args.out_dir, f"{args.agent}_{args.tag}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    env = ProteinEnv(rng=np.random.default_rng(args.seed))

    if args.agent == "mlp":
        agent = MLPAgent(STATE_DIM, ACTION_DIM).to(DEVICE)
    else:
        agent = TransformerAgent(STATE_DIM, ACTION_DIM,
                                  max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    n_params = sum(p.numel() for p in agent.parameters())
    print(f"LJ-DAgger  agent={args.agent}  device={DEVICE}  params={n_params}")

    print(f"\n[seed] collecting {args.seed_demos} hand-policy demos...")
    demos = []
    t0 = time.time()
    for i in range(args.seed_demos):
        d = collect_demo_episode(env, rng)
        demos.append(d)
        print(f"  demo {i+1:2d}/{args.seed_demos}: T={d['T']:2d}  "
              f"final_rmsd={d['final_cv1']:.3f}  reached={d['reached']}  "
              f"elapsed={time.time()-t0:.0f}s")
    n_reach = sum(int(d["reached"]) for d in demos)
    print(f"[seed] {n_reach}/{len(demos)} reached basin B")

    print(f"\n[bc] {sum(d['T'] for d in demos)} timesteps, {args.seed_bc_epochs} epochs")
    bc_pretrain(agent, demos, optimizer, epochs=args.seed_bc_epochs)
    with torch.no_grad():
        agent.log_std.fill_(-1.5)

    log = []
    e0 = evaluate(env, agent, n_episodes=args.eval_episodes, greedy=True)
    print(f"\n[iter  0] (BC-only)  success={e0['success_rate']:.3f}  "
          f"mean_final_rmsd={e0['mean_final_rmsd']:.3f}  mean_T={e0['mean_T']:.1f}")
    log.append({"iter": 0, "n_demos": sum(d["T"] for d in demos), **e0})

    for it in range(1, args.iters + 1):
        print(f"\n=== DAgger iter {it}/{args.iters} ===")
        new_demos = []
        n_reach_during = 0
        for k in range(args.episodes_per_iter):
            d = rollout_and_relabel(env, agent, rng, action_jitter_std=args.action_jitter)
            n_reach_during += int(d["reached"])
            new_demos.append(d)
        demos.extend(new_demos)
        bc_pretrain(agent, demos, optimizer, epochs=args.retrain_epochs)
        e = evaluate(env, agent, n_episodes=args.eval_episodes, greedy=True)
        rec = {"iter": it, "n_demos": sum(d["T"] for d in demos),
                "rollout_success": n_reach_during / args.episodes_per_iter, **e}
        log.append(rec)
        print(f"[iter {it:2d}] rollout_success={rec['rollout_success']:.2f}  "
              f"eval_success={e['success_rate']:.3f}  "
              f"mean_final_rmsd={e['mean_final_rmsd']:.3f}  "
              f"|D|={rec['n_demos']}  elapsed={time.time()-t0:.0f}s")

    with open(os.path.join(out, "log.csv"), "w", newline="") as f:
        keys = list(log[0].keys())
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(log)
    torch.save(agent.state_dict(), os.path.join(out, "agent.pt"))
    with open(os.path.join(out, "demos.pkl"), "wb") as f:
        pickle.dump(demos, f)
    print(f"\nDone. Wrote {out}/")


if __name__ == "__main__":
    main()
