"""
BC + DAgger pipeline for the protein env. Direct port of train_dagger.py.

Workflow:
  1. Collect N hand-policy demo episodes
  2. BC-pretrain the Transformer policy on them
  3. Greedy eval (seed BC ceiling)
  4. K DAgger iterations:
       - roll out current policy (with mild noise)
       - relabel every visited state with the hand-policy action
       - retrain on aggregated dataset
       - greedy eval after each iter
  5. Save log + checkpoint

Run:
  python train_protein_dagger.py --seed-demos 20 --iters 5 --episodes-per-iter 6 --eval-episodes 6
"""
import os, json, argparse, csv, time, pickle
import numpy as np
import torch
import torch.nn as nn
from openmm import OpenMMException   # MD blow-ups (NaN coords) surface as this

from env_protein import (ProteinEnv, ACTION_DIM, STATE_DIM,
                          MAX_ACTIONS_PER_EPISODE, ACTION_LOW, ACTION_HIGH,
                          TARGET_A, TARGET_RADIUS_A)
from agents import TransformerAgent, TransformerAgentV2, MLPAgent
from hand_policy_protein import hand_action_norm, real_to_norm
from train import bc_pretrain, agent_mu, pad_batch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def scale_action(a_real):
    a01 = (a_real - ACTION_LOW) / (ACTION_HIGH - ACTION_LOW)
    return (2.0 * a01 - 1.0).clip(-1.0, 1.0)


def unscale_action(a_norm):
    a01 = 0.5 * (a_norm + 1.0)
    return ACTION_LOW + a01 * (ACTION_HIGH - ACTION_LOW)


# ---------------------------------------------------------------------------
# Demo collection (uses ENV — slow because each step is real MD)
# ---------------------------------------------------------------------------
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
        s = env.observe()
        states.append(s)
        prev_acts.append(last_action_norm.copy())
        prev_rews.append([last_reward])

        # Hand policy — jittered for dataset diversity
        if jitter:
            amp    = float(np.clip(5.5 + 0.4 * rng.standard_normal(), 1.0, 6.0))
            sigma  = float(np.clip(0.7 + 0.08 * rng.standard_normal(), 0.3, 1.0))
            offset = float(np.clip(-1.0 + 0.15 * rng.standard_normal(), -1.5, 1.5))
        else:
            amp, sigma, offset = 5.5, 0.7, -1.0
        a = real_to_norm(amp, sigma, offset)
        actions_norm.append(a)
        ns, r, done, info = env.step(a)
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
        "final_cv1":    env.current_cv1,
    }


def rollout_and_relabel(env, agent, rng, action_jitter_std=0.05):
    """Roll out current policy with mild noise, relabel each state with the hand-policy action."""
    env.reset()
    states     = []
    prev_acts  = []
    prev_rews  = []
    expert_acts_norm = []
    last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
    last_reward = 0.0
    info = {"reached": False}
    for t in range(MAX_ACTIONS_PER_EPISODE):
        s = env.observe()
        states.append(s)
        prev_acts.append(last_action_norm.copy())
        prev_rews.append([last_reward])

        # Expert label at this state — deterministic hand rule
        expert_a = hand_action_norm(env.current_cv1)  # may use env.current_cv1 later
        expert_acts_norm.append(expert_a.astype(np.float32))

        # Current policy action (with small noise to vary states)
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
        "final_cv1":    env.current_cv1,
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
            try:
                _, r, done, info = env.step(a_norm)
            except OpenMMException as ex:
                # MD blow-up (NaN coords) on this episode — count as a failed
                # episode and move on, rather than crashing the whole run.
                print(f"    [eval ep {ep}] OpenMM NaN at action {t+1}: {ex} "
                      f"-> episode failed, continuing")
                info = {"reached": False}
                break
            last_action_norm = a_norm
            last_reward = float(r)
            if done:
                break
        successes += int(info.get("reached", False))
        finals.append(env.current_cv1)
        Ts.append(t + 1)
    return {
        "success_rate": successes / n_episodes,
        "mean_final_cv1": float(np.mean(finals)),
        "mean_T": float(np.mean(Ts)),
        "n": n_episodes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent",             choices=["mlp", "transformer"], default="transformer")
    parser.add_argument("--arch",              choices=["v1", "v2"], default="v1",
                        help="transformer architecture: v1 (original) or v2 "
                             "(per-modality tokens, pre-LN, state-dependent std)")
    parser.add_argument("--seed-demos",        type=int, default=20)
    parser.add_argument("--seed-bc-epochs",    type=int, default=80)
    parser.add_argument("--iters",             type=int, default=5)
    parser.add_argument("--episodes-per-iter", type=int, default=6)
    parser.add_argument("--retrain-epochs",    type=int, default=20)
    parser.add_argument("--eval-episodes",     type=int, default=6)
    parser.add_argument("--lr",                type=float, default=1e-3)
    parser.add_argument("--seed",              type=int, default=0)
    parser.add_argument("--tag",               default="dagger")
    parser.add_argument("--out-dir",           default="results_protein")
    parser.add_argument("--action-jitter",     type=float, default=0.05)
    parser.add_argument("--demos-pickle",      default=None,
                        help="If given, load demos from this pickle instead of collecting fresh "
                             "(useful for re-runs and parameter sweeps).")
    parser.add_argument("--save-demos",        default=None,
                        help="If given, save the seed demo set to this pickle for later --demos-pickle.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + 999)

    out = os.path.join(args.out_dir, f"{args.agent}_{args.tag}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # ---- env ----
    env = ProteinEnv(rng=np.random.default_rng(args.seed))

    # ---- agent ----
    if args.agent == "mlp":
        agent = MLPAgent(STATE_DIM, ACTION_DIM).to(DEVICE)
    elif args.arch == "v2":
        agent = TransformerAgentV2(STATE_DIM, ACTION_DIM,
                                   max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    else:
        agent = TransformerAgent(STATE_DIM, ACTION_DIM,
                                  max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    n_params = sum(p.numel() for p in agent.parameters())
    print(f"DAgger-protein  agent={args.agent}  arch={args.arch}  device={DEVICE}  params={n_params}")

    # ---- seed demos ----
    if args.demos_pickle and os.path.exists(args.demos_pickle):
        print(f"[seed] loading demos from {args.demos_pickle}")
        with open(args.demos_pickle, "rb") as f:
            demos = pickle.load(f)
        print(f"[seed] loaded {len(demos)} demos")
    else:
        print(f"\n[seed] collecting {args.seed_demos} hand-policy demos...")
        demos = []
        t_demo = time.time()
        for i in range(args.seed_demos):
            d = collect_demo_episode(env, rng)
            demos.append(d)
            cv1 = d["final_cv1"]
            print(f"  demo {i+1:2d}/{args.seed_demos}: T={d['T']:2d}  "
                  f"final_cv1={cv1:.2f} A  reached={d['reached']}  "
                  f"elapsed={time.time()-t_demo:.0f}s")
        n_reach = sum(int(d["reached"]) for d in demos)
        print(f"[seed] done. {n_reach}/{len(demos)} reached target.")
        if args.save_demos:
            with open(args.save_demos, "wb") as f:
                pickle.dump(demos, f)
            print(f"[seed] saved demos to {args.save_demos}")

    print(f"\n[bc] pretraining on {sum(d['T'] for d in demos)} timesteps for {args.seed_bc_epochs} epochs...")
    bc_pretrain(agent, demos, optimizer, epochs=args.seed_bc_epochs)
    with torch.no_grad():
        agent.log_std.fill_(-1.5)

    log = []
    t0 = time.time()
    e0 = evaluate(env, agent, n_episodes=args.eval_episodes, greedy=True)
    print(f"\n[iter  0] (BC-only)  success={e0['success_rate']:.3f}  "
          f"mean_final_cv1={e0['mean_final_cv1']:.2f}  "
          f"mean_T={e0['mean_T']:.1f}  elapsed={time.time()-t0:.0f}s")
    log.append({"iter": 0, "n_demos": sum(d["T"] for d in demos), **e0})

    for it in range(1, args.iters + 1):
        print(f"\n=== DAgger iter {it}/{args.iters} ===")
        new_demos = []
        n_reach_during = 0
        for k in range(args.episodes_per_iter):
            d = rollout_and_relabel(env, agent, rng, action_jitter_std=args.action_jitter)
            n_reach_during += int(d["reached"])
            new_demos.append(d)
            print(f"  rollout {k+1:2d}/{args.episodes_per_iter}: T={d['T']:2d}  "
                  f"final_cv1={d['final_cv1']:.2f} A  reached={d['reached']}")
        demos.extend(new_demos)
        bc_pretrain(agent, demos, optimizer, epochs=args.retrain_epochs)
        # Checkpoint the trained policy BEFORE the eval — eval runs MD that can
        # blow up (NaN), and we don't want to lose the model if it does.
        torch.save(agent.state_dict(), os.path.join(out, "agent.pt"))
        e = evaluate(env, agent, n_episodes=args.eval_episodes, greedy=True)
        rec = {"iter": it, "n_demos": sum(d["T"] for d in demos),
                "rollout_success": n_reach_during / args.episodes_per_iter, **e}
        log.append(rec)
        print(f"[iter {it:2d}] rollout_success={rec['rollout_success']:.2f}  "
              f"eval_success={e['success_rate']:.3f}  "
              f"mean_final_cv1={e['mean_final_cv1']:.2f}  "
              f"|D|={rec['n_demos']}  elapsed={time.time()-t0:.0f}s")

    # ---- save ----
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
