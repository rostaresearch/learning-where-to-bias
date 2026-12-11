"""
DAgger on the Mg-shell 2-CV env, seeded from the BC checkpoint + cached demos.

Closes the BC distributional-drift gap (expert 0.94 vs BC-greedy 0.50): roll out the
CURRENT policy, relabel every state it visits with the EXPERT action, aggregate, retrain.
This teaches the policy to recover from its own drift -- the exact fix for the BC gap.

Reuses env_protein_mgcv (STATE_DIM=8, ACTION_DIM=6), the expert hand_action_norm, and
train.bc_pretrain / agent_mu. Mirrors train_dagger.py (analytical track).

Seeds from (both optional, used if present):
  checkpoints/transformer_mgcv_bc.pt   the BC policy (skip re-BC if loaded)
  checkpoints/mgcv_demos.pkl           the 16 expert demos (skip re-collection)

Everything (per-iter eval rate, rollout rate, per-episode CV1/CN) is saved to JSON --
no more results lost to the console.

COST: every rollout and eval episode is a full MD run (~8-10 min on a laptop). A run is
  iters*episodes_per_iter rollouts + (iters+1)*eval_episodes evals.
  Default (3, 6, 8) = 18 + 32 = 50 episodes ~ 7-8 h. Overnight job. Scale down for a
  quick pass, e.g. --iters 2 --episodes-per-iter 5 --eval-episodes 6.

Run (PowerShell):
  $env:PYTHONPATH="src"; python src/train_mgcv_dagger.py --iters 3 --episodes-per-iter 6 --eval-episodes 8
"""
import argparse, os, json, pickle, time
import numpy as np
import torch

from env_protein_mgcv import (ProteinMgCVEnv, hand_action_norm,
                             STATE_DIM, ACTION_DIM, MAX_ACTIONS_PER_EPISODE,
                             TARGET_CV1_A, TARGET_CN)
from agents import TransformerAgent
from train import bc_pretrain, agent_mu, DEVICE
from train_mgcv_bc import collect_expert_demos, greedy_eval


def rollout_and_relabel(env, agent, max_actions, seed, noise_std=0.05):
    """Drive the system with the CURRENT policy (greedy mean + mild noise, so it visits
    varied states), and at every visited state store the EXPERT action as the label.
    Returns a demo-shaped dict + whether the policy reached the product this rollout."""
    env.rng = np.random.default_rng(seed)
    rng = np.random.default_rng(seed + 7)
    env.reset()
    states, prev_acts, prev_rews, expert_targets = [], [], [], []
    last_a = np.zeros(ACTION_DIM, dtype=np.float32); last_r = 0.0
    info = {"reached": False}
    for t in range(max_actions):
        s = env.observe()
        a_exp = hand_action_norm(env)                    # expert label at THIS visited state
        states.append(s); prev_acts.append(last_a.copy())
        prev_rews.append([last_r]); expert_targets.append(a_exp)
        # current policy action (greedy mean + noise) actually moves the system
        h_s = torch.from_numpy(np.array(states, np.float32)).unsqueeze(0).to(DEVICE)
        h_a = torch.from_numpy(np.array(prev_acts, np.float32)).unsqueeze(0).to(DEVICE)
        h_r = torch.from_numpy(np.array(prev_rews, np.float32)).unsqueeze(0).to(DEVICE)
        lengths = torch.tensor([t + 1], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            mu = agent_mu(agent, h_s, h_a, h_r, lengths).cpu().numpy()[0]
        a_pol = np.clip(mu + noise_std * rng.standard_normal(ACTION_DIM),
                        -1.0, 1.0).astype(np.float32)
        _, r, done, info = env.step(a_pol)
        last_a = a_pol; last_r = float(r)
        if done:
            break
    demo = {"states":       np.array(states, dtype=np.float32),
            "prev_acts":    np.array(prev_acts, dtype=np.float32),
            "prev_rews":    np.array(prev_rews, dtype=np.float32),
            "actions_norm": np.array(expert_targets, dtype=np.float32),
            "T":            len(states)}
    return demo, bool(info.get("reached", False))


def eval_and_record(env, agent, n, max_actions):
    succ, finals = greedy_eval(env, agent, n, max_actions)
    return {"success": succ, "n": n, "rate": succ / max(1, n),
            "episodes": [{"cv1": float(c1), "cn": float(cn),
                          "reached": bool(c1 >= TARGET_CV1_A - 0.6 and cn >= TARGET_CN)}
                         for (c1, cn) in finals]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--episodes-per-iter", type=int, default=6)
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--retrain-epochs", type=int, default=40)
    ap.add_argument("--seed-bc-epochs", type=int, default=80,
                    help="initial BC epochs, only used if no BC checkpoint is loaded")
    ap.add_argument("--max-actions", type=int, default=60)
    ap.add_argument("--propagation-steps", type=int, default=1000)
    ap.add_argument("--dcdfreq", type=int, default=50)
    ap.add_argument("--action-noise", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--demo-cache", default="checkpoints/mgcv_demos.pkl")
    ap.add_argument("--bc-checkpoint", default="checkpoints/transformer_mgcv_bc.pt")
    ap.add_argument("--out", default="checkpoints/transformer_mgcv_dagger.pt")
    ap.add_argument("--log-json", default="results_protein_mcv/mgcv_dagger_log.json")
    ap.add_argument("--seed-demos", type=int, default=16,
                    help="demos to collect if the cache is missing")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.log_json) or ".", exist_ok=True)

    env = ProteinMgCVEnv(verbose=True, propagation_steps=args.propagation_steps,
                         dcdfreq=args.dcdfreq)

    # ---- seed dataset ----
    if os.path.exists(args.demo_cache):
        with open(args.demo_cache, "rb") as f:
            demos, exp_reached = pickle.load(f)
        print(f"[seed] loaded {len(demos)} cached demos ({sum(exp_reached)}/{len(exp_reached)} "
              f"expert success)")
    else:
        print(f"[seed] collecting {args.seed_demos} expert demos...")
        demos, exp_reached = collect_expert_demos(env, args.seed_demos, args.max_actions)
        with open(args.demo_cache, "wb") as f:
            pickle.dump((demos, exp_reached), f)

    # ---- agent: seed from BC checkpoint if present, else initial BC ----
    agent = TransformerAgent(STATE_DIM, ACTION_DIM,
                             max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    if os.path.exists(args.bc_checkpoint):
        agent.load_state_dict(torch.load(args.bc_checkpoint, map_location=DEVICE,
                                         weights_only=True))
        print(f"[seed] loaded BC checkpoint {args.bc_checkpoint} (skipping initial BC)")
    else:
        print(f"[seed] no BC checkpoint; running initial BC ({args.seed_bc_epochs} epochs)")
        bc_pretrain(agent, demos, opt, epochs=args.seed_bc_epochs)
    with torch.no_grad():
        agent.log_std.fill_(-1.5)

    log = {"args": vars(args),
           "expert_rate": sum(exp_reached) / max(1, len(exp_reached)),
           "iters": []}
    t0 = time.time()

    # iter 0 = seed policy (BC) baseline
    e0 = eval_and_record(env, agent, args.eval_episodes, args.max_actions)
    log["iters"].append({"iter": 0, "n_demos": sum(d["T"] for d in demos),
                         "rollout_rate": None, "eval": e0})
    print(f"[iter 0] (seed BC) eval={e0['rate']:.2f}  elapsed={(time.time()-t0)/60:.1f}min", flush=True)

    # ---- DAgger iterations ----
    for it in range(1, args.iters + 1):
        n_reached = 0
        for e in range(args.episodes_per_iter):
            d, reached = rollout_and_relabel(env, agent, args.max_actions,
                                             seed=10000 + it * 100 + e,
                                             noise_std=args.action_noise)
            demos.append(d); n_reached += int(reached)
            print(f"  [it{it} rollout {e+1}/{args.episodes_per_iter}] "
                  f"T={d['T']} policy_reached={reached}", flush=True)
        bc_pretrain(agent, demos, opt, epochs=args.retrain_epochs)
        with torch.no_grad():
            agent.log_std.fill_(-1.5)
        ev = eval_and_record(env, agent, args.eval_episodes, args.max_actions)
        rec = {"iter": it, "n_demos": sum(d["T"] for d in demos),
               "rollout_rate": n_reached / args.episodes_per_iter, "eval": ev}
        log["iters"].append(rec)
        print(f"[iter {it}] rollout={rec['rollout_rate']:.2f}  eval={ev['rate']:.2f}  "
              f"|D|={rec['n_demos']}  elapsed={(time.time()-t0)/60:.1f}min", flush=True)
        # save incrementally so a crash keeps progress
        torch.save(agent.state_dict(), args.out)
        with open(args.log_json, "w") as f:
            json.dump(log, f, indent=2)

    best = max(log["iters"], key=lambda r: r["eval"]["rate"])
    print("\n================ RESULT ================")
    print(f"  EXPERT              : {log['expert_rate']:.2f}")
    print(f"  BC (iter 0)         : {log['iters'][0]['eval']['rate']:.2f}")
    print(f"  DAgger final (it{args.iters}) : {log['iters'][-1]['eval']['rate']:.2f}")
    print(f"  DAgger best (it{best['iter']})   : {best['eval']['rate']:.2f}")
    print(f"  checkpoint: {args.out}   log: {args.log_json}")


if __name__ == "__main__":
    main()
