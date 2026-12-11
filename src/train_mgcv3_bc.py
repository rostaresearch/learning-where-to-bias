"""
BC-train the Transformer policy on the Mg-shell 3-CV expert (CV3 = Thr35, CV2 = GDP alpha/beta shell), then greedy-eval it.

6 Oct 2026 copy of train_mgcv_bc.py for env_protein_mgcv3 (STATE_DIM=11, ACTION_DIM=9); the 2-CV script is unchanged.

This turns "the hand expert reaches the product 7/8" into the paper's actual claim:
"the LEARNED policy reaches the product k/N". Pipeline mirrors the analytical BC track
(reuses train.bc_pretrain / agent_mu / pad_batch), on env_protein_mgcv (STATE_DIM=8,
ACTION_DIM=6) with expert = hand_action_norm.

COST: every demo and every eval episode is a full MD episode (~10 min on a laptop at
2 ps spacing). Demos are CACHED to disk -- collect once, then re-run BC/eval cheaply
with --skip-collect. BC training itself is seconds.

Phases:
  1. collect --demos expert episodes (cached to --demo-cache), recording an expert
     success rate for free
  2. BC-pretrain TransformerAgent(8,6) on the cached demos (fast)
  3. greedy-eval --eval episodes -> POLICY success rate; save checkpoint

Run (PowerShell):
  $env:PYTHONPATH="src"; python src/train_mgcv_bc.py --demos 16 --eval 8 --bc-epochs 80
Re-run BC only (after collecting once):
  $env:PYTHONPATH="src"; python src/train_mgcv_bc.py --skip-collect --eval 8
"""
import argparse, os, pickle, time
import numpy as np
import torch

from env_protein_mgcv3 import (ProteinMgCV3Env, hand_action_norm,
                               STATE_DIM, ACTION_DIM, MAX_ACTIONS_PER_EPISODE,
                               TARGET_CV1_A, TARGET_WATER_CN, GATE_CV3_A)
from agents import TransformerAgent
from train import bc_pretrain, agent_mu, pad_batch, DEVICE


def collect_expert_demos(env, n, max_actions, seed0=1000):
    """Run the hand expert; record (state, prev_action, prev_reward, expert_action)
    per step -- the demo format train.bc_pretrain expects. Returns demos + reached."""
    demos, reached = [], []
    for ep in range(n):
        env.rng = np.random.default_rng(seed0 + ep)
        env.reset()
        states, prev_acts, prev_rews, targets = [], [], [], []
        last_a = np.zeros(ACTION_DIM, dtype=np.float32); last_r = 0.0
        info = {"reached": False}
        t0 = time.time()
        for t in range(max_actions):
            s = env.observe()
            a_exp = hand_action_norm(env)                # expert target at THIS state
            states.append(s); prev_acts.append(last_a.copy())
            prev_rews.append([last_r]); targets.append(a_exp)
            _, r, done, info = env.step(a_exp)
            last_a = a_exp.astype(np.float32); last_r = float(r)
            if done:
                break
        demos.append({"states":       np.array(states, dtype=np.float32),
                      "prev_acts":    np.array(prev_acts, dtype=np.float32),
                      "prev_rews":    np.array(prev_rews, dtype=np.float32),
                      "actions_norm": np.array(targets, dtype=np.float32),
                      "T":            len(states)})
        reached.append(bool(info.get("reached", False)))
        print(f"[demo {ep+1}/{n}] T={len(states):2d} reached={reached[-1]} "
              f"CV1={info.get('cv1',float('nan')):.2f} CV2={info.get('cv2',float('nan')):.2f} "
              f"CV3={info.get('cv3',float('nan')):.2f} CN={info.get('cn',float('nan')):.2f} "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
    return demos, reached


def greedy_eval(env, agent, n, max_actions, seed0=5000):
    """Greedy policy rollouts -> success rate."""
    succ = 0; finals = []
    for ep in range(n):
        env.rng = np.random.default_rng(seed0 + ep)
        env.reset()
        states, prev_acts, prev_rews = [], [], []
        last_a = np.zeros(ACTION_DIM, dtype=np.float32); last_r = 0.0
        info = {"reached": False}
        t0 = time.time()
        for t in range(max_actions):
            states.append(env.observe()); prev_acts.append(last_a.copy())
            prev_rews.append([last_r])
            h_s = torch.from_numpy(np.array(states, np.float32)).unsqueeze(0).to(DEVICE)
            h_a = torch.from_numpy(np.array(prev_acts, np.float32)).unsqueeze(0).to(DEVICE)
            h_r = torch.from_numpy(np.array(prev_rews, np.float32)).unsqueeze(0).to(DEVICE)
            lengths = torch.tensor([t + 1], dtype=torch.long, device=DEVICE)
            with torch.no_grad():
                a = np.clip(agent_mu(agent, h_s, h_a, h_r, lengths).cpu().numpy()[0],
                            -1.0, 1.0).astype(np.float32)
            _, r, done, info = env.step(a)
            last_a = a; last_r = float(r)
            if done:
                break
        succ += int(info.get("reached", False))
        finals.append({k: float(info.get(k, float("nan"))) for k in ("cv1", "cv2", "cv3", "cn", "cn_alpha", "cn_beta")}
                      | {"reached": bool(info.get("reached", False)), "T": t + 1, "seed": seed0 + ep})
        print(f"[eval {ep+1}/{n}] reached={bool(info.get('reached',False))} "
              f"CV1={finals[-1]['cv1']:.2f} CV2={finals[-1]['cv2']:.2f} CV3={finals[-1]['cv3']:.2f} CN={finals[-1]['cn']:.2f} "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
    return succ, finals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", type=int, default=16)
    ap.add_argument("--eval", type=int, default=8)
    ap.add_argument("--max-actions", type=int, default=60)
    ap.add_argument("--propagation-steps", type=int, default=5000)   # 10 ps/action (env default)
    ap.add_argument("--dcdfreq", type=int, default=40)
    ap.add_argument("--bc-epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--demo-cache", default="checkpoints/mgcv3_demos.pkl")
    ap.add_argument("--out", default="checkpoints/transformer_mgcv3_bc.pt")
    ap.add_argument("--skip-collect", action="store_true",
                    help="load demos from --demo-cache instead of collecting")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    env = ProteinMgCV3Env(verbose=True, propagation_steps=args.propagation_steps,
                          dcdfreq=args.dcdfreq)

    # ---- phase 1: demos (collect or load) ----
    if args.skip_collect and os.path.exists(args.demo_cache):
        with open(args.demo_cache, "rb") as f:
            demos, exp_reached = pickle.load(f)
        print(f"[demos] loaded {len(demos)} cached from {args.demo_cache}")
    else:
        print(f"[demos] collecting {args.demos} expert episodes (each is a full MD run)...")
        demos, exp_reached = collect_expert_demos(env, args.demos, args.max_actions)
        with open(args.demo_cache, "wb") as f:
            pickle.dump((demos, exp_reached), f)
        print(f"[demos] cached to {args.demo_cache}")
    n_ts = sum(d["T"] for d in demos)
    exp_rate = sum(exp_reached) / max(1, len(exp_reached))
    print(f"[demos] {len(demos)} episodes, {n_ts} timesteps, "
          f"EXPERT success {sum(exp_reached)}/{len(exp_reached)} = {exp_rate:.2f}")

    # ---- phase 2: BC ----
    agent = TransformerAgent(STATE_DIM, ACTION_DIM,
                             max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    print(f"[bc] TransformerAgent(state={STATE_DIM}, action={ACTION_DIM}) "
          f"params={sum(p.numel() for p in agent.parameters())}")
    bc_pretrain(agent, demos, opt, epochs=args.bc_epochs)
    with torch.no_grad():
        agent.log_std.fill_(-1.5)          # tighten exploration around the cloned mean
    torch.save(agent.state_dict(), args.out)
    print(f"[bc] saved checkpoint -> {args.out}")

    # ---- phase 3: greedy eval ----
    print(f"[eval] {args.eval} greedy policy episodes...")
    succ, finals = greedy_eval(env, agent, args.eval, args.max_actions)
    pol_rate = succ / max(1, args.eval)
    print("\n================ RESULT ================")
    print(f"  EXPERT success (demos)  : {sum(exp_reached)}/{len(exp_reached)} = {exp_rate:.2f}")
    print(f"  POLICY success (greedy) : {succ}/{args.eval} = {pol_rate:.2f}")
    print(f"  target: CV1>= {TARGET_CV1_A-0.6:.1f} A AND GDP shell (no alpha, one beta) AND Thr35>= {GATE_CV3_A} A AND water CN>= {TARGET_WATER_CN}")
    import json
    with open(os.path.splitext(args.out)[0] + "_eval.json", "w") as f:
        json.dump({"expert_reached": [bool(x) for x in exp_reached], "policy_success": succ, "n_eval": args.eval, "finals": finals}, f, indent=1)
    print(f"  checkpoint: {args.out}")


if __name__ == "__main__":
    main()
