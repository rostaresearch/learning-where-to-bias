"""
Behaviour-cloning trainer + honest evaluator for the 1D benchmark.

Self-contained (imports only the dimension-agnostic TransformerAgent). Mirrors the
2D train_dagger.py BC-only recipe: clone a gentle hand expert (deposit a Gaussian
`offset` behind the particle, away from target), then greedily evaluate at a long
horizon so reaching time is measured to completion (no survivorship truncation).

The gentle vs aggressive policies differ ONLY by env-var knobs, exactly as in 2D:
  gentle : MAX_ACTIONS=120 AMP_CEILING=8  EXPERT_AMP=6
  orig   : MAX_ACTIONS=120                 (defaults AMP_CEILING=20 EXPERT_AMP=12)

Usage:
  MAX_ACTIONS=120 AMP_CEILING=8 EXPERT_AMP=6 python train_bc_1d.py --tag gentle_h120
Writes results/transformer_<tag>/agent.pt + args.json and eval_<tag>.json.
"""
import os, json, argparse, time
import numpy as np
import torch
import torch.nn as nn

from env_1d import (Env1D, ACTION_LOW, ACTION_HIGH, ACTION_DIM, STATE_DIM,
                    MAX_ACTIONS_PER_EPISODE, MD_STEPS_PER_ACTION)
from agents import TransformerAgent
import surface_1d as S

DEVICE = torch.device("cpu")
EXPERT_AMP = float(os.environ.get("EXPERT_AMP", "12.0"))


def unscale_action(a_norm):
    a01 = 0.5 * (a_norm + 1.0)
    return ACTION_LOW + a01 * (ACTION_HIGH - ACTION_LOW)


def scale_action(a_real):
    a01 = (a_real - ACTION_LOW) / (ACTION_HIGH - ACTION_LOW)
    return (2.0 * a01 - 1.0).clip(-1.0, 1.0)


def expert_action_from_pos(pos, amp=EXPERT_AMP, sigma=0.6, offset=0.6):
    """Deposit a Gaussian `offset` behind the particle (away from target)."""
    direction = pos - S.TARGET
    unit = 1.0 if direction >= 0 else -1.0
    bx = float(np.clip(pos + offset * unit, S.BOX_LOW, S.BOX_HIGH))
    return np.array([bx, amp, np.log(max(sigma, 0.05))], dtype=np.float32)


def agent_mu(agent, h_s, h_a, h_r, lengths):
    h = agent._encode(h_s, h_a, h_r, lengths)
    return torch.tanh(agent.mu_head(h))


def pad_batch(seqs, max_T):
    B = len(seqs); D = seqs[0].shape[1] if seqs[0].ndim == 2 else 1
    out = np.zeros((B, max_T, D), dtype=np.float32)
    lengths = np.zeros(B, dtype=np.int64)
    for i, s in enumerate(seqs):
        out[i, :s.shape[0]] = s; lengths[i] = s.shape[0]
    return torch.from_numpy(out).to(DEVICE), torch.from_numpy(lengths).to(DEVICE)


def collect_demos(env, n_episodes, rng, jitter_amp=0.8, jitter_sigma=0.08, jitter_offset=0.08):
    demos = []; n_success = 0
    for _ in range(n_episodes):
        env.reset()
        states, prev_acts, prev_rews, acts_real = [], [], [], []
        last_a = np.zeros(ACTION_DIM, dtype=np.float32); last_r = 0.0
        info = {"reached": False}
        for t in range(MAX_ACTIONS_PER_EPISODE):
            states.append(env.observe())
            prev_acts.append(last_a.copy()); prev_rews.append([last_r])
            a_real = expert_action_from_pos(
                env.pos,
                amp=EXPERT_AMP + jitter_amp * rng.standard_normal(),
                sigma=0.6 + jitter_sigma * rng.standard_normal(),
                offset=0.6 + jitter_offset * rng.standard_normal())
            acts_real.append(a_real.copy())
            _, r, done, info = env.step(a_real)
            last_a = scale_action(a_real).astype(np.float32); last_r = float(r)
            if done:
                break
        n_success += int(info.get("reached", False))
        demos.append({
            "states": np.array(states, dtype=np.float32),
            "prev_acts": np.array(prev_acts, dtype=np.float32),
            "prev_rews": np.array(prev_rews, dtype=np.float32),
            "actions_norm": np.array([scale_action(a) for a in acts_real], dtype=np.float32),
            "T": len(states)})
    print(f"[demo] {n_episodes} expert episodes; {n_success}/{n_episodes} reached")
    return demos


def bc_pretrain(agent, demos, optimizer, epochs, batch_size=64):
    samples = np.array([(ei, t) for ei, ep in enumerate(demos) for t in range(ep["T"])], dtype=np.int64)
    for e in range(epochs):
        np.random.shuffle(samples); tot = 0.0; n = 0
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i+batch_size]
            if len(batch) < 4:
                continue
            ss, aa, rr, tgt = [], [], [], []
            for (ei, t) in batch:
                d = demos[ei]
                ss.append(d["states"][:t+1]); aa.append(d["prev_acts"][:t+1])
                rr.append(d["prev_rews"][:t+1]); tgt.append(d["actions_norm"][t])
            mT = max(len(s) for s in ss)
            h_s, lengths = pad_batch(ss, mT); h_a, _ = pad_batch(aa, mT); h_r, _ = pad_batch(rr, mT)
            tgt = torch.from_numpy(np.stack(tgt)).to(DEVICE)
            mu = agent_mu(agent, h_s, h_a, h_r, lengths)
            loss = ((mu - tgt) ** 2).mean()
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 1.0); optimizer.step()
            tot += loss.item(); n += 1
        if (e + 1) % 20 == 0 or e == 0:
            print(f"  bc epoch {e+1:3d}/{epochs}: mse={tot/max(1,n):.4f}")


def greedy_eval(agent, n_seeds, seed0=0):
    """Greedy rollout per seed. Returns list of episode dicts + summary."""
    episodes = []
    for s in range(seed0, seed0 + n_seeds):
        env = Env1D(rng=np.random.default_rng(10_000 + s))
        env.reset()
        states, prev_acts, prev_rews, traj = [], [], [], [float(env.pos)]
        last_a = np.zeros(ACTION_DIM, dtype=np.float32); last_r = 0.0
        info = {"reached": False}; t = 0
        for t in range(MAX_ACTIONS_PER_EPISODE):
            states.append(env.observe()); prev_acts.append(last_a.copy()); prev_rews.append([last_r])
            h_s, lengths = pad_batch([np.array(states, dtype=np.float32)], len(states))
            h_a, _ = pad_batch([np.array(prev_acts, dtype=np.float32)], len(states))
            h_r, _ = pad_batch([np.array(prev_rews, dtype=np.float32)], len(states))
            with torch.no_grad():
                a_norm = agent_mu(agent, h_s, h_a, h_r, lengths).cpu().numpy()[0]
            a_norm = np.clip(a_norm, -1.0, 1.0).astype(np.float32)
            _, r, done, info = env.step(unscale_action(a_norm))
            traj.append(float(env.pos)); last_a = a_norm; last_r = float(r)
            if done:
                break
        reached = bool(info.get("reached", False))
        episodes.append({
            "seed": s, "reached": reached, "n_actions": t + 1,
            "reaching_md_steps": (t + 1) * MD_STEPS_PER_ACTION,
            "final_d": env.distance_to_target(),
            "final_x": float(env.pos),
            "biases": [[float(b[0]), float(b[1]), float(b[2])] for b in env.biases],
            "traj": traj})
    n_reach = sum(e["reached"] for e in episodes)
    return episodes, n_reach


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="bc1d")
    ap.add_argument("--seed-demos", type=int, default=60)
    ap.add_argument("--bc-epochs", type=int, default=80)
    ap.add_argument("--eval-seeds", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = os.path.join(args.out_dir, f"transformer_{args.tag}")
    os.makedirs(out, exist_ok=True)
    cfg = {**vars(args), "AMP_CEILING": float(ACTION_HIGH[1]), "EXPERT_AMP": EXPERT_AMP,
           "MAX_ACTIONS": MAX_ACTIONS_PER_EPISODE, "MD_STEPS_PER_ACTION": MD_STEPS_PER_ACTION}
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    env = Env1D(rng=np.random.default_rng(args.seed))
    agent = TransformerAgent(STATE_DIM, ACTION_DIM, max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    n_params = sum(p.numel() for p in agent.parameters())
    print(f"1D BC  tag={args.tag}  params={n_params}  AMP_CEILING={ACTION_HIGH[1]:.0f}  "
          f"EXPERT_AMP={EXPERT_AMP:.0f}  MAX_ACTIONS={MAX_ACTIONS_PER_EPISODE}")

    t0 = time.time()
    demos = collect_demos(env, args.seed_demos, np.random.default_rng(args.seed + 999))
    bc_pretrain(agent, demos, torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5), args.bc_epochs)
    with torch.no_grad():
        agent.log_std.fill_(-1.5)
    torch.save(agent.state_dict(), os.path.join(out, "agent.pt"))

    episodes, n_reach = greedy_eval(agent, args.eval_seeds)
    reach_rate = n_reach / args.eval_seeds
    reached_steps = [e["reaching_md_steps"] for e in episodes if e["reached"]]
    eval_out = {
        "tag": args.tag, "n_seeds": args.eval_seeds, "n_reached": n_reach,
        "reach_rate": reach_rate, "amp_ceiling": float(ACTION_HIGH[1]),
        "expert_amp": EXPERT_AMP, "max_actions": MAX_ACTIONS_PER_EPISODE,
        "md_steps_per_action": MD_STEPS_PER_ACTION,
        "reached_md_steps_mean": float(np.mean(reached_steps)) if reached_steps else None,
        "reached_md_steps_median": float(np.median(reached_steps)) if reached_steps else None,
        "episodes": episodes}
    with open(f"eval_{args.tag}.json", "w") as f:
        json.dump(eval_out, f, indent=2)
    print(f"[eval] reach {n_reach}/{args.eval_seeds} = {reach_rate:.2f}  "
          f"median_reached_steps={eval_out['reached_md_steps_median']}  "
          f"elapsed={time.time()-t0:.1f}s")
    print(f"Done. wrote {out}/agent.pt and eval_{args.tag}.json")


if __name__ == "__main__":
    main()
