"""
PPO training loop that supports both the MLP baseline and the TransformerAgent.

Key wrinkle: the policy at step t consumes the *history* of (state, action, reward)
up to and including the current state. The action and reward at index t are
the PREVIOUS step's, i.e., a_{t-1} and r_{t-1}; for t=0 they are zeros.

This gives the transformer a natural causal history without ever leaking the
current action into its own conditioning.

Usage:
  python train.py --agent transformer --episodes 200 --tag tx1
  python train.py --agent mlp         --episodes 200 --tag mlp1
"""
import os, json, argparse, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import (Env2D, ACTION_LOW, ACTION_HIGH, ACTION_DIM, STATE_DIM,
                 MAX_ACTIONS_PER_EPISODE)
from agents import MLPAgent, TransformerAgent
import surface as S

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unscale_action(a_norm):
    """Map [-1, 1]^4 -> [ACTION_LOW, ACTION_HIGH]."""
    a01 = 0.5 * (a_norm + 1.0)
    return ACTION_LOW + a01 * (ACTION_HIGH - ACTION_LOW)


def scale_action(a_real):
    """Map [ACTION_LOW, ACTION_HIGH] -> [-1, 1]^4."""
    a01 = (a_real - ACTION_LOW) / (ACTION_HIGH - ACTION_LOW)
    return (2.0 * a01 - 1.0).clip(-1.0, 1.0)


# ---------------------------------------------------------------------------
# Behaviour-cloning warm-start
# ---------------------------------------------------------------------------
def hand_action(env, amp=12.0, sigma=0.6, offset=0.6):
    """The control policy used in sanity_handpolicy.py:
       deposit a Gaussian `offset` nm behind the particle (opposite from target)."""
    p = env.pos
    direction = p - S.TARGET
    d = np.linalg.norm(direction)
    unit = direction / d if d > 1e-3 else np.array([1.0, 0.0])
    bx, by = p + offset * unit
    bx = float(np.clip(bx, S.BOX_LOW, S.BOX_HIGH))
    by = float(np.clip(by, S.BOX_LOW, S.BOX_HIGH))
    return np.array([bx, by, amp, np.log(max(sigma, 0.05))], dtype=np.float32)


def collect_demos(env, n_episodes=50, amp=12.0, sigma=0.6, offset=0.6,
                  jitter_amp=2.0, jitter_sigma=0.2, jitter_offset=0.2,
                  rng=None):
    """Roll the hand policy with mild stochasticity so BC sees a varied
    action distribution. Returns list of episode dicts (same shape as
    collect_episode)."""
    if rng is None:
        rng = np.random.default_rng(123)
    demos = []
    n_success = 0
    for ep in range(n_episodes):
        env.reset()
        states  = []
        actions_real   = []
        rewards = []
        prev_acts = []
        prev_rews = []
        last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
        last_reward = 0.0
        for t in range(MAX_ACTIONS_PER_EPISODE):
            states.append(env.observe())
            prev_acts.append(last_action_norm.copy())
            prev_rews.append([last_reward])
            # Stochastic hand policy: jitter amp/sigma/offset so we see variety
            a_real = hand_action(env,
                amp=amp    + jitter_amp    * rng.standard_normal(),
                sigma=sigma+ jitter_sigma  * rng.standard_normal(),
                offset=offset+jitter_offset * rng.standard_normal())
            actions_real.append(a_real.copy())
            _, r, done, info = env.step(a_real)
            rewards.append(r)
            last_action_norm = scale_action(a_real).astype(np.float32)
            last_reward = float(r)
            if done:
                break
        if info.get("reached", False):
            n_success += 1
        demos.append({
            "states":    np.array(states,    dtype=np.float32),
            "prev_acts": np.array(prev_acts,  dtype=np.float32),
            "prev_rews": np.array(prev_rews,  dtype=np.float32),
            # store actions in NORMALIZED [-1,1] space (this is what the policy outputs)
            "actions_norm": np.array([scale_action(a) for a in actions_real], dtype=np.float32),
            "T": len(states),
        })
    print(f"[demo] collected {n_episodes} hand-policy episodes; {n_success}/{n_episodes} reached target")
    return demos


def bc_pretrain(agent, demos, optimizer, epochs=20, batch_size=64, max_T=None):
    """Behaviour-clone the agent's policy mean head + value head to demo actions / returns.
    MSE on actions (we treat the policy mean as the predicted action) and MSE on returns."""
    if max_T is None:
        max_T = max(ep["T"] for ep in demos)
    # Build flat sample index (episode_idx, t)
    samples = [(ei, t) for ei, ep in enumerate(demos) for t in range(ep["T"])]
    samples = np.array(samples, dtype=np.int64)

    # Precompute returns per episode for value-head supervision (Monte Carlo, no discount)
    returns = []
    for ep in demos:
        r = np.array(ep_rewards_or_zero(ep), dtype=np.float32) if "rewards" in ep else None
        # If episode didn't store rewards (it doesn't in our demos), use zeros — we'll skip value loss
        returns.append(r)

    print(f"[bc] {len(samples)} demo timesteps, {epochs} epochs, batch={batch_size}")
    for ep_idx in range(epochs):
        np.random.shuffle(samples)
        total_loss = 0.0; n = 0
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i+batch_size]
            if len(batch) < 4:
                continue
            states_seqs = []
            acts_seqs = []
            rews_seqs = []
            target_actions = []
            for (ei, t) in batch:
                d = demos[ei]
                states_seqs.append(d["states"][:t+1])
                acts_seqs.append(d["prev_acts"][:t+1])
                rews_seqs.append(d["prev_rews"][:t+1])
                target_actions.append(d["actions_norm"][t])
            mT = max(len(s) for s in states_seqs)
            h_s, lengths = pad_batch(states_seqs, mT)
            h_a, _       = pad_batch(acts_seqs,   mT)
            h_r, _       = pad_batch(rews_seqs,   mT)
            tgt = torch.from_numpy(np.stack(target_actions)).to(DEVICE)

            # Predict policy mean via .evaluate (we don't need entropies here,
            # but evaluate gives us new_logp/value too). For BC, we want the
            # MEAN action — we read it back through the action embedding by
            # calling the encoder directly is hacky; cleanest is to extract
            # mu from the agent. We expose a forward_mu helper instead.
            mu = agent_mu(agent, h_s, h_a, h_r, lengths)
            loss = ((mu - tgt) ** 2).mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item(); n += 1
        print(f"  bc epoch {ep_idx+1:2d}/{epochs}: mse={total_loss/max(1,n):.4f}")


def ep_rewards_or_zero(ep):
    return ep.get("rewards", np.zeros(ep["T"], dtype=np.float32))


def agent_mu(agent, h_s, h_a, h_r, lengths):
    """Extract the policy mean (in [-1,1]) from any agent type.

    Duck-typed on `_encode` so it works for both TransformerAgent (v1) and
    TransformerAgentV2 without importing the concrete class here."""
    if hasattr(agent, "_encode"):        # any Transformer variant
        h = agent._encode(h_s, h_a, h_r, lengths)
        mu = torch.tanh(agent.mu_head(h))
    else:                                # MLPAgent
        mu, _, _ = agent._forward_last_state(h_s, h_a, h_r, lengths)
    return mu


def collect_episode(env, agent, max_T, greedy=False):
    """Roll one episode. Returns dict of arrays of length T (number of actions taken)."""
    env.reset()
    states  = np.zeros((max_T, STATE_DIM),  dtype=np.float32)
    actions = np.zeros((max_T, ACTION_DIM), dtype=np.float32)
    logps   = np.zeros(max_T, dtype=np.float32)
    values  = np.zeros(max_T, dtype=np.float32)
    rewards = np.zeros(max_T, dtype=np.float32)
    dones   = np.zeros(max_T, dtype=np.float32)
    # for the transformer we also need the prev-action and prev-reward sequences
    prev_acts = np.zeros((max_T, ACTION_DIM), dtype=np.float32)
    prev_rews = np.zeros((max_T, 1),          dtype=np.float32)

    state = env.observe()
    T = 0
    last_action = np.zeros(ACTION_DIM, dtype=np.float32)
    last_reward = 0.0
    for t in range(max_T):
        states[t] = state
        prev_acts[t] = last_action
        prev_rews[t, 0] = last_reward

        # Pack history-up-to-now as 1-batch tensors
        h_s = torch.from_numpy(states[:t+1]).unsqueeze(0).to(DEVICE)
        h_a = torch.from_numpy(prev_acts[:t+1]).unsqueeze(0).to(DEVICE)
        h_r = torch.from_numpy(prev_rews[:t+1]).unsqueeze(0).to(DEVICE)
        lengths = torch.tensor([t+1], dtype=torch.long, device=DEVICE)

        with torch.no_grad():
            a_norm, logp, value = agent.act(h_s, h_a, h_r, lengths, training=not greedy)
        a_norm = a_norm.cpu().numpy()[0]
        actions[t] = a_norm
        logps[t]   = float(logp.item())
        values[t]  = float(value.item())

        a_real = unscale_action(a_norm)
        next_state, reward, done, info = env.step(a_real)
        rewards[t] = reward
        dones[t]   = float(done)

        state = next_state
        last_action = a_norm.astype(np.float32)
        last_reward = float(reward)
        T = t + 1
        if done:
            break

    return {
        "states":    states[:T],
        "actions":   actions[:T],
        "logps":     logps[:T],
        "values":    values[:T],
        "rewards":   rewards[:T],
        "dones":     dones[:T],
        "prev_acts": prev_acts[:T],
        "prev_rews": prev_rews[:T],
        "T":         T,
        "reached":   bool(info.get("reached", False)),
        "final_d":   env.distance_to_target(),
        "biases":    list(env.biases),
    }


def gae(rewards, values, dones, gamma=0.99, lam=0.95, last_value=0.0):
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    gae_v = 0.0
    for t in reversed(range(T)):
        nv = last_value if t == T - 1 else values[t+1]
        nd = dones[t]
        delta = rewards[t] + gamma * nv * (1 - nd) - values[t]
        gae_v = delta + gamma * lam * (1 - nd) * gae_v
        adv[t] = gae_v
    ret = adv + values
    return adv, ret


def pad_batch(seqs, max_T):
    """seqs: list of (T_i, D) arrays. Returns (B, max_T, D) tensor and (B,) lengths."""
    B = len(seqs)
    D = seqs[0].shape[1] if seqs[0].ndim == 2 else 1
    out = np.zeros((B, max_T, D), dtype=np.float32)
    lengths = np.zeros(B, dtype=np.int64)
    for i, s in enumerate(seqs):
        out[i, :s.shape[0]] = s
        lengths[i] = s.shape[0]
    return torch.from_numpy(out).to(DEVICE), torch.from_numpy(lengths).to(DEVICE)


def ppo_update(agent, optimizer, rollouts,
               clip_range=0.2, n_epochs=4, batch_size=64,
               vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5):
    """
    rollouts: list of episode dicts.
    For each timestep t in each episode, we treat the *history up to t* as the
    policy's input. So one "sample" is one (episode, t) pair.
    """
    # Flatten: each sample = (episode_idx, t)
    samples = []
    for ei, ep in enumerate(rollouts):
        for t in range(ep["T"]):
            samples.append((ei, t))
    samples = np.array(samples, dtype=np.int64)

    # Pre-compute GAE per episode
    advs_per_ep = []
    rets_per_ep = []
    for ep in rollouts:
        adv, ret = gae(ep["rewards"], ep["values"], ep["dones"], last_value=0.0)
        advs_per_ep.append(adv)
        rets_per_ep.append(ret)

    # Pull flat arrays of returns/advs for normalization
    flat_advs = np.concatenate(advs_per_ep)
    flat_advs_n = (flat_advs - flat_advs.mean()) / (flat_advs.std() + 1e-8)

    total_pol_loss = 0.0; total_v_loss = 0.0; total_ent = 0.0; n_updates = 0
    for _ in range(n_epochs):
        np.random.shuffle(samples)
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i+batch_size]
            if len(batch) < 4:
                continue

            # Build padded history tensors for each sample (history = up to and including t)
            states_seqs = []; acts_seqs = []; rews_seqs = []
            taken_actions = []; old_logps = []; adv_b = []; ret_b = []
            max_T = 0
            for (ei, t) in batch:
                ep = rollouts[ei]
                states_seqs.append(ep["states"][:t+1])
                acts_seqs.append(ep["prev_acts"][:t+1])
                rews_seqs.append(ep["prev_rews"][:t+1])
                taken_actions.append(ep["actions"][t])
                old_logps.append(ep["logps"][t])
                # find flat index for adv/ret
                # easier: precompute offsets
                if "_flat_offset" not in ep:
                    pass
                max_T = max(max_T, t+1)

            # Compute flat indices into advs_per_ep / rets_per_ep
            for (ei, t) in batch:
                adv_b.append(advs_per_ep[ei][t])
                ret_b.append(rets_per_ep[ei][t])

            h_s, lengths = pad_batch(states_seqs, max_T)
            h_a, _       = pad_batch(acts_seqs,   max_T)
            h_r, _       = pad_batch(rews_seqs,   max_T)
            taken = torch.from_numpy(np.stack(taken_actions)).to(DEVICE)
            old_lp = torch.from_numpy(np.array(old_logps, dtype=np.float32)).to(DEVICE)
            advb  = torch.from_numpy(np.array(adv_b,  dtype=np.float32)).to(DEVICE)
            retb  = torch.from_numpy(np.array(ret_b,  dtype=np.float32)).to(DEVICE)
            advb_n = (advb - advb.mean()) / (advb.std() + 1e-8)

            new_lp, value, ent = agent.evaluate(h_s, h_a, h_r, lengths, taken)
            ratio = (new_lp - old_lp).exp()
            surr1 = ratio * advb_n
            surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * advb_n
            pol_loss = -torch.min(surr1, surr2).mean()
            v_loss   = F.mse_loss(value, retb)
            ent_mean = ent.mean()

            loss = pol_loss + vf_coef * v_loss - ent_coef * ent_mean

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            optimizer.step()

            total_pol_loss += pol_loss.item()
            total_v_loss   += v_loss.item()
            total_ent      += ent_mean.item()
            n_updates      += 1

    return {
        "pol_loss":  total_pol_loss / max(1, n_updates),
        "v_loss":    total_v_loss   / max(1, n_updates),
        "entropy":   total_ent      / max(1, n_updates),
        "n_updates": n_updates,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent",     choices=["mlp", "transformer"], default="transformer")
    parser.add_argument("--episodes",  type=int, default=200)
    parser.add_argument("--seed",      type=int, default=0)
    parser.add_argument("--tag",       default="run")
    parser.add_argument("--out-dir",   default="results")
    parser.add_argument("--lr",        type=float, default=3e-4)
    parser.add_argument("--update-every", type=int, default=4)
    parser.add_argument("--ent-coef",  type=float, default=0.01)
    parser.add_argument("--bc-episodes", type=int, default=0,
                        help="If > 0, generate this many hand-policy demo episodes "
                             "and BC-pretrain the actor before PPO.")
    parser.add_argument("--bc-epochs", type=int, default=20)
    parser.add_argument("--bc-only", action="store_true",
                        help="If set with --bc-episodes>0, skip PPO and just evaluate the BC policy.")
    parser.add_argument("--ppo-lr-after-bc", type=float, default=3e-5,
                        help="Lower LR for PPO finetuning after BC warm-start.")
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
    print(f"agent={args.agent}  device={DEVICE}  params={n_params}")

    # ---------- optional BC warm-start ----------
    if args.bc_episodes > 0:
        demos = collect_demos(env, n_episodes=args.bc_episodes,
                              rng=np.random.default_rng(args.seed + 999),
                              jitter_amp=1.0, jitter_sigma=0.1, jitter_offset=0.1)
        bc_optim = torch.optim.Adam(agent.parameters(), lr=1e-3, eps=1e-5)
        bc_pretrain(agent, demos, bc_optim, epochs=args.bc_epochs)
        # Shrink exploration noise so PPO doesn't immediately re-explore away
        # from the cloned mean. std = exp(-1.5) ~= 0.22 — same order as the
        # action-coordinate band PPO will refine.
        with torch.no_grad():
            agent.log_std.fill_(-1.5)
        print("[bc] set log_std to -1.5 (std ~ 0.22) for PPO finetuning")
        # Lower PPO LR so finetuning doesn't destroy the warm start
        for g in optimizer.param_groups:
            g["lr"] = args.ppo_lr_after_bc
        print(f"[bc] dropped PPO LR to {args.ppo_lr_after_bc} for finetune")
        # Save BC-only checkpoint for later eval-without-finetune comparison
        torch.save(agent.state_dict(), os.path.join(out, "agent_bc_only.pt"))

    log_rows = []
    pending = []
    t0 = time.time()
    for ep in range(1, args.episodes + 1):
        rollout = collect_episode(env, agent, MAX_ACTIONS_PER_EPISODE,
                                   greedy=args.bc_only)
        pending.append(rollout)
        log_rows.append({
            "episode":     ep,
            "reward":      float(rollout["rewards"].sum()),
            "T":           int(rollout["T"]),
            "reached":     int(rollout["reached"]),
            "final_d":     float(rollout["final_d"]),
            "n_biases":    int(len(rollout["biases"])),
            "bias_amp_sum": float(sum(b[2] for b in rollout["biases"])),
            "ent_coef":    args.ent_coef,
        })

        if ep % args.update_every == 0 and not args.bc_only:
            stats = ppo_update(agent, optimizer, pending,
                                ent_coef=args.ent_coef)
            pending = []
            log_rows[-1].update(stats)
        elif args.bc_only:
            pending = []

        if ep % 10 == 0 or ep == 1:
            recent = log_rows[-10:]
            sr = np.mean([r["reached"] for r in recent])
            mr = np.mean([r["reward"]  for r in recent])
            md = np.mean([r["final_d"] for r in recent])
            print(f"[{args.agent} ep {ep:4d}/{args.episodes}] "
                  f"success_rate_10={sr:.2f}  mean_reward={mr:+7.2f}  "
                  f"mean_final_d={md:.3f}  "
                  f"elapsed={time.time()-t0:.1f}s")

    # ---- save log + checkpoint ----
    import csv
    # Union of keys across all rows (update episodes add PPO stats)
    keys = []
    seen = set()
    for r in log_rows:
        for k in r.keys():
            if k not in seen:
                keys.append(k); seen.add(k)
    with open(os.path.join(out, "log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(log_rows)
    torch.save(agent.state_dict(), os.path.join(out, "agent.pt"))
    print(f"Done. Wrote {out}/")


if __name__ == "__main__":
    main()
