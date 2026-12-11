"""Transformer BC + DAgger trainer for the two-feature protein environment."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from openmm import OpenMMException

HERE = Path(__file__).resolve().parent
# agents.py / train.py live alongside this module in src/ (repointed from the
# original cluster path).
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from agents import MLPAgent, TransformerAgent, TransformerAgentV2  # noqa: E402
from train import agent_mu, bc_pretrain  # noqa: E402

from env_protein_two_feature import (  # noqa: E402
    ACTION_DIM,
    ACTION_HIGH,
    ACTION_LOW,
    MAX_ACTIONS_PER_EPISODE,
    PROFILE_TEMPLATE_LINEAR,
    PROFILE_THRESHOLD_CLIPPED,
    STATE_DIM,
    SUPPORTED_PROFILES,
    TARGET_CV1_A,
    TARGET_CV2_A,
    ProteinTwoFeatureEnv,
    direction_check,
)
from hand_policy_two_feature import hand_action_norm  # noqa: E402


DEFAULT_CHECKPOINT = HERE.parent / "checkpoints" / "transformer_protein_t8_dagger.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_agent(agent_name: str, arch: str):
    if agent_name == "mlp":
        return MLPAgent(STATE_DIM, ACTION_DIM).to(DEVICE)
    if arch == "v2":
        return TransformerAgentV2(STATE_DIM, ACTION_DIM, max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    return TransformerAgent(STATE_DIM, ACTION_DIM, max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)


def load_checkpoint_compatible(agent, checkpoint: Path) -> dict[str, object]:
    report: dict[str, object] = {
        "checkpoint": str(checkpoint),
        "exists": checkpoint.exists(),
        "loaded_keys": [],
        "skipped_missing_in_model": [],
        "skipped_shape_mismatch": [],
        "model_missing_after_load": [],
    }
    if not checkpoint.exists():
        return report
    try:
        raw = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    except TypeError:
        raw = torch.load(checkpoint, map_location=DEVICE)
    state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    model_state = agent.state_dict()
    compatible = {}
    for key, value in state.items():
        if key not in model_state:
            report["skipped_missing_in_model"].append(key)
        elif tuple(model_state[key].shape) != tuple(value.shape):
            report["skipped_shape_mismatch"].append(
                {"key": key, "checkpoint_shape": list(value.shape), "model_shape": list(model_state[key].shape)}
            )
        else:
            compatible[key] = value
            report["loaded_keys"].append(key)
    model_state.update(compatible)
    agent.load_state_dict(model_state, strict=True)
    report["model_missing_after_load"] = [k for k in model_state if k not in compatible and k in state]
    report["n_loaded"] = len(report["loaded_keys"])
    report["n_checkpoint_keys"] = len(state)
    return report


def write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def collect_demo_episode(env, rng, jitter=True, max_actions=MAX_ACTIONS_PER_EPISODE):
    env.reset()
    states, prev_acts, prev_rews, actions_norm = [], [], [], []
    last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
    last_reward = 0.0
    info = {"reached": False}
    for _ in range(max_actions):
        states.append(env.observe())
        prev_acts.append(last_action_norm.copy())
        prev_rews.append([last_reward])
        if jitter:
            amp = float(np.clip(5.5 + 0.4 * rng.standard_normal(), ACTION_LOW[0], ACTION_HIGH[0]))
            sigma = float(np.clip(0.7 + 0.08 * rng.standard_normal(), ACTION_LOW[1], ACTION_HIGH[1]))
            offset = float(np.clip(1.0 + 0.15 * rng.standard_normal(), ACTION_LOW[2], ACTION_HIGH[2]))
            action = hand_action_norm(env.current_composite, amp=amp, sigma=sigma, offset=offset)
        else:
            action = hand_action_norm(env.current_composite)
        actions_norm.append(action)
        _, reward, done, info = env.step(action)
        last_action_norm = action
        last_reward = float(reward)
        if done:
            break
    return {
        "states": np.array(states, dtype=np.float32),
        "prev_acts": np.array(prev_acts, dtype=np.float32),
        "prev_rews": np.array(prev_rews, dtype=np.float32),
        "actions_norm": np.array(actions_norm, dtype=np.float32),
        "T": len(states),
        "reached": bool(info.get("reached", False)),
        "final_cv1": float(env.current_cv1),
        "final_cv2": float(env.current_cv2),
        "final_composite": float(env.current_composite),
    }


def rollout_and_relabel(env, agent, rng, action_jitter_std=0.05, max_actions=MAX_ACTIONS_PER_EPISODE):
    env.reset()
    states, prev_acts, prev_rews, expert_acts_norm = [], [], [], []
    last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
    last_reward = 0.0
    info = {"reached": False}
    for t in range(max_actions):
        states.append(env.observe())
        prev_acts.append(last_action_norm.copy())
        prev_rews.append([last_reward])
        expert_acts_norm.append(hand_action_norm(env.current_composite).astype(np.float32))
        h_s = torch.from_numpy(np.array(states, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_a = torch.from_numpy(np.array(prev_acts, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_r = torch.from_numpy(np.array(prev_rews, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        lengths = torch.tensor([t + 1], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            action = agent_mu(agent, h_s, h_a, h_r, lengths).cpu().numpy()[0]
        if action_jitter_std > 0:
            action = action + action_jitter_std * rng.standard_normal(ACTION_DIM)
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        _, reward, done, info = env.step(action)
        last_action_norm = action
        last_reward = float(reward)
        if done:
            break
    return {
        "states": np.array(states, dtype=np.float32),
        "prev_acts": np.array(prev_acts, dtype=np.float32),
        "prev_rews": np.array(prev_rews, dtype=np.float32),
        "actions_norm": np.array(expert_acts_norm, dtype=np.float32),
        "T": len(states),
        "reached": bool(info.get("reached", False)),
        "final_cv1": float(env.current_cv1),
        "final_cv2": float(env.current_cv2),
        "final_composite": float(env.current_composite),
    }


def evaluate(env, agent, n_episodes, max_actions=MAX_ACTIONS_PER_EPISODE):
    successes, finals1, finals2, finals_comp, lengths = 0, [], [], [], []
    if n_episodes <= 0:
        return {"success_rate": 0.0, "mean_final_cv1": 0.0, "mean_final_cv2": 0.0, "mean_T": 0.0, "n": 0}
    for ep in range(n_episodes):
        env.reset()
        states, prev_acts, prev_rews = [], [], []
        last_action_norm = np.zeros(ACTION_DIM, dtype=np.float32)
        last_reward = 0.0
        info = {"reached": False}
        for t in range(max_actions):
            states.append(env.observe())
            prev_acts.append(last_action_norm.copy())
            prev_rews.append([last_reward])
            h_s = torch.from_numpy(np.array(states, dtype=np.float32)).unsqueeze(0).to(DEVICE)
            h_a = torch.from_numpy(np.array(prev_acts, dtype=np.float32)).unsqueeze(0).to(DEVICE)
            h_r = torch.from_numpy(np.array(prev_rews, dtype=np.float32)).unsqueeze(0).to(DEVICE)
            lengths_tensor = torch.tensor([t + 1], dtype=torch.long, device=DEVICE)
            with torch.no_grad():
                action = agent_mu(agent, h_s, h_a, h_r, lengths_tensor).cpu().numpy()[0]
            action = np.clip(action, -1.0, 1.0).astype(np.float32)
            try:
                _, reward, done, info = env.step(action)
            except OpenMMException as exc:
                print(f"[eval ep {ep}] OpenMM failure at action {t + 1}: {exc}")
                info = {"reached": False}
                break
            last_action_norm = action
            last_reward = float(reward)
            if done:
                break
        successes += int(info.get("reached", False))
        finals1.append(env.current_cv1)
        finals2.append(env.current_cv2)
        finals_comp.append(env.current_composite)
        lengths.append(t + 1)
    return {
        "success_rate": successes / n_episodes,
        "mean_final_cv1": float(np.mean(finals1)),
        "mean_final_cv2": float(np.mean(finals2)),
        "mean_final_composite": float(np.mean(finals_comp)),
        "mean_T": float(np.mean(lengths)),
        "n": n_episodes,
    }


def run_dry_run(args) -> None:
    out = Path(args.out_dir) / "dry_run"
    out.mkdir(parents=True, exist_ok=True)
    env = ProteinTwoFeatureEnv(
        composite_profile=args.composite_profile,
        propagation_steps=args.smoke_steps,
        dcdfreq=max(1, args.smoke_steps),
        minimize=not args.no_minimize,
    )
    agent = make_agent(args.agent, args.arch)
    ckpt_report = load_checkpoint_compatible(agent, Path(args.checkpoint))
    env.biases.append({"amp": 1.0, "sigma": 0.5, "center": env.current_composite, "offset": 0.0})
    dry_system = env._build_system_with_biases()
    summary = env.dry_run_summary()
    summary.update({"device": str(DEVICE), "checkpoint_report": ckpt_report, "dry_force_count": dry_system.getNumForces()})
    write_json(out / "dry_run_summary.json", summary)
    write_json(Path("reports/checkpoint_compatibility.json"), ckpt_report)
    Path("reports/checkpoint_compatibility.md").write_text(
        "# Checkpoint Compatibility\n\n"
        f"- Checkpoint: `{ckpt_report['checkpoint']}`\n"
        f"- Exists: `{ckpt_report['exists']}`\n"
        f"- Loaded matching keys: `{ckpt_report.get('n_loaded', 0)}`\n"
        f"- Checkpoint keys: `{ckpt_report.get('n_checkpoint_keys', 0)}`\n"
        f"- Missing in model: `{len(ckpt_report.get('skipped_missing_in_model', []))}`\n"
        f"- Shape mismatches: `{len(ckpt_report.get('skipped_shape_mismatch', []))}`\n",
        encoding="utf-8",
    )
    Path("reports/training_configuration.md").write_text(
        "# Training Configuration\n\n"
        "Status: configuration recorded during dry-run; no training was run.\n\n"
        f"- Agent: `{args.agent}`\n"
        f"- Architecture: `{args.arch}`\n"
        f"- Composite profile: `{args.composite_profile}`\n"
        f"- Seed demos: `{args.seed_demos}`\n"
        f"- BC epochs: `{args.seed_bc_epochs}`\n"
        f"- DAgger iterations: `{args.iters}`\n"
        f"- Episodes per iteration: `{args.episodes_per_iter}`\n"
        f"- Eval episodes: `{args.eval_episodes}`\n"
        f"- Checkpoint: `{args.checkpoint}`\n"
        f"- Device resolved by PyTorch: `{DEVICE}`\n",
        encoding="utf-8",
    )
    Path("reports/dry_run.md").write_text(
        "# Dry Run\n\n"
        f"- Composite profile: `{args.composite_profile}`\n"
        f"- Initial CV1: `{summary['initial_cv1_A']:.6f} A`\n"
        f"- Initial CV2: `{summary['initial_cv2_A']:.6f} A`\n"
        f"- Initial composite: `{summary['initial_composite']:.6f}`\n"
        f"- Dry force count after adding one Gaussian: `{summary['dry_force_count']}`\n"
        f"- Checkpoint loaded keys: `{ckpt_report.get('n_loaded', 0)}`\n"
        "- No production MD or training was run.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


def run_smoke(args) -> None:
    out = Path(args.out_dir) / f"smoke_{args.composite_profile}"
    out.mkdir(parents=True, exist_ok=True)
    env = ProteinTwoFeatureEnv(composite_profile=args.composite_profile, propagation_steps=args.smoke_steps, dcdfreq=max(1, args.smoke_steps // 2))
    rows = []
    for i, action in enumerate([hand_action_norm(env.current_composite), hand_action_norm(env.current_composite, offset=0.5)], 1):
        _, reward, done, info = env.step(action)
        rows.append({"action_index": i, "reward": reward, "done": done, **{k: v for k, v in info.items() if k != "trace"}})
        if done:
            break
    with (out / "smoke_log.csv").open("w", newline="", encoding="utf-8") as f:
        keys = sorted(rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    env.write_endpoint_pdb(out / "smoke_endpoint.pdb")
    print(f"Wrote smoke output to {out}")


def run_training(args) -> None:
    out = Path(args.out_dir) / f"two_feature_{args.composite_profile}_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "resolved_config.json", vars(args))
    max_actions = min(args.max_actions, MAX_ACTIONS_PER_EPISODE)
    env = ProteinTwoFeatureEnv(
        composite_profile=args.composite_profile,
        propagation_steps=args.propagation_steps,
        dcdfreq=args.dcdfreq,
    )
    print(f"[cfg] profile={args.composite_profile} prop_steps={args.propagation_steps} "
          f"dcdfreq={args.dcdfreq} max_actions={max_actions} device={DEVICE}")
    agent = make_agent(args.agent, args.arch)
    ckpt_report = load_checkpoint_compatible(agent, Path(args.checkpoint))
    write_json(out / "checkpoint_compatibility.json", ckpt_report)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    rng = np.random.default_rng(args.seed + 999)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    demos = []
    manifest_rows = []
    for i in range(args.seed_demos):
        demo = collect_demo_episode(env, rng, max_actions=max_actions)
        demos.append(demo)
        manifest_rows.append({"demo_index": i, "T": demo["T"], "reached": demo["reached"], "final_cv1": demo["final_cv1"], "final_cv2": demo["final_cv2"]})
    with (out / "demonstration_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    bc_pretrain(agent, demos, optimizer, epochs=args.seed_bc_epochs)
    log = []
    e0 = evaluate(env, agent, args.eval_episodes, max_actions=max_actions)
    log.append({"iter": 0, "n_demos": sum(d["T"] for d in demos), **e0})
    for iteration in range(1, args.iters + 1):
        new_demos = []
        reached = 0
        for _ in range(args.episodes_per_iter):
            demo = rollout_and_relabel(env, agent, rng, action_jitter_std=args.action_jitter,
                                       max_actions=max_actions)
            reached += int(demo["reached"])
            new_demos.append(demo)
        demos.extend(new_demos)
        bc_pretrain(agent, demos, optimizer, epochs=args.retrain_epochs)
        e = evaluate(env, agent, args.eval_episodes, max_actions=max_actions)
        log.append({"iter": iteration, "n_demos": sum(d["T"] for d in demos), "rollout_success": reached / args.episodes_per_iter, **e})
    with (out / "log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(log)
    torch.save(agent.state_dict(), out / "agent.pt")
    with (out / "demos.pkl").open("wb") as f:
        pickle.dump(demos, f)
    print(f"Wrote training output to {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["mlp", "transformer"], default="transformer")
    parser.add_argument("--arch", choices=["v1", "v2"], default="v1")
    parser.add_argument("--composite-profile", choices=SUPPORTED_PROFILES, default=PROFILE_TEMPLATE_LINEAR)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--seed-demos", type=int, default=4)
    parser.add_argument("--seed-bc-epochs", type=int, default=80)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--episodes-per-iter", type=int, default=6)
    parser.add_argument("--retrain-epochs", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="dagger")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--action-jitter", type=float, default=0.05)
    parser.add_argument("--propagation-steps", type=int, default=5000,
                        help="MD steps per action (production 5000 = 10 ps; lower for local pilots).")
    parser.add_argument("--dcdfreq", type=int, default=40,
                        help="record CV every this many MD steps.")
    parser.add_argument("--max-actions", type=int, default=MAX_ACTIONS_PER_EPISODE,
                        help="cap actions per episode (production 80; lower for local pilots).")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=80)
    parser.add_argument("--no-minimize", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run(args)
    elif args.smoke:
        run_smoke(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
