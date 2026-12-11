"""Collect per-frame protein trajectories for the pathway-distortion audit (Fig 6).

Produces protein_trajs.npz in the format audit_protein.py expects:
    trajs = [ {policy, cv, feat, V}, ... ]
where per frame:
    cv   = CV1 (Mg-P distance, A)
    feat = CV2 (Arg789 NH1 - Glu63 OE2 distance, A) — orthogonal feature
    V    = applied bias potential energy at that frame (kJ/mol; 0 for unbiased)

Policies collected:
    hand      — biased push with the composite-CV hand policy (deposits Gaussians)
    unbiased  — plain MD from the start state, no bias (V = 0)
    checkpoint (optional) — a trained agent rolled greedily

Bias energy is computed analytically from the deposited Gaussians evaluated at
each frame's composite CV, so it is exactly the perturbation the DHAM step
must remove.

Run (reduced MD for a local pass):
  PYTHONPATH=src python src/collect_protein_trajs.py --episodes 3 \
      --propagation-steps 1000 --max-actions 30 --out protein_trajs.npz
"""
import os, sys, argparse, time
import numpy as np
import openmm
import openmm.unit as unit
import openmm.app as omm_app

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from env_protein_two_feature import (
    ProteinTwoFeatureEnv, composite_cv, PROFILE_TEMPLATE_LINEAR,
    CV1_MG_INDEX, CV1_P_INDEX, CV2_ARG_INDEX, CV2_GLU_INDEX,
    T_KELVIN, FRIC, STEPSIZE, MAX_ACTIONS_PER_EPISODE,
)
from hand_policy_two_feature import hand_action_norm


def _bias_energy_kj(composite, biases, profile):
    """Sum of deposited Gaussians at a given composite CV. amp stored in kcal."""
    V = 0.0
    for b in biases:
        A = float(b["amp"]) * 4.184
        mu = float(b["center"]); sg = max(1e-6, float(b["sigma"]))
        V += A * np.exp(-((composite - mu) ** 2) / (2.0 * sg * sg))
    return float(V)


def collect_biased(env, policy, agent, rng, n_episodes, max_actions, profile,
                   action_jitter_std=0.0):
    """Run a biasing policy; record per-frame (cv1, cv2, V) across all frames."""
    import torch
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trajs = []
    for ep in range(n_episodes):
        env.reset()
        cv, feat, V = [], [], []
        states, prev_acts, prev_rews = [], [], []
        last_a = np.zeros(3, dtype=np.float32); last_r = 0.0
        for t in range(max_actions):
            if policy == "hand":
                a = hand_action_norm(env.current_composite)
            else:  # checkpoint
                states.append(env.observe()); prev_acts.append(last_a.copy()); prev_rews.append([last_r])
                h_s = torch.from_numpy(np.array(states, dtype=np.float32)).unsqueeze(0).to(DEVICE)
                h_a = torch.from_numpy(np.array(prev_acts, dtype=np.float32)).unsqueeze(0).to(DEVICE)
                h_r = torch.from_numpy(np.array(prev_rews, dtype=np.float32)).unsqueeze(0).to(DEVICE)
                from train import agent_mu
                lengths = torch.tensor([t+1], dtype=torch.long, device=DEVICE)
                with torch.no_grad():
                    a = np.clip(agent_mu(agent, h_s, h_a, h_r, lengths).cpu().numpy()[0], -1, 1).astype(np.float32)
            _, r, done, info = env.step(a)
            last_a = a; last_r = float(r)
            # per-frame bias energy from the full set of deposited biases
            for fr in info["trace"]:
                cv.append(fr["cv1_A"]); feat.append(fr["cv2_A"])
                V.append(_bias_energy_kj(fr["composite_cv"], env.biases, profile))
            if done:
                break
        trajs.append({"policy": policy,
                      "cv": np.asarray(cv, dtype=float),
                      "feat": np.asarray(feat, dtype=float),
                      "V": np.asarray(V, dtype=float)})
        print(f"  [{policy}] ep{ep+1}: {len(cv)} frames  "
              f"cv1 {cv[0]:.2f}->{cv[-1]:.2f}  cv2 {feat[0]:.2f}->{feat[-1]:.2f}")
    return trajs


def collect_unbiased(env, n_episodes, n_frames, dcdfreq):
    """Plain MD from the start state, no bias. V = 0 everywhere."""
    trajs = []
    for ep in range(n_episodes):
        system = openmm.XmlSerializer.deserialize(env.base_system_xml)
        integrator = openmm.LangevinIntegrator(T_KELVIN * unit.kelvin, FRIC, STEPSIZE)
        sim = omm_app.Simulation(env.psf.topology, system, integrator, platform=env.platform)
        sim.context.setPositions(env._cached_init_positions)
        sim.context.setVelocitiesToTemperature(T_KELVIN * unit.kelvin)
        cv, feat = [], []
        for _ in range(n_frames):
            integrator.step(dcdfreq)
            st = sim.context.getState(getPositions=True)
            pos_A = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)) * 10.0
            cv.append(float(np.linalg.norm(pos_A[CV1_MG_INDEX] - pos_A[CV1_P_INDEX])))
            feat.append(float(np.linalg.norm(pos_A[CV2_ARG_INDEX] - pos_A[CV2_GLU_INDEX])))
        del sim, integrator
        trajs.append({"policy": "unbiased",
                      "cv": np.asarray(cv, dtype=float),
                      "feat": np.asarray(feat, dtype=float),
                      "V": np.zeros(len(cv), dtype=float)})
        print(f"  [unbiased] ep{ep+1}: {len(cv)} frames  cv1 {cv[0]:.2f}->{cv[-1]:.2f}")
    return trajs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--propagation-steps", type=int, default=1000)
    ap.add_argument("--dcdfreq", type=int, default=50)
    ap.add_argument("--max-actions", type=int, default=30)
    ap.add_argument("--profile", default=PROFILE_TEMPLATE_LINEAR)
    ap.add_argument("--checkpoint", default=None,
                    help="optional .pt to also collect a greedy 'checkpoint' policy")
    ap.add_argument("--arch", choices=["v1", "v2"], default="v1")
    ap.add_argument("--out", default="protein_trajs.npz")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    env = ProteinTwoFeatureEnv(composite_profile=args.profile,
                               propagation_steps=args.propagation_steps,
                               dcdfreq=args.dcdfreq)
    max_actions = min(args.max_actions, MAX_ACTIONS_PER_EPISODE)
    n_blocks = max(1, args.propagation_steps // args.dcdfreq)

    all_trajs = []
    t0 = time.time()
    print("[collect] hand (biased) ...")
    all_trajs += collect_biased(env, "hand", None, rng, args.episodes, max_actions, args.profile)

    if args.checkpoint and os.path.exists(args.checkpoint):
        import torch
        from agents import TransformerAgent, TransformerAgentV2
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Agent = TransformerAgentV2 if args.arch == "v2" else TransformerAgent
        agent = Agent(6, 3, max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
        sd = torch.load(args.checkpoint, map_location=DEVICE, weights_only=True)
        msd = agent.state_dict()
        keep = {k: v for k, v in sd.items() if k in msd and tuple(msd[k].shape) == tuple(v.shape)}
        msd.update(keep); agent.load_state_dict(msd)
        print(f"[collect] checkpoint (greedy) — warm {len(keep)}/{len(sd)} tensors ...")
        all_trajs += collect_biased(env, "checkpoint", agent, rng, args.episodes, max_actions, args.profile)

    print("[collect] unbiased ...")
    all_trajs += collect_unbiased(env, args.episodes, max_actions * n_blocks, args.dcdfreq)

    out_path = args.out if os.path.isabs(args.out) else os.path.join(os.getcwd(), args.out)
    np.savez(out_path, trajs=np.array(all_trajs, dtype=object))
    print(f"\n[collect] wrote {len(all_trajs)} trajectories to {out_path}  "
          f"(total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
