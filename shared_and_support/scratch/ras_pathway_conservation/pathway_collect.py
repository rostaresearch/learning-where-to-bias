"""
Collect per-action MECHANISM-COORDINATE trajectories from the BC Mg-shell policy,
for the Ras pathway-conservation analysis (the eval only saved FINAL CV values).

For each greedy episode, records per action the 6-vector:
  cv1     = Mg-P        (phosphate leaving)
  cv2     = Mg-O3B      (extra GDP beta-oxygen releasing; tridentate->monodentate)
  cn      = Mg-water CN (water entering the vacated site)
  d_thr35 = Mg-Thr35 OG1 (switch-I disengagement)
  d_o2b   = Mg-O2B      (the other beta-oxygen)
  d_ser17 = Mg-Ser17 OG (should stay coordinated)

Row 0 is the bound start state; subsequent rows are post-action.
Saves variable-length episodes to an npz (object array) + a JSON summary.

Run on markov in Arash's rl env, importing his src (same as gen_endpoints.py).
"""
import argparse, os, json
import numpy as np
import torch
from openmm import unit

from env_protein_mgcv import ProteinMgCVEnv, STATE_DIM, ACTION_DIM, MAX_ACTIONS_PER_EPISODE
from agents import TransformerAgent
from train import agent_mu, DEVICE

MG, P, O3B, O2B, THR35, SER17 = 7799, 7840, 7839, 7838, 526, 241
COLUMNS = ["cv1_MgP", "cv2_MgO3B", "cn_water", "d_MgThr35", "d_MgO2B", "d_MgSer17"]


def _row(env, cn):
    st = env.sim.context.getState(getPositions=True)
    pos = np.asarray(st.getPositions().value_in_unit(unit.nanometer)) * 10.0
    d = lambda i, j: float(np.linalg.norm(pos[i] - pos[j]))
    return [d(MG, P), d(MG, O3B), float(cn), d(MG, THR35), d(MG, O2B), d(MG, SER17)]


def episode(env, agent, max_actions, seed):
    env.rng = np.random.default_rng(seed)
    env.reset()
    env.observe()  # sets current_cv1/cv2/cn
    rows = [_row(env, getattr(env, "current_cn", np.nan))]  # bound start
    states, prev_acts, prev_rews = [], [], []
    last_a = np.zeros(ACTION_DIM, np.float32); last_r = 0.0; info = {"reached": False}
    for t in range(max_actions):
        states.append(env.observe()); prev_acts.append(last_a.copy()); prev_rews.append([last_r])
        h_s = torch.from_numpy(np.array(states, np.float32)).unsqueeze(0).to(DEVICE)
        h_a = torch.from_numpy(np.array(prev_acts, np.float32)).unsqueeze(0).to(DEVICE)
        h_r = torch.from_numpy(np.array(prev_rews, np.float32)).unsqueeze(0).to(DEVICE)
        L = torch.tensor([t + 1], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            a = np.clip(agent_mu(agent, h_s, h_a, h_r, L).cpu().numpy()[0], -1, 1).astype(np.float32)
        _, r, done, info = env.step(a); last_a = a; last_r = float(r)
        rows.append(_row(env, info.get("cn", np.nan)))
        if done:
            break
    return np.array(rows, np.float32), bool(info.get("reached", False)), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed0", type=int, default=40000)
    ap.add_argument("--max-actions", type=int, default=60)
    ap.add_argument("--propagation-steps", type=int, default=1000)
    ap.add_argument("--out-dir", default="pathways")
    ap.add_argument("--cv1-only", action="store_true",
                    help="CV2-bias ablation: same policy, Mg-shell (CV2) hill amplitude forced to 0")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    env = ProteinMgCVEnv(verbose=True, propagation_steps=args.propagation_steps)
    if args.cv1_only:
        _orig_a2b = env._action_to_biases
        def _cv1_only(a_norm):
            b1, b2 = _orig_a2b(a_norm)
            return b1, (0.0, b2[1], b2[2])   # zero the CV2 (Mg-O3B) hill amplitude
        env._action_to_biases = _cv1_only
        print("[pathway] CV1-ONLY ablation: CV2 hill amplitude forced to 0", flush=True)
    agent = TransformerAgent(STATE_DIM, ACTION_DIM, max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    agent.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE, weights_only=True))
    agent.eval()
    print(f"[pathway] {args.checkpoint} n={args.n} cols={COLUMNS}", flush=True)

    def save(trajs, reached, summary):
        # write to a .partial then rename, so a reader never sees a half-written npz
        tmp = os.path.join(args.out_dir, "pathways.partial.npz")
        np.savez(tmp, trajs=np.array(trajs, dtype=object), reached=np.array(reached),
                 columns=np.array(COLUMNS), seeds=np.array([s["seed"] for s in summary]))
        os.replace(tmp, os.path.join(args.out_dir, "pathways.npz"))
        json.dump({"checkpoint": args.checkpoint, "columns": COLUMNS, "n": args.n,
                   "n_done": len(trajs), "n_reached": int(sum(reached)), "episodes": summary},
                  open(os.path.join(args.out_dir, "pathways_summary.json"), "w"), indent=2)

    trajs, reached, summary = [], [], []
    for k in range(args.n):
        seed = args.seed0 + k
        traj, ok, info = episode(env, agent, args.max_actions, seed)
        trajs.append(traj); reached.append(ok)
        summary.append({"seed": seed, "reached": ok, "T": int(traj.shape[0]),
                        "cv1_final": float(traj[-1, 0]), "cv2_final": float(traj[-1, 1]),
                        "cn_final": float(traj[-1, 2]), "cv1_max": float(np.nanmax(traj[:, 0])),
                        "cn_max": float(np.nanmax(traj[:, 2]))})
        print(f"  ep {k} seed {seed}: reached={ok} T={traj.shape[0]} "
              f"cv1={traj[-1,0]:.2f} cv2={traj[-1,1]:.2f} cn={traj[-1,2]:.2f} "
              f"thr35={traj[-1,3]:.2f}", flush=True)
        save(trajs, reached, summary)   # incremental: valid npz after every episode

    print(f"[pathway] {sum(reached)}/{args.n} reached -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
