"""Long unbiased extension from a Ras-policy biased endpoint, logging per-frame
R68-E37, whole-protein Cα RMSD, Switch I Cα RMSD, and Switch II Cα RMSD to 4Q21.

Re-runs a greedy eval episode with the trained policy (v2 = R68-E37 bias, target
4 Å), takes the biased endpoint, then propagates unbiased MD for `--ns` ns and
logs every `--log-ps` ps.

This is the validation v1 failed: with R68-E37 only at 8 Å, SW1/SW2 didn't
follow. With v2 driving R68-E37 to ~4.3 Å (essentially salt-bridge formed),
the question is whether SW1/SW2 now rearrange under unbiased dynamics.
"""
import os, sys, time, json, argparse
import numpy as np
import torch
import openmm
import openmm.unit as unit
import openmm.app as omm_app

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env_ras_g2g import (RasG2GEnv, ACTION_DIM, STATE_DIM, MAX_ACTIONS_PER_EPISODE,
                          ATOM_NE_R68, ATOM_OE2_E37, T_KELVIN, FRIC, STEPSIZE)
from agents import TransformerAgent
from train import agent_mu

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REF_4Q21 = os.path.expanduser("~/rl_workspace/ras_g2g_src/4q21.pdb")

SW1_RES = list(range(30, 41))   # Switch I
SW2_RES = list(range(60, 76))   # Switch II


def kabsch_rmsd(P, Q):
    P = P - P.mean(0); Q = Q - Q.mean(0)
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt(np.mean(np.sum((P @ R.T - Q) ** 2, axis=1))))


def resolve_protein_ca(psf):
    out = []
    for i, a in enumerate(psf.atom_list):
        r = getattr(a, "residue", None)
        if r is None or r.system != "PROA": continue
        if a.name == "CA": out.append((r.idx, i))
    return out


def load_4q21_ca(target_resids):
    pdb = omm_app.PDBFile(REF_4Q21)
    by_resi = {}
    for atom in pdb.topology.atoms():
        if atom.name != "CA": continue
        resi = int(atom.residue.id)
        if resi in target_resids:
            by_resi[resi] = pdb.positions[atom.index].value_in_unit(unit.nanometer)
    return by_resi


def collect_aligned(psf_ca_pairs, resids_of_interest, ref_by_resi):
    sys_idx = []; tgt_A = []
    for resi, ai in psf_ca_pairs:
        if resi in resids_of_interest and resi in ref_by_resi:
            sys_idx.append(ai)
            tgt_A.append(np.asarray(ref_by_resi[resi], dtype=float) * 10.0)
    return np.asarray(sys_idx, dtype=int), np.asarray(tgt_A)


def greedy_eval_to_endpoint(env, agent):
    env.reset()
    states, prev_acts, prev_rews = [], [], []
    last_action = np.zeros(ACTION_DIM, dtype=np.float32)
    last_reward = 0.0
    for t in range(MAX_ACTIONS_PER_EPISODE):
        states.append(env.observe()); prev_acts.append(last_action.copy()); prev_rews.append([last_reward])
        h_s = torch.from_numpy(np.array(states,    dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_a = torch.from_numpy(np.array(prev_acts, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        h_r = torch.from_numpy(np.array(prev_rews, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        lengths = torch.tensor([t+1], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            mu = agent_mu(agent, h_s, h_a, h_r, lengths)
        a = np.clip(mu.cpu().numpy()[0], -1.0, 1.0).astype(np.float32)
        _, r, done, info = env.step(a)
        last_action = a; last_reward = float(r)
        if done: break
    print(f"  greedy eval done in {t+1} actions; final R68-E37 = {env.current_cv:.2f} Å")
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="results_ras/transformer_bigwin_v2/agent.pt")
    ap.add_argument("--ns",         type=float, default=3.0)
    ap.add_argument("--log-ps",     type=float, default=5.0,
                    help="log per-frame data every this many ps of unbiased MD")
    ap.add_argument("--out",        default="ras_unbiased_v2_3ns.json")
    args = ap.parse_args()

    print("=== load env ===")
    env = RasG2GEnv(rng=np.random.default_rng(0))
    psf_ca = resolve_protein_ca(env.psf)
    all_resids = set(r for r, _ in psf_ca)
    ref_all = load_4q21_ca(all_resids)
    all_idx, all_target_A = collect_aligned(psf_ca, all_resids, ref_all)
    sw1_idx, sw1_target_A = collect_aligned(psf_ca, set(SW1_RES), ref_all)
    sw2_idx, sw2_target_A = collect_aligned(psf_ca, set(SW2_RES), ref_all)
    print(f"  all-protein Cα: {len(all_idx)};  SW1: {len(sw1_idx)};  SW2: {len(sw2_idx)}")

    print("\n=== load Transformer agent ===")
    agent = TransformerAgent(STATE_DIM, ACTION_DIM,
                              max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    agent.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE, weights_only=True))
    agent.eval()

    print("\n=== greedy biased episode to endpoint ===")
    env = greedy_eval_to_endpoint(env, agent)
    pos_nm = np.asarray(env.current_positions.value_in_unit(unit.nanometer))
    pos_A = pos_nm * 10.0
    cv0      = float(np.linalg.norm(pos_A[ATOM_NE_R68] - pos_A[ATOM_OE2_E37]))
    rmsd0_all = kabsch_rmsd(pos_A[all_idx], all_target_A)
    rmsd0_sw1 = kabsch_rmsd(pos_A[sw1_idx], sw1_target_A)
    rmsd0_sw2 = kabsch_rmsd(pos_A[sw2_idx], sw2_target_A)
    print(f"  biased endpoint: R68-E37 = {cv0:.2f} Å   "
          f"Cα-RMSD all/SW1/SW2 = {rmsd0_all:.2f}/{rmsd0_sw1:.2f}/{rmsd0_sw2:.2f} Å")

    # Build a fresh unbiased simulation from the endpoint
    print(f"\n=== {args.ns} ns unbiased extension ===")
    system = openmm.XmlSerializer.deserialize(env.base_system_xml)
    integrator = openmm.LangevinIntegrator(T_KELVIN * unit.kelvin, FRIC, STEPSIZE)
    sim = omm_app.Simulation(env.psf.topology, system, integrator, platform=env.platform)
    sim.context.setPositions(env.current_positions)
    if env.current_velocities is not None:
        sim.context.setVelocities(env.current_velocities)
    else:
        sim.context.setVelocitiesToTemperature(T_KELVIN * unit.kelvin)

    DT_PS = STEPSIZE.value_in_unit(unit.picoseconds)
    steps_per_log = int(args.log_ps / DT_PS)
    n_logs = int(args.ns * 1000.0 / args.log_ps)
    times_ps  = []
    cv_traj   = []
    rmsd_all_traj = []
    rmsd_sw1_traj = []
    rmsd_sw2_traj = []
    t0 = time.time()
    for k in range(n_logs):
        integrator.step(steps_per_log)
        st = sim.context.getState(getPositions=True)
        pos_A = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)) * 10.0
        cv = float(np.linalg.norm(pos_A[ATOM_NE_R68] - pos_A[ATOM_OE2_E37]))
        r_all = kabsch_rmsd(pos_A[all_idx], all_target_A)
        r_sw1 = kabsch_rmsd(pos_A[sw1_idx], sw1_target_A)
        r_sw2 = kabsch_rmsd(pos_A[sw2_idx], sw2_target_A)
        times_ps.append((k+1) * args.log_ps)
        cv_traj.append(cv); rmsd_all_traj.append(r_all)
        rmsd_sw1_traj.append(r_sw1); rmsd_sw2_traj.append(r_sw2)
        if k % 20 == 0 or k == n_logs - 1:
            print(f"  t={times_ps[-1]:6.0f} ps  R68-E37={cv:.2f}  "
                  f"Cα-RMSD all/SW1/SW2 = {r_all:.2f}/{r_sw1:.2f}/{r_sw2:.2f}   "
                  f"wall={time.time()-t0:.0f}s")

    cv_traj   = np.asarray(cv_traj)
    r_all_arr = np.asarray(rmsd_all_traj)
    r_sw1_arr = np.asarray(rmsd_sw1_traj)
    r_sw2_arr = np.asarray(rmsd_sw2_traj)

    last50 = lambda x: float(np.median(x[-min(50, len(x)):]))
    summary = {
        "checkpoint": args.checkpoint,
        "biased_endpoint": {
            "R68_E37_A": float(cv0),
            "ca_rmsd_all_A": float(rmsd0_all),
            "ca_rmsd_sw1_A": float(rmsd0_sw1),
            "ca_rmsd_sw2_A": float(rmsd0_sw2),
        },
        "unbiased_extension": {
            "ns": float(args.ns),
            "log_ps": float(args.log_ps),
            "times_ps":     list(map(float, times_ps)),
            "R68_E37_A":    cv_traj.tolist(),
            "ca_rmsd_all_A": r_all_arr.tolist(),
            "ca_rmsd_sw1_A": r_sw1_arr.tolist(),
            "ca_rmsd_sw2_A": r_sw2_arr.tolist(),
            "median_last50_R68_E37_A":  last50(cv_traj),
            "median_last50_ca_rmsd_all_A": last50(r_all_arr),
            "median_last50_ca_rmsd_sw1_A": last50(r_sw1_arr),
            "median_last50_ca_rmsd_sw2_A": last50(r_sw2_arr),
            "min_R68_E37_during_ext": float(cv_traj.min()),
            "min_ca_rmsd_all_during_ext": float(r_all_arr.min()),
            "min_ca_rmsd_sw1_during_ext": float(r_sw1_arr.min()),
            "min_ca_rmsd_sw2_during_ext": float(r_sw2_arr.min()),
        },
        "verdict": {
            "salt_bridge_formed_at_end":   bool(last50(cv_traj) < 4.5),
            "sw1_close_at_end":            bool(last50(r_sw1_arr) < 1.5),
            "sw2_close_at_end":            bool(last50(r_sw2_arr) < 1.5),
            "all_close_at_end":            bool(last50(r_all_arr) < 1.8),
        },
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== VERDICT ===")
    print(f"  salt bridge formed at end (median last 50 < 4.5 Å):     {summary['verdict']['salt_bridge_formed_at_end']}  (med={last50(cv_traj):.2f})")
    print(f"  Switch I  close at end  (median last 50 SW1 RMSD < 1.5): {summary['verdict']['sw1_close_at_end']}  (med={last50(r_sw1_arr):.2f})")
    print(f"  Switch II close at end  (median last 50 SW2 RMSD < 1.5): {summary['verdict']['sw2_close_at_end']}  (med={last50(r_sw2_arr):.2f})")
    print(f"  whole protein close     (median last 50 all RMSD < 1.8): {summary['verdict']['all_close_at_end']}  (med={last50(r_all_arr):.2f})")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
