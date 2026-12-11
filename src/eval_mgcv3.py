"""Greedy evaluation of the BC-trained 3-CV Transformer, with a bias-off persistence test of every success.

For each evaluation seed: greedy rollout in env_protein_mgcv3 until the success gate or MAX actions. If reached,
every hill (CV1, CV2, CV3) is set to zero in place and the same Context continues for --bias-off-ps; a frame every
2 ps is scored with the calibrated GDP·Mg shell gate of the shell-repair pilot (local gate: composition, donor
distances, angle; full gate: + Mg position and GDP pose). Background backbone restraints are retained, as in the pilot.
One JSON per seed (resumable), so seeds can be split across machines.

  PYTHONPATH=src python src/eval_mgcv3.py --ckpt checkpoints/transformer_mgcv3_bc.pt --seeds 5000-5007 \
      --out reproducibility/runs/mgcv3_20261006_01/eval
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from openmm import unit

from env_protein_mgcv3 import ProteinMgCV3Env, STATE_DIM, ACTION_DIM, MAX_ACTIONS_PER_EPISODE
from agents import TransformerAgent
from train import agent_mu, DEVICE

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / 'reproducibility/runs/shell_repair_pilot_20261005_01'
sys.path.insert(0, str(PILOT))
from setup_common import load_basics, measure_frame, BOX_A  # noqa: E402
from shell_gate import PoseReference, frame_metrics, load_gate, evaluate  # noqa: E402
from analyze_pilot import local_gate  # noqa: E402


def rollout(env, agent, seed):
    env.rng = np.random.default_rng(seed); env.reset()
    states, prev_acts, prev_rews, steps = [], [], [], []
    last_a = np.zeros(ACTION_DIM, np.float32); last_r = 0.0; info = {'reached': False}
    for t in range(MAX_ACTIONS_PER_EPISODE):
        states.append(env.observe()); prev_acts.append(last_a.copy()); prev_rews.append([last_r])
        tens = [torch.from_numpy(np.array(x, np.float32)).unsqueeze(0).to(DEVICE) for x in (states, prev_acts, prev_rews)]
        with torch.no_grad():
            a = np.clip(agent_mu(agent, *tens, torch.tensor([t + 1], device=DEVICE)).cpu().numpy()[0], -1, 1).astype(np.float32)
        _, r, done, info = env.step(a)
        last_a, last_r = a, float(r)
        steps.append({k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in info.items()})
        if done:
            break
    return bool(info.get('reached', False)), steps


def bias_off(env, ps, config, registry, pose, gate):
    env._reset_bias_slots()
    rec = []
    box = np.eye(3) * BOX_A
    for k in range(int(round(ps / 2.0))):
        env.sim.step(1000)
        pos = np.asarray(env.sim.context.getState(getPositions=True).getPositions(asNumpy=True)
                         .value_in_unit(unit.nanometer)) * 10.0
        m = frame_metrics(measure_frame(pos, box, registry, config, registry.keys), pose.measure(pos))
        rec.append({'time_ps': 2.0 * (k + 1), 'local': bool(local_gate(m, gate)), 'full': bool(evaluate(m, gate)[0]),
                    'waters': int(m['counts']['water']), 'thr35': int(m['counts']['thr35']),
                    'alpha': int(m['counts']['gdp_alpha_terminal']), 'beta': int(m['counts']['gdp_beta_terminal']),
                    'unexpected': int(m['counts']['unexpected']), 'ser17': int(m['counts']['ser17']),
                    'pi': int(m['counts']['pi']), 'composition': bool(m['composition']),
                    'first_shell_canonical': bool(m['counts']['water'] == 4 and m['counts']['ser17'] == 1
                                                  and m['counts']['gdp_beta_terminal'] == 1
                                                  and sum(v for k, v in m['counts'].items()
                                                          if k not in ('water', 'ser17', 'gdp_beta_terminal')) == 0),
                    'beta_max_A': m['beta_max_A'], 'ser17_A': m['ser17_A'], 'water_max_A': m['water_max_A'],
                    'angle_rms_deg': m['angle_rms_deg'], 'Mg_displacement_A': m['Mg_displacement_A'],
                    'GDP_RMSD_A': m['GDP_RMSD_A'], 'MgP_A': m['MgP_A']})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='checkpoints/transformer_mgcv3_bc.pt')
    ap.add_argument('--seeds', default='5000-5007')
    ap.add_argument('--bias-off-ps', type=float, default=1000.0)
    ap.add_argument('--out', default='reproducibility/runs/mgcv3_20261006_01/eval')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    agent = TransformerAgent(STATE_DIM, ACTION_DIM, max_seq_len=MAX_ACTIONS_PER_EPISODE + 1).to(DEVICE)
    agent.load_state_dict(torch.load(a.ckpt, map_location=DEVICE)); agent.eval()
    config, registry = load_basics(); pose = PoseReference(registry); gate = load_gate()
    env = ProteinMgCV3Env(verbose=False)
    lo, hi = (int(x) for x in a.seeds.split('-'))
    for seed in range(lo, hi + 1):
        fn = Path(a.out) / f'eval_s{seed}.json'
        if fn.exists():
            print('done already:', fn); continue
        t0 = time.time()
        reached, steps = rollout(env, agent, seed)
        out = {'seed': seed, 'checkpoint': a.ckpt, 'reached': reached, 'T': len(steps), 'final': steps[-1], 'steps': steps,
               'rollout_min': (time.time() - t0) / 60}
        print(f"[eval s{seed}] reached={reached} T={len(steps)} cv1={steps[-1]['cv1']:.2f} cv2={steps[-1]['cv2']:.2f} "
              f"cv3={steps[-1]['cv3']:.2f} waterCN={steps[-1]['cn']:.2f}", flush=True)
        np.save(Path(a.out) / f'eval_s{seed}_end_episode_pos_A.npy', env._positions_A().astype(np.float32))
        if reached and a.bias_off_ps > 0:
            rec = bias_off(env, a.bias_off_ps, config, registry, pose, gate)
            np.save(Path(a.out) / f'eval_s{seed}_end_biasoff_pos_A.npy',
                    (np.asarray(env.sim.context.getState(getPositions=True).getPositions(asNumpy=True)
                                .value_in_unit(unit.nanometer)) * 10.0).astype(np.float32))
            out.update(bias_off=rec, off_local_fraction=float(np.mean([r['local'] for r in rec])),
                       off_full_fraction=float(np.mean([r['full'] for r in rec])),
                       off_first_shell_fraction=float(np.mean([r['first_shell_canonical'] for r in rec])),
                       off_MgP_median_A=float(np.median([r['MgP_A'] for r in rec])))
            print(f"   bias-off {a.bias_off_ps:.0f} ps: first shell {out['off_first_shell_fraction']:.2f} "
                  f"(Mg-P median {out['off_MgP_median_A']:.1f} A) local {out['off_local_fraction']:.2f} full {out['off_full_fraction']:.2f} "
                  f"final waters {rec[-1]['waters']} thr35 {rec[-1]['thr35']}", flush=True)
        fn.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
