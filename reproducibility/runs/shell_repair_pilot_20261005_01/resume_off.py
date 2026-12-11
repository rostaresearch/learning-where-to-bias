"""Finish an interrupted run whose every saved frame holds full coordinates + velocities (stage-1 storage).

Usage: python resume_off.py RUN_NAME
1. Rebuild records.json from the saved frames (same measure_frame / frame_metrics as run_pilot.record).
   Driven-phase bias energies were held only in memory and are not recoverable; they are left out.
2. Continue the bias-off phase from the last saved frame in a fresh System with no bias force, to the planned
   OFF_PS. The Langevin stream cannot be continued bit-for-bit, so a new documented thermostat seed is used
   (off_thermostat_seed + 500000); stored float32 coordinates are re-constrained before integration.
Nothing already on disk is overwritten except outcome.json / records.json, which did not hold final values.
"""
import gc
import glob
import sys
import time
import numpy as np
import openmm
from openmm import unit
import run_pilot as rp
from setup_common import *  # noqa
from mg_coordination import measure_frame, minimum_image
from shell_gate import PoseReference, frame_metrics, load_gate
from analyze_pilot import local_gate


def donors(obs):
    return [(d['group'], d['atom_key'][2] + str(d['atom_key'][1]) + ':' + d['atom_key'][3], round(d['distance_A'], 3))
            for d in obs['donors_within_export_radius'] if d['inside_hard_cutoff']]


def main(name):
    folder = rp.OUT / name
    outcome = json.loads((folder / 'outcome.json').read_text())
    if outcome['status'] != 'started':
        raise SystemExit(f'{name}: status {outcome["status"]}, nothing to resume')
    config, registry = load_basics(); pose = PoseReference(registry)
    system = fresh_system()
    cons = [system.getConstraintParameters(i) for i in range(system.getNumConstraints())]
    first = np.array([c[0] for c in cons]); second = np.array([c[1] for c in cons])
    ref_len = np.array([c[2].value_in_unit(unit.angstrom) for c in cons])
    records = []

    def add(fn, pos, box, t, phase, cerr=None, fmax=None):
        obs = measure_frame(pos, box, registry, config, registry.keys)
        sc = 0. if phase == 'off' else (rp.smooth_ramp(t, 0., rp.RAMP_UP, 0., 1.) if t < rp.HOLD_END
                                        else rp.smooth_ramp(t, rp.HOLD_END, rp.RAMP_DOWN, 1., 0.))
        records.append({'i': len(records), 'phase': phase, 'time_ps': t, 'scale': sc, 'constraint_error': cerr,
                        'max_force': fmax, 'sha256': sha(fn), 'metrics': frame_metrics(obs, pose.measure(pos)),
                        'donors': donors(obs), 'rebuilt_from_frame': cerr is None})

    files = sorted(glob.glob(str(folder / 'frames' / '*.npz')))
    for fn in files:
        with np.load(fn) as z:
            pos = z['positions_A'].astype(np.float64); box = z['box_A']; t = float(z['time_ps'])
        add(fn, pos, box, t, 'driven' if t <= rp.DRIVEN_PS + 1e-6 else 'off')
    print(f'{name}: rebuilt {len(records)} records to {records[-1]["time_ps"]:.0f} ps', flush=True)
    with np.load(files[-1]) as z:
        pos, vel, t_last = z['positions_A'].astype(np.float64), z['velocities_nm_ps'].astype(np.float64), float(z['time_ps'])
    gate = load_gate()
    formed = any(local_gate(r['metrics'], gate) for r in records if r['phase'] == 'driven' and r['time_ps'] >= 100 - 1e-6)
    off_ps = rp.OFF_PS if formed else min(rp.OFF_PS, rp.NOFORM_OFF_PS)
    t_stop = rp.DRIVEN_PS + off_ps
    seed = outcome['off_thermostat_seed'] + 500000
    integ = openmm.LangevinMiddleIntegrator(300., 1., rp.DT); integ.setConstraintTolerance(1e-6)
    integ.setRandomNumberSeed(seed)
    ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName(PLATFORM), PROPS)
    ctx.setTime(t_last); ctx.setPositions(pos / 10); ctx.applyConstraints(1e-6)
    ctx.setVelocities(vel); ctx.applyVelocityConstraints(1e-6)
    outcome.update(local_shell_formed_during_drive=bool(formed), off_ps_planned=off_ps,
                   resumed={'from_frame': files[-1].split('\\')[-1].split('/')[-1], 'from_time_ps': t_last,
                            'resume_thermostat_seed': seed, 'reason': 'process stopped externally (no error logged) at ~19:45 on 5 Oct 2026',
                            'records_before_resume_rebuilt_from_frames': len(records)})
    write_json(folder / 'outcome.json', outcome)
    t0 = time.perf_counter(); n = int(round((t_stop - t_last) / rp.DT))
    k = 0
    while k < n:
        ctx.getIntegrator().step(rp.SAVE_STEPS); k += rp.SAVE_STEPS
        st, p, v, box, cerr, fmax = rp.numerics(ctx, first, second, ref_len)
        t = st.getTime().value_in_unit(unit.picosecond)
        fn = folder / 'frames' / f'{len(records):04d}.npz'
        p = p.astype(np.float32).astype(np.float64)
        if len(records) % rp.FULL_FRAME_EVERY == 0 or k >= n:
            np.savez_compressed(fn, positions_A=p.astype(np.float32), velocities_nm_ps=v.astype(np.float32), box_A=box, time_ps=t)
        else:
            dm = np.linalg.norm(minimum_image(p - p[registry.mg_index], box), axis=1)
            idx = np.flatnonzero(dm <= 12.).astype(np.int32)
            np.savez_compressed(fn, pocket_indices=idx, pocket_positions_A=p[idx].astype(np.float32), box_A=box, time_ps=t)
        add(fn, p, box, t, 'off', cerr, fmax)
        if k % (50 * rp.SAVE_STEPS) == 0:
            m = records[-1]['metrics']
            print(f'{name} resumed {t:.0f}ps W={m["counts"]["water"]} sig={[d[1] for d in records[-1]["donors"]]}', flush=True)
    (folder / 'final.chk').write_bytes(ctx.createCheckpoint())
    outcome.update(status='completed', elapsed_s_resume=time.perf_counter() - t0, frames=len(records),
                   water_list_violation='not recoverable (driven records rebuilt; candidate list = waters within 15 A at start)')
    write_json(folder / 'records.json', records)
    write_json(folder / 'outcome.json', outcome)
    ctx = None; gc.collect()
    print(name, 'completed', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
