"""Shell-repair pilot runner. Usage: python run_pilot.py STAGE  (stage1 | stage2). See PLAN.md."""
import dataclasses
import gc
import sys
import time
import traceback
import numpy as np
import openmm
from openmm import unit
from setup_common import *  # noqa
from mg_bias_forces import BiasBundle, CNRestraint, smooth_ramp, TERMS
from mg_coordination import minimum_image
from shell_gate import PoseReference, frame_metrics

DT = .002
SAVE_STEPS = 1000                      # 2 ps
CHUNK = 100                            # schedule update every 0.2 ps
RAMP_UP, HOLD_END, RAMP_DOWN = 50., 200., 20.
DRIVEN_PS, OFF_PS = HOLD_END + RAMP_DOWN, 1000.
WATER_RADIUS_A = 15.
K, CAP, R0, POWER = 200., 100., 2.6, 12
ARMS = {'B0': {}, 'E': {'alpha': 0., 'thr35': 0., 'beta': 1., 'ser17': 1.}, 'W': {'water': 4.},
        'EW': {'alpha': 0., 'thr35': 0., 'beta': 1., 'ser17': 1., 'water': 4.}, 'P': {}, 'PG': {'alpha': 0., 'beta': 1.}}
FISHER_ARMS = ('P', 'PG')
FISHER_K_A2, FISHER_CAP_A = 2., 5.     # kJ/mol/A^2 (Edina seed-501 value); slope cap kJ/mol/A of z
STARTS = ('learned_0', 'learned_1', 'endpoint_100ns')
SEEDS = (1, 2)
STAGES = {'stage1': [('EW', s, r) for s in STARTS for r in SEEDS],
          'stage2': [(a, s, r) for a in ('B0', 'E', 'W') for s in STARTS for r in SEEDS],
          'stage3': [(a, s, r) for a in ('P', 'PG') for s in STARTS for r in SEEDS],
          # priority queue (6 Oct 2026, replaces remaining stage1 + stage2/3 for speed; see PLAN addendum 2)
          'q1': [('PG', 'learned_0', 1), ('PG', 'learned_0', 2), ('P', 'learned_0', 1), ('P', 'learned_0', 2),
                 ('PG', 'learned_1', 1), ('PG', 'endpoint_100ns', 1), ('EW', 'learned_1', 1), ('EW', 'endpoint_100ns', 1)],
          # q2 (5 Oct 2026 evening, minimum-run plan, PLAN addendum 3): q1 never started; PG on other starts and the
          # B0 baseline become conditional (queue_q2.py)
          'q2': [('P', 'learned_0', 1), ('P', 'learned_0', 2), ('PG', 'learned_0', 1), ('PG', 'learned_0', 2),
                 ('EW', 'learned_1', 1), ('EW', 'endpoint_100ns', 1)]}
FULL_FRAME_EVERY = 50          # full coordinates every 100 ps; compact pocket frames otherwise
NOFORM_OFF_PS = 200.           # bias-off length when the local shell never formed during the driven phase
OUT = HERE / 'runs'


def specs(arm):
    target = {'water': 4., 'beta': 1., 'alpha': 0., 'ser17': 1., 'thr35': 0.}
    target.update(ARMS[arm])
    return {n: CNRestraint(target[n], K, CAP, R0, POWER) for n in TERMS}


def add_fisher(system, group=30):
    """Protein-only signed-sum Fisher CV z = sum sign_i d_i (fisher_cv.json); pseudo-Huber pull to z_target."""
    import json as _j
    fc = _j.loads((HERE / 'fisher_cv.json').read_text())
    cv = openmm.CustomBondForce('sgn*r'); cv.addPerBondParameter('sgn'); cv.setUsesPeriodicBoundaryConditions(True)
    for pr in fc['pairs']:
        cv.addBond(pr['atoms'][0], pr['atoms'][1], [pr['sign']])
    k = FISHER_K_A2 * 100.; d = FISHER_CAP_A * 10. / k          # kJ/mol/nm^2 ; nm
    f = openmm.CustomCVForce('fisher_s*fk*x^2/(sqrt(1+(x/fd)^2)+1); x=z-zt')
    for n, v in [('fisher_s', 0.), ('fk', k), ('fd', d), ('zt', fc['z_target_A'] / 10.)]:
        f.addGlobalParameter(n, v)
    f.addCollectiveVariable('z', cv); f.setForceGroup(group); f.setName('fisher_protein_only'); system.addForce(f)
    return f


def numerics(context, first, second, ref_len):
    st = context.getState(getPositions=True, getVelocities=True, getForces=True, getEnergy=True)
    pos, vel, box = state_arrays(st)
    f = np.asarray(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
    d = pos[first] - pos[second]; d -= np.rint(d / BOX_A) * BOX_A
    cerr = float(np.max(abs(np.linalg.norm(d, axis=1) / ref_len - 1)))
    fmax = float(np.linalg.norm(f, axis=1).max())
    if not (np.isfinite(pos).all() and np.isfinite(vel).all() and np.isfinite(f).all()):
        raise FloatingPointError('nonfinite state')
    if cerr > 1e-5 or fmax > 1e5:
        raise RuntimeError(f'numerical limit exceeded: constraint {cerr}, force {fmax}')
    return st, pos, vel, box, cerr, fmax


def reference_force_check(system_xml_builder, registry, near, arm, pos):
    """Bias-group forces, OpenCL mixed vs Reference, identical coordinates, all arm terms at scale 1."""
    out = {}
    for name, plat, props in [('OpenCL_mixed', PLATFORM, PROPS), ('Reference', 'Reference', {})]:
        system = system_xml_builder()
        bundle = BiasBundle(system, near, specs(arm), hill_slots=1, pi_wall_A=10., pi_wall_k_kJ_mol_nm2=5000.,
                            pi_wall_cap_kJ_mol_nm=2000., hill_force_cap_kJ_mol_nm=5000.)
        if arm in FISHER_ARMS:
            add_fisher(system)
        ctx = openmm.Context(system, openmm.VerletIntegrator(.001), openmm.Platform.getPlatformByName(plat), props)
        ctx.setPositions(pos / 10)
        bundle.set_scales(ctx, wall=1., **{n: 1. for n in ARMS[arm]})
        if arm in FISHER_ARMS:
            ctx.setParameter('fisher_s', 1.)
        s = ctx.getState(getForces=True, getEnergy=True, groups=1 << bundle.group)
        out[name] = (np.asarray(s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)),
                     s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        del ctx
    fa, ea = out['OpenCL_mixed']; fb, eb = out['Reference']
    scale = float(np.abs(fb).max())
    rel = float(np.abs(fa - fb).max() / scale) if scale > 0 else 0.
    return {'max_bias_force_kJ_mol_nm': scale, 'max_abs_force_diff': float(np.abs(fa - fb).max()), 'relative': rel,
            'energy_mixed': ea, 'energy_reference': eb, 'passed': bool(rel <= 1e-4 or scale == 0)}


def run_one(arm, start, seed, config, registry, pose):
    folder = OUT / f'{arm}_{start}_s{seed}'
    folder.mkdir(parents=True, exist_ok=False); (folder / 'frames').mkdir()
    outcome = {'arm': arm, 'start': start, 'seed': seed, 'status': 'started',
               'thermostat_seed': 20261050 + 100 * STARTS.index(start) + seed,
               'velocity_seed': 20261150 + 100 * STARTS.index(start) + seed,
               'off_thermostat_seed': 20261250 + 100 * STARTS.index(start) + seed}
    write_json(folder / 'outcome.json', outcome)
    ctx = integ = None; records = []
    try:
        raw, source = load_start(start)
        system = fresh_system()
        pos0, frame_info = align_to_anchor_frame(raw, registry, system)
        dmg = np.linalg.norm(minimum_image(pos0 - pos0[registry.mg_index], np.eye(3) * BOX_A), axis=1)
        groups = tuple(g if not (g == 'water' and dmg[i] > WATER_RADIUS_A) else None for i, g in enumerate(registry.groups))
        near = dataclasses.replace(registry, groups=groups)
        water_list = {i for i, g in enumerate(groups) if g == 'water'}
        outcome.update(source=source, frame=frame_info, biased_water_candidates=len(water_list))
        outcome['force_check'] = reference_force_check(fresh_system, registry, near, arm, pos0) if arm != 'B0' or seed == 1 else 'see seed 1'
        write_json(folder / 'outcome.json', outcome)
        if isinstance(outcome['force_check'], dict) and not outcome['force_check']['passed']:
            raise RuntimeError('mixed/Reference bias force check failed')
        cons = [system.getConstraintParameters(i) for i in range(system.getNumConstraints())]
        first = np.array([c[0] for c in cons]); second = np.array([c[1] for c in cons])
        ref_len = np.array([c[2].value_in_unit(unit.angstrom) for c in cons])
        bundle = BiasBundle(system, near, specs(arm), hill_slots=1, pi_wall_A=10., pi_wall_k_kJ_mol_nm2=5000.,
                            pi_wall_cap_kJ_mol_nm=2000., hill_force_cap_kJ_mol_nm=5000.)
        if arm in FISHER_ARMS:
            add_fisher(system)
        integ = openmm.LangevinMiddleIntegrator(300., 1., DT); integ.setConstraintTolerance(1e-6)
        integ.setRandomNumberSeed(outcome['thermostat_seed'])
        ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName(PLATFORM), PROPS)
        ctx.setPositions(pos0 / 10); ctx.applyConstraints(1e-6)
        ctx.setVelocitiesToTemperature(300., outcome['velocity_seed']); ctx.applyVelocityConstraints(1e-6)
        active = list(ARMS[arm]) + ['wall']
        t0 = time.perf_counter(); step = 0; violations = set()

        def scale_at(t):
            return smooth_ramp(t, 0., RAMP_UP, 0., 1.) if t < HOLD_END else smooth_ramp(t, HOLD_END, RAMP_DOWN, 1., 0.)

        def record(phase, context, bias_bundle):
            st, pos, vel, box, cerr, fmax = numerics(context, first, second, ref_len)
            t = st.getTime().value_in_unit(unit.picosecond)
            fn = folder / 'frames' / f'{len(records):04d}.npz'
            pos = pos.astype(np.float32).astype(np.float64)   # stored precision == analysed precision
            if len(records) % FULL_FRAME_EVERY == 0:
                np.savez_compressed(fn, positions_A=pos.astype(np.float32), velocities_nm_ps=vel.astype(np.float32), box_A=box, time_ps=t)
            else:   # compact: every atom within 12 A of Mg (minimum image), indices stored
                dm = np.linalg.norm(minimum_image(pos - pos[registry.mg_index], box), axis=1)
                idx = np.flatnonzero(dm <= 12.).astype(np.int32)
                np.savez_compressed(fn, pocket_indices=idx, pocket_positions_A=pos[idx].astype(np.float32), box_A=box, time_ps=t)
            obs = measure_frame(pos, box, registry, config, registry.keys)
            m = frame_metrics(obs, pose.measure(pos))
            members = {d['index0_in_registry'] for d in obs['donors_within_export_radius'] if d['group'] == 'water' and d['inside_hard_cutoff']}
            if phase == 'driven':
                violations.update(members - water_list)
            rec = {'i': len(records), 'phase': phase, 'time_ps': t, 'scale': scale_at(t) if phase == 'driven' else 0.,
                   'constraint_error': cerr, 'max_force': fmax, 'sha256': sha(fn), 'metrics': m,
                   'donors': [(d['group'], d['atom_key'][2] + str(d['atom_key'][1]) + ':' + d['atom_key'][3], round(d['distance_A'], 3))
                              for d in obs['donors_within_export_radius'] if d['inside_hard_cutoff']]}
            if bias_bundle is not None:
                b = bias_bundle.bias_state(context)
                rec['bias_energy_kJ_mol'] = b.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                rec['bias_max_force'] = float(np.linalg.norm(b.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer), axis=1).max())
            records.append(rec)
            return st

        bundle.set_scales(ctx, **{n: 0. for n in active})
        record('driven', ctx, bundle)
        n_driven = int(round(DRIVEN_PS / DT))
        while step < n_driven:
            t = step * DT
            s = scale_at(t)
            bundle.set_scales(ctx, **{n: s for n in active})
            if arm in FISHER_ARMS:
                ctx.setParameter('fisher_s', s)
            integ.step(CHUNK); step += CHUNK
            if step % SAVE_STEPS == 0:
                record('driven', ctx, bundle)
                if step % (25 * SAVE_STEPS) == 0:
                    m = records[-1]['metrics']
                    print(f'{folder.name} {step*DT:.0f}ps s={s:.2f} W={m["counts"]["water"]} sig={[d[1] for d in records[-1]["donors"]]}', flush=True)
        bundle.remove_all(ctx)
        if arm in FISHER_ARMS:
            ctx.setParameter('fisher_s', 0.)
        st = ctx.getState(getPositions=True, getVelocities=True)
        pos, vel, _ = state_arrays(st); t_end = st.getTime().value_in_unit(unit.picosecond)
        (folder / 'driven_final.chk').write_bytes(ctx.createCheckpoint())
        ctx = integ = None; gc.collect()
        # Bias-off: fresh System with NO bias force object at all
        system2 = fresh_system()
        integ = openmm.LangevinMiddleIntegrator(300., 1., DT); integ.setConstraintTolerance(1e-6)
        integ.setRandomNumberSeed(outcome['off_thermostat_seed'])
        ctx = openmm.Context(system2, integ, openmm.Platform.getPlatformByName(PLATFORM), PROPS)
        ctx.setTime(t_end); ctx.setPositions(pos / 10); ctx.setVelocities(vel)
        from analyze_pilot import local_gate
        from shell_gate import load_gate
        formed = any(local_gate(r['metrics'], load_gate()) for r in records if r['phase'] == 'driven' and r['time_ps'] >= 100 - 1e-6)
        off_ps = OFF_PS if formed else min(OFF_PS, NOFORM_OFF_PS)
        outcome.update(local_shell_formed_during_drive=bool(formed), off_ps_planned=off_ps)
        n_off = int(round(off_ps / DT)); k = 0
        while k < n_off:
            integ.step(SAVE_STEPS); k += SAVE_STEPS
            record('off', ctx, None)
            if k % (100 * SAVE_STEPS) == 0:
                m = records[-1]['metrics']
                print(f'{folder.name} off {k*DT:.0f}ps W={m["counts"]["water"]} sig={[d[1] for d in records[-1]["donors"]]}', flush=True)
        (folder / 'final.chk').write_bytes(ctx.createCheckpoint())
        outcome.update(status='completed', elapsed_s=time.perf_counter() - t0, water_list_violation=sorted(int(v) for v in violations),
                       frames=len(records))
    except Exception as exc:
        outcome.update(status='failed', error=str(exc), traceback=traceback.format_exc())
    finally:
        write_json(folder / 'records.json', records)
        write_json(folder / 'outcome.json', outcome)
        ctx = integ = None; gc.collect()
        print(folder.name, outcome['status'], flush=True)
    return outcome


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'smoke':
        RAMP_UP, HOLD_END, RAMP_DOWN, OFF_PS = 2., 4., 2., 4.
        DRIVEN_PS = HOLD_END + RAMP_DOWN
        OUT = HERE / 'runs_smoke2'
        STAGES['smoke'] = [('PG', 'learned_0', 1)]
    if stage == 'job':          # cluster array task: python run_pilot.py job ARM START SEED
        STAGES['job'] = [(sys.argv[2], sys.argv[3], int(sys.argv[4]))]
        stage = f'job_{sys.argv[2]}_{sys.argv[3]}_s{sys.argv[4]}'
        STAGES[stage] = STAGES['job']
    config, registry = load_basics()
    pose = PoseReference(registry)
    OUT.mkdir(exist_ok=True)
    ledger_path = OUT / f'ledger_{stage}.json'
    ledger = []
    for arm, start, seed in STAGES[stage]:
        if (OUT / f'{arm}_{start}_s{seed}' / 'outcome.json').exists():
            continue
        ledger.append(run_one(arm, start, seed, config, registry, pose))
        write_json(ledger_path, ledger)
