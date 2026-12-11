"""T09 opt-in diagnostic runner; never imported by the historical environments.

Fresh System, integrator and Context per attempt. Complete recorded states permit
independent observation rescoring. No calibrated canonical-product gate exists yet.
Only fixed schedules and the Reference platform are accepted in this version.
"""
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import platform as py_platform
import sys
import time

import numpy as np
import openmm
from openmm import unit

from mg_bias_forces import BiasBundle, PREFIX, TERMS, pseudo_huber, smooth_ramp
from mg_coordination import Registry, measure_frame, minimum_image, radial_switch

SCHEMA = 'mg_protocol_diagnostic_v1'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode('utf-8')


def write_json(path, value):
    Path(path).write_bytes(json_bytes(value))


def now():
    return datetime.now(timezone.utc).isoformat()


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


@dataclass(frozen=True)
class Protocol:
    dt_ps: float
    temperature_K: float
    friction_per_ps: float
    driven_steps: int
    off_steps: int
    chunk_steps: int
    thermostat_seed: int
    velocity_seed: int
    total_force_limit_kJ_mol_nm: float
    bias_force_limit_kJ_mol_nm: float
    parent_id: str
    system_role: str
    constraint_tolerance: float = 1e-6
    ramps: tuple = field(default_factory=tuple)
    hills: tuple = field(default_factory=tuple)

    def validate(self):
        for name in ('driven_steps', 'off_steps'):
            integer(getattr(self, name), name)
        integer(self.chunk_steps, 'chunk_steps', 1)
        for name in ('thermostat_seed', 'velocity_seed'):
            integer(getattr(self, name), name, 1)
            if getattr(self, name) > 2147483647:
                raise ValueError('OpenMM seed must fit a positive signed 32-bit integer')
        for name in ('dt_ps', 'temperature_K', 'friction_per_ps', 'constraint_tolerance',
                     'total_force_limit_kJ_mol_nm', 'bias_force_limit_kJ_mol_nm'):
            v = getattr(self, name)
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if self.constraint_tolerance >= 1 or self.chunk_steps * self.dt_ps > 1:
            raise ValueError('Constraint tolerance must be <1; observation interval must be <=1 ps')
        if not self.parent_id or not self.system_role:
            raise ValueError('Explicit parent identity and system role are required')
        seen = set()
        for ramp in self.ramps:
            if set(ramp) != {'term', 'start_step', 'duration_steps', 'final_scale'}:
                raise ValueError('Unexpected/missing ramp fields')
            term = ramp['term']
            if term not in (*TERMS, 'wall') or term in seen:
                raise ValueError('One ramp per recognized term is supported')
            seen.add(term)
            integer(ramp['start_step'], 'ramp start')
            integer(ramp['duration_steps'], 'ramp duration', 1)
            if ramp['start_step'] >= self.driven_steps or not np.isfinite(ramp['final_scale']) or not 0 <= ramp['final_scale'] <= 1:
                raise ValueError('Invalid ramp time or scale')
        for hill in self.hills:
            if set(hill) != {'step', 'family', 'amplitude_kcal_mol', 'center_A', 'sigma_A', 'ramp_steps'}:
                raise ValueError('Unexpected/missing hill fields')
            integer(hill['step'], 'hill step')
            integer(hill['ramp_steps'], 'hill ramp', 1)
            if hill['step'] >= self.driven_steps or hill['family'] not in ('pi', 'fixed_O3B'):
                raise ValueError('Hill outside driven phase or unknown family')
            if not np.isfinite([hill['amplitude_kcal_mol'], hill['center_A'], hill['sigma_A']]).all():
                raise ValueError('Nonfinite hill')
            if hill['amplitude_kcal_mol'] < 0 or min(hill['center_A'], hill['sigma_A']) <= 0:
                raise ValueError('Invalid hill amplitude/center/width')


def decompose_bias(bundle, context, positions_A):
    """Independent conservative per-term gradients in kJ/mol/nm; Mg reaction retained."""
    p = np.asarray(positions_A, float)
    mg = bundle.registry.mg_index
    parameters = dict(context.getParameters())
    master = parameters[PREFIX + 'on']
    forces = np.zeros_like(p)
    records = []

    def append(name, energy, f, scale):
        nonlocal forces
        forces += f
        records.append({'term_id': name, 'energy_kJ_mol': float(energy), 'scale': float(scale),
                        'max_atom_force_kJ_mol_nm': float(np.linalg.norm(f, axis=1).max()),
                        'Mg_force_kJ_mol_nm': f[mg].tolist()})

    for name, indices in bundle.indices.items():
        ids = np.asarray(indices, int)
        v = minimum_image(p[ids] - p[mg], bundle.box * 10)
        r = np.linalg.norm(v, axis=1)
        if (r <= 1e-8).any():
            raise FloatingPointError('Coincident donor/Mg positions')
        spec = bundle.specs[name]
        weights, derivative_A = radial_switch(r, spec.r0_A, spec.power)
        e, slope = pseudo_huber(weights.sum() - spec.target, spec.k_kJ_mol,
                                spec.slope_cap_kJ_mol / spec.k_kJ_mol)
        scale = master * parameters[PREFIX + 's_' + name]
        f = np.zeros_like(p)
        f[ids] = (-scale * slope * derivative_A * 10 / r)[:, None] * v
        f[mg] = -f[ids].sum(axis=0)
        append(name, scale * e, f, scale)

    pi = bundle.registry.pi_p_index
    v = minimum_image(p[pi] - p[mg], bundle.box * 10) / 10
    r = float(np.linalg.norm(v))
    if r <= 1e-9:
        raise FloatingPointError('Coincident Pi/Mg positions')
    e, slope = pseudo_huber(max(0, bundle.wall_A / 10 - r), bundle.wall_k,
                            bundle.wall_cap / bundle.wall_k)
    scale = master * parameters[PREFIX + 's_wall']
    f = np.zeros_like(p)
    f[pi] = scale * slope * v / r
    f[mg] = -f[pi]
    append('wall', scale * e, f, scale)
    for family, pair in bundle.pairs.items():
        i, j = pair
        v = minimum_image(p[j] - p[i], bundle.box * 10) / 10
        r = float(np.linalg.norm(v))
        if r <= 1e-9:
            raise FloatingPointError('Coincident hill atoms')
        for slot, (amp, center, width) in enumerate(bundle.hill_records[family]):
            e = master * amp * math.exp(-0.5 * ((r - center) / width) ** 2)
            f = np.zeros_like(p)
            f[j] = e * (r - center) / width ** 2 * v / r
            f[i] = -f[j]
            append(f'hill:{family}:{slot}', e, f, master * bundle.hill_fractions[family][slot])
    return records, forces


def force_inventory(system):
    return [{'index': i, 'name': f.getName(), 'class': type(f).__name__,
             'group': f.getForceGroup(),
             'reciprocal_group': f.getReciprocalSpaceForceGroup() if hasattr(f, 'getReciprocalSpaceForceGroup') else None}
            for i, f in enumerate(system.getForces())]


def run_episode(output_dir, protocol, *, background_xml, registry, positions_A,
                coordinate_keys, observation_config, bias_options, system_registry_fingerprint,
                source_files=(), initial_velocities_nm_ps=None):
    """Own one fresh diagnostic Context. Return a ledger outcome, including failed attempts.

    Caller explicitly attests the System/registry ordering; archived source bindings
    permit its audit. Atom identities cannot be inferred from an OpenMM System alone.
    No caller-supplied Context, history, or controller can leak between episodes.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'attempt.json', {'schema': SCHEMA, 'status': 'started', 'started_utc': now()})
    started = time.perf_counter()
    current = 0
    samples = []
    context = integrator = None
    outcome = {'schema': SCHEMA, 'status': 'protocol_error', 'steps_completed': 0,
               'canonical_product_gate': None, 'canonical_product_claim': False}
    journal = (out / 'events.jsonl').open('x', encoding='utf-8')

    def event(kind, **data):
        journal.write(json.dumps({'utc': now(), 'step': current, 'kind': kind, **data}, allow_nan=False) + '\n')
        journal.flush()

    def finish():
        outcome.update(steps_completed=current, elapsed_wall_seconds=time.perf_counter() - started,
                       finished_utc=now(), observations=len(samples),
                       candidate_composition_seen=any(s['candidate'] for s in samples),
                       candidate_absent_at_final=(not samples[-1]['candidate']) if samples else None,
                       candidate_loss_observed_after_removal=any(
                           s['phase'] == 'bias_off' and not s['candidate'] and
                           any(prior['candidate'] for prior in samples[:i]) for i, s in enumerate(samples)))
        event('attempt_finished', status=outcome['status'])
        journal.close()
        write_json(out / 'outcome.json', outcome)
        write_json(out / 'files_sha256.json', {str(p.relative_to(out)): digest(p.read_bytes())
                   for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'files_sha256.json'})

    try:
        protocol.validate()
        if system_registry_fingerprint != registry.fingerprint or tuple(map(tuple, coordinate_keys)) != registry.keys:
            raise ValueError('System/coordinate ordering must be explicitly bound to this registry')
        xyz = np.array(positions_A, dtype=float, copy=True)
        if xyz.shape != (len(registry.atoms), 3) or not np.isfinite(xyz).all():
            raise ValueError('Finite registry-ordered positions required')
        system = openmm.XmlSerializer.deserialize(background_xml)
        if any('Barostat' in type(f).__name__ or 'Thermostat' in type(f).__name__ for f in system.getForces()):
            raise ValueError('Fixed-box runner disallows additional stochastic thermostats/barostats')
        background_inventory = force_inventory(system)
        bundle = BiasBundle(system, registry, **bias_options)
        owned = [Path(__file__), Path(sys.modules['mg_bias_forces'].__file__), Path(sys.modules['mg_coordination'].__file__)]
        sources = {str(Path(p).resolve()): digest(Path(p).read_bytes()) for p in [*owned, *source_files]}
        (out / 'code').mkdir()
        for p in owned:
            (out / 'code' / p.name).write_bytes(p.read_bytes())
        write_json(out / 'protocol.json', asdict(protocol))
        write_json(out / 'observation_config.json', observation_config)
        write_json(out / 'registry.json', {'fingerprint': registry.fingerprint, 'atoms': registry.atoms,
                   'keys': registry.keys, 'groups': registry.groups,
                   'mg_index': registry.mg_index, 'pi_p_index': registry.pi_p_index})
        (out / 'background_system.xml').write_text(background_xml, encoding='utf-8')
        (out / 'system_with_inactive_bias.xml').write_text(openmm.XmlSerializer.serialize(system), encoding='utf-8')
        write_json(out / 'manifest.json', {'schema': SCHEMA, 'protocol_sha256': digest(json_bytes(asdict(protocol))),
                   'system_sha256': digest(background_xml.encode('utf-8')), 'sources_sha256': sources,
                   'registry_fingerprint': registry.fingerprint, 'binding_scope': 'explicit caller attestation; audit sources',
                   'controller': 'prespecified_fixed_schedule', 'checkpoint': None, 'platform': 'Reference',
                   'python': sys.version, 'openmm': openmm.__version__, 'numpy': np.__version__, 'host': py_platform.platform(),
                   'background_forces': background_inventory, 'all_forces': force_inventory(system),
                   'bias': bundle.metadata(), 'integrator': 'LangevinMiddleIntegrator',
                   'rng_policy': 'Fresh System/integrator/Context per attempt; explicit positive thermostat and velocity seeds',
                   'repeatability_scope': 'same software/platform only; equal seeds across interventions do not prove matched noise',
                   'scheduling': 'piecewise constant scales between logged integration chunks; every requested boundary visited',
                   'gate': 'uncalibrated diagnostic only; never terminates on apparent product attainment',
                   'restraints': 'All background forces retained; all temporary forces belong to BiasBundle',
                   'MD_step_budget': protocol.driven_steps + protocol.off_steps,
                   'initial_velocities': 'supplied array' if initial_velocities_nm_ps is not None else 'seeded Maxwell draw'})
        integrator = openmm.LangevinMiddleIntegrator(protocol.temperature_K * unit.kelvin,
                       protocol.friction_per_ps / unit.picosecond, protocol.dt_ps * unit.picosecond)
        integrator.setConstraintTolerance(protocol.constraint_tolerance)
        integrator.setRandomNumberSeed(protocol.thermostat_seed)
        (out / 'integrator.xml').write_text(openmm.XmlSerializer.serialize(integrator), encoding='utf-8')
        context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName('Reference'))
        context.setPositions(xyz / 10 * unit.nanometer)
        np.savez_compressed(out / 'requested_start.npz', positions_A=xyz,
                            supplied_velocities_nm_ps=np.asarray(initial_velocities_nm_ps) if initial_velocities_nm_ps is not None else np.empty((0, 3)))
        context.applyConstraints(protocol.constraint_tolerance)
        if initial_velocities_nm_ps is None:
            context.setVelocitiesToTemperature(protocol.temperature_K * unit.kelvin, protocol.velocity_seed)
        else:
            vel = np.asarray(initial_velocities_nm_ps, float)
            if vel.shape != xyz.shape or not np.isfinite(vel).all():
                raise ValueError('Finite registry-ordered velocity array required')
            context.setVelocities(vel * unit.nanometer / unit.picosecond)
        context.applyVelocityConstraints(protocol.constraint_tolerance)
        context.setTime(0)
        event('initialized', fresh_context=True, constraint_projection=True, minimization=False)
        active_hills = []
        deposited = set()
        removed = False
        (out / 'frames').mkdir()
        initial = None

        def record(phase, reason):
            nonlocal initial
            state = context.getState(getPositions=True, getVelocities=True, getEnergy=True, getForces=True)
            p = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom))
            v = np.asarray(state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond))
            box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom))
            f = np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
            energy = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
            kinetic = float(state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole))
            seq = len(samples)
            path = out / 'frames' / f'{seq:06d}_step_{current:09d}.npz'
            np.savez_compressed(path, positions_A=p, velocities_nm_ps=v, box_A=box, step=current,
                                time_ps=state.getTime().value_in_unit(unit.picosecond))
            if not all(np.isfinite(x).all() for x in (p, v, f, box, [energy, kinetic])):
                raise FloatingPointError('Nonfinite state; raw frame retained')
            if initial is None:
                initial = p.copy()
            obs = measure_frame(p, box, registry, observation_config, registry.keys)
            bstate = bundle.bias_state(context)
            bf = np.asarray(bstate.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
            be = float(bstate.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
            terms, predicted_f = decompose_bias(bundle, context, p)
            energy_error = abs(sum(t['energy_kJ_mol'] for t in terms) - be)
            force_error = float(np.max(abs(predicted_f - bf)))
            total_max = float(np.linalg.norm(f, axis=1).max())
            bias_max = float(np.linalg.norm(bf, axis=1).max())
            record_data = {'schema': SCHEMA, 'sequence': seq, 'step': current, 'time_ps': current * protocol.dt_ps,
                    'phase': phase, 'reason': reason, 'frame': str(path.relative_to(out)), 'frame_sha256': digest(path.read_bytes()),
                    'observation': obs, 'potential_kJ_mol': energy, 'kinetic_kJ_mol': kinetic,
                    'bias_energy_kJ_mol': be, 'force_terms': terms, 'context_parameters': dict(context.getParameters()),
                    'hills_kJ_mol_nm': bundle.hill_records, 'hill_fractions': bundle.hill_fractions,
                    'max_total_atom_force_kJ_mol_nm': total_max, 'max_bias_atom_force_kJ_mol_nm': bias_max,
                    'decomposition_energy_error_kJ_mol': energy_error, 'decomposition_force_error_kJ_mol_nm': force_error,
                    'Mg_displacement_from_initial_minimum_image_A': float(np.linalg.norm(minimum_image(p[registry.mg_index] - initial[registry.mg_index], box))),
                    'reference_aligned_Mg_displacement_A': None, 'reference_GDP_pose_metric': None,
                    'missing_reference_metrics_reason': 'No calibrated aligned GDP reference supplied; complete positions retained'}
            write_json(path.with_suffix('.json'), record_data)
            samples.append({'candidate': obs['candidate_composition_match'], 'step': current, 'phase': phase})
            event('observation', sequence=seq, phase=phase, candidate_composition=obs['candidate_composition_match'])
            if energy_error > 1e-7 or force_error > 1e-6:
                raise FloatingPointError('Independent bias decomposition failed Reference tolerances')
            if total_max > protocol.total_force_limit_kJ_mol_nm or bias_max > protocol.bias_force_limit_kJ_mol_nm:
                raise SafetyStop('Prespecified force-monitor limit exceeded; state retained, no force clipping')
            if phase == 'bias_off' and (be != 0 or np.any(bf != 0)):
                raise FloatingPointError('Residual added energy/force after removal')

        total_steps = protocol.driven_steps + protocol.off_steps
        boundaries = {total_steps, protocol.driven_steps}
        boundaries.update(h['step'] for h in protocol.hills)
        boundaries.update(h['step'] + h['ramp_steps'] for h in protocol.hills if h['step'] + h['ramp_steps'] < protocol.driven_steps)
        for r in protocol.ramps:
            boundaries.update(x for x in (r['start_step'], r['start_step'] + r['duration_steps']) if x < protocol.driven_steps)
        record('driven' if protocol.driven_steps else 'bias_off', 'fresh_zero_bias_start')
        while True:
            if current >= protocol.driven_steps and not removed:
                bundle.remove_all(context)
                bundle.resume_empty(context)
                removed = True
                event('all_temporary_forces_removed', background_retained=True, hills_cleared=True)
                record('bias_off', 'removal_at_fixed_coordinates')
            elif not removed:
                for ramp in protocol.ramps:
                    scale = smooth_ramp(current, ramp['start_step'], ramp['duration_steps'], 0, ramp['final_scale'])
                    bundle.set_scales(context, **{ramp['term']: scale})
                for index, hill in enumerate(protocol.hills):
                    if hill['step'] == current and index not in deposited:
                        slot = bundle.add_hill(context, hill['family'], amplitude_kcal_mol=hill['amplitude_kcal_mol'],
                                               center_A=hill['center_A'], sigma_A=hill['sigma_A'])
                        deposited.add(index)
                        if slot is not None:
                            active_hills.append((hill, slot))
                        event('hill_requested', request=hill, allocated_slot=slot)
                for hill, slot in active_hills:
                    bundle.set_hill_fraction(context, hill['family'], slot,
                         smooth_ramp(current, hill['step'], hill['ramp_steps'], 0, 1))
                record('driven', 'after_schedule_update')
            if current == total_steps:
                break
            chunk = min(protocol.chunk_steps, total_steps - current,
                        min(b - current for b in boundaries if b > current))
            integrator.step(chunk)
            current += chunk
            event('propagated', actual_steps=chunk)
            record('bias_off' if removed else 'driven', 'after_integration_before_schedule_update')
        (out / 'final_checkpoint.chk').write_bytes(context.createCheckpoint())
        (out / 'final_state.xml').write_text(openmm.XmlSerializer.serialize(context.getState(
            getPositions=True, getVelocities=True, getParameters=True, getIntegratorParameters=True)), encoding='utf-8')
        changed = [p for p, h in sources.items() if digest(Path(p).read_bytes()) != h]
        if changed:
            raise RuntimeError('Inputs changed during run: ' + str(changed))
        outcome.update(status='budget_completed_unvalidated_product', changed_sources=[])
    except SafetyStop as exc:
        outcome.update(status='safety_stop', error=str(exc))
    except (FloatingPointError, openmm.OpenMMException) as exc:
        outcome.update(status='numerical_failure', error=str(exc))
    except Exception as exc:
        outcome.update(status='protocol_error', error_type=type(exc).__name__, error=str(exc))
    except BaseException as exc:
        outcome.update(status='interrupted', error_type=type(exc).__name__)
        finish()
        raise
    finally:
        # No live simulation object is returned or reused. Checkpoints are runtime-specific.
        if context is not None:
            del context
        if integrator is not None:
            del integrator
    finish()
    return outcome


class SafetyStop(RuntimeError):
    pass


def rescore_run(output_dir, registry=None):
    """Recompute every logged chemical observation from saved coordinates, with hash checks."""
    out = Path(output_dir)
    files = json.loads((out / 'files_sha256.json').read_text())
    for relative, expected in files.items():
        if digest((out / relative).read_bytes()) != expected:
            raise ValueError('Archive hash mismatch: ' + relative)
    config = json.loads((out / 'observation_config.json').read_text())
    manifest = json.loads((out / 'manifest.json').read_text())
    if registry is None:
        data = json.loads((out / 'registry.json').read_text())
        registry = Registry(tuple(data['atoms']), tuple(data['groups']), tuple(map(tuple, data['keys'])),
                            data['mg_index'], data['pi_p_index'], data['fingerprint'])
    if manifest['registry_fingerprint'] != registry.fingerprint:
        raise ValueError('Registry fingerprint mismatch')
    results = []
    for path in sorted((out / 'frames').glob('*.json')):
        logged = json.loads(path.read_text())
        with np.load(out / logged['frame'], allow_pickle=False) as state:
            measured = measure_frame(state['positions_A'], state['box_A'], registry, config, registry.keys)
        if json_bytes(measured) != json_bytes(logged['observation']):
            raise ValueError('Offline/online observation mismatch: ' + path.name)
        results.append({'sequence': logged['sequence'], 'step': logged['step'],
                        'canonical_product_gate': measured['canonical_product_gate']})
    return results
