"""Throughput of background vs validated BiasBundle (all terms active) on this GPU."""
import dataclasses
import time
import numpy as np
import openmm
from setup_common import *  # noqa
from mg_bias_forces import BiasBundle, CNRestraint
from mg_coordination import minimum_image


def specs():
    return {n: CNRestraint(t, 200., 100., 2.6, 12) for n, t in
            [('water', 4.), ('beta', 1.), ('alpha', 0.), ('ser17', 1.), ('thr35', 0.)]}


def run(label, registry, positions, with_bias, steps=1000):
    system = fresh_system()
    bundle = None
    if with_bias:
        bundle = BiasBundle(system, registry, specs(), hill_slots=4, pi_wall_A=10., pi_wall_k_kJ_mol_nm2=5000.,
                            pi_wall_cap_kJ_mol_nm=2000., hill_force_cap_kJ_mol_nm=5000.)
    integ = openmm.LangevinMiddleIntegrator(300., 1., .002); integ.setConstraintTolerance(1e-6)
    ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName(PLATFORM), PROPS)
    ctx.setPositions(positions / 10); ctx.applyConstraints(1e-6); ctx.setVelocitiesToTemperature(300., 1)
    if bundle:
        bundle.set_scales(ctx, water=1., beta=1., alpha=1., ser17=1., thr35=1., wall=1.)
    integ.step(50); ctx.getState(getEnergy=True)
    t = time.perf_counter(); integ.step(steps); ctx.getState(getEnergy=True); dt = time.perf_counter() - t
    nsday = steps * .002e-3 / dt * 86400
    print(f'{label}: {nsday:.2f} ns/day', flush=True)
    del ctx, integ
    return nsday


if __name__ == '__main__':
    config, registry = load_basics()
    pos, _ = load_start('learned_0')
    system = fresh_system()
    pos, _ = align_to_anchor_frame(pos, registry, system)
    res = {'background': run('background', registry, pos, False),
           'bundle_all_waters': run('bundle_all_waters', registry, pos, True)}
    d = np.linalg.norm(minimum_image(pos - pos[registry.mg_index], np.eye(3) * BOX_A), axis=1)
    groups = tuple(g if not (g == 'water' and d[i] > 12.) else None for i, g in enumerate(registry.groups))
    near = dataclasses.replace(registry, groups=groups)
    print('waters within 12 A:', groups.count('water'))
    res['bundle_waters_12A'] = run('bundle_waters_12A', near, pos, True)
    write_json(HERE / 'benchmark.json', res)
