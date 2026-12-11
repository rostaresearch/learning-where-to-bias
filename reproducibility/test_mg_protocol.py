"""Meaningful T09 regression checks on a small explicitly synthetic Reference system."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
import openmm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mg_protocol import Protocol, run_episode, rescore_run
from test_coordination import fixture
from test_bias_forces import build_system, diagnostic_specs


def options(slots=4):
    return dict(cn_specs=diagnostic_specs(), hill_slots=slots, pi_wall_A=8.,
                pi_wall_k_kJ_mol_nm2=10., pi_wall_cap_kJ_mol_nm=2.,
                hill_force_cap_kJ_mol_nm=100.)


def protocol(**changes):
    p = Protocol(dt_ps=.0001, temperature_K=300., friction_per_ps=1., driven_steps=7,
                 off_steps=5, chunk_steps=4, thermostat_seed=301, velocity_seed=302,
                 total_force_limit_kJ_mol_nm=10000., bias_force_limit_kJ_mol_nm=100.,
                 parent_id='synthetic_fixture_not_Ras', system_role='T09_numerical_test',
                 ramps=({'term': 'water', 'start_step': 1, 'duration_steps': 3, 'final_scale': .2},),
                 hills=({'step': 2, 'family': 'pi', 'amplitude_kcal_mol': .01,
                         'center_A': 11.5, 'sigma_A': .8, 'ramp_steps': 2},))
    return replace(p, **changes)


class ProtocolChecks(unittest.TestCase):
    def setUp(self):
        self.reg, self.xyz, self.box, self.cfg, _, _ = fixture()
        self.xml = openmm.XmlSerializer.serialize(build_system(self.reg, self.box))
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def run_case(self, name, p=None, **changes):
        args = dict(background_xml=self.xml, registry=self.reg, positions_A=self.xyz,
                    coordinate_keys=self.reg.keys, observation_config=self.cfg,
                    bias_options=options(), system_registry_fingerprint=self.reg.fingerprint)
        args.update(changes)
        result = run_episode(self.root / name, p or protocol(), **args)
        return self.root / name, result

    def records(self, path):
        return [json.loads(p.read_text()) for p in sorted((path / 'frames').glob('*.json'))]

    def test_exact_remainders_schedule_and_complete_removal(self):
        path, outcome = self.run_case('remainder')
        self.assertEqual(outcome['status'], 'budget_completed_unvalidated_product', outcome)
        self.assertEqual(outcome['steps_completed'], 12)
        events = [json.loads(s) for s in (path / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(sum(x['actual_steps'] for x in events if x['kind'] == 'propagated'), 12)
        self.assertTrue(any(x['kind'] == 'hill_requested' and x['step'] == 2 for x in events))
        records = self.records(path)
        off = [r for r in records if r['phase'] == 'bias_off']
        self.assertTrue(off)
        self.assertTrue(all(r['bias_energy_kJ_mol'] == 0 and r['max_bias_atom_force_kJ_mol_nm'] == 0 for r in off))
        self.assertTrue(all(all(not hills for hills in r['hills_kJ_mol_nm'].values()) for r in off))
        scales = [r['context_parameters']['mgv1_s_water'] for r in records if r['reason'] == 'after_schedule_update']
        self.assertEqual(scales[0], 0)
        self.assertAlmostEqual(max(scales), .2)
        self.assertTrue(all(r['observation']['canonical_product_gate'] is None for r in records))

    def test_zero_step_does_not_propagate(self):
        path, result = self.run_case('zero', protocol(driven_steps=0, off_steps=0, ramps=(), hills=()))
        self.assertEqual(result['steps_completed'], 0)
        self.assertEqual(result['status'], 'budget_completed_unvalidated_product', result)
        self.assertNotIn('"kind": "propagated"', (path / 'events.jsonl').read_text())
        for record in self.records(path):
            self.assertEqual(record['time_ps'], 0)

    def test_independent_offline_rescore(self):
        path, result = self.run_case('offline')
        self.assertEqual(result['status'], 'budget_completed_unvalidated_product', result)
        self.assertEqual(len(rescore_run(path, self.reg)), result['observations'])
        self.assertEqual(rescore_run(path), rescore_run(path, self.reg))
        frame = next((path / 'frames').glob('*.npz'))
        frame.write_bytes(frame.read_bytes() + b'corruption')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            rescore_run(path, self.reg)

    def test_fresh_context_repeat_after_intervening_active_episode(self):
        baseline = protocol(ramps=(), hills=())
        a, ra = self.run_case('a', baseline)
        _, active = self.run_case('active')
        b, rb = self.run_case('b', baseline)
        self.assertTrue(all(x['status'] == 'budget_completed_unvalidated_product' for x in [ra, active, rb]))
        for pa, pb in zip(sorted((a / 'frames').glob('*.npz')), sorted((b / 'frames').glob('*.npz'))):
            with np.load(pa) as sa, np.load(pb) as sb:
                np.testing.assert_array_equal(sa['positions_A'], sb['positions_A'])
                np.testing.assert_array_equal(sa['velocities_nm_ps'], sb['velocities_nm_ps'])

    def test_velocity_and_thermostat_seeds_are_separate(self):
        base = protocol(ramps=(), hills=())
        a, _ = self.run_case('seed_a', base)
        b, _ = self.run_case('seed_b', replace(base, thermostat_seed=401))
        c, _ = self.run_case('seed_c', replace(base, velocity_seed=402))
        def state(path, last=False):
            files = sorted((path / 'frames').glob('*.npz'))
            with np.load(files[-1 if last else 0]) as s:
                return s['velocities_nm_ps'].copy(), s['positions_A'].copy()
        np.testing.assert_array_equal(state(a)[0], state(b)[0])
        self.assertFalse(np.array_equal(state(a, True)[1], state(b, True)[1]))
        self.assertFalse(np.array_equal(state(a)[0], state(c)[0]))

    def test_safety_stop_retains_attempt_and_failing_frame(self):
        path, result = self.run_case('safety', protocol(total_force_limit_kJ_mol_nm=1e-12))
        self.assertEqual(result['status'], 'safety_stop', result)
        self.assertEqual(result['steps_completed'], 0)
        self.assertTrue((path / 'attempt.json').exists())
        self.assertEqual(len(self.records(path)), 1)
        self.assertEqual(len(rescore_run(path, self.reg)), 1)

    def test_bad_atom_order_is_a_recorded_failure(self):
        path, result = self.run_case('order', coordinate_keys=tuple(reversed(self.reg.keys)))
        self.assertEqual(result['status'], 'protocol_error')
        self.assertEqual(result['steps_completed'], 0)
        self.assertTrue((path / 'outcome.json').exists())

    def test_zero_seed_and_bad_cadence_are_rejected(self):
        for n, p in enumerate([protocol(thermostat_seed=0), protocol(velocity_seed=0), protocol(chunk_steps=10001)]):
            _, result = self.run_case('invalid_' + str(n), p)
            self.assertEqual(result['status'], 'protocol_error')
            self.assertEqual(result['steps_completed'], 0)

    def test_hill_capacity_never_silently_overwrites(self):
        hill = protocol().hills[0]
        p = protocol(hills=(dict(hill, step=1), dict(hill, step=3)))
        path, result = self.run_case('capacity', p, bias_options=options(slots=1))
        self.assertEqual(result['status'], 'protocol_error', result)
        self.assertIn('capacity exhausted', result['error'])
        self.assertEqual(result['steps_completed'], 3)
        self.assertTrue(self.records(path))

    def test_attempt_directory_never_overwritten(self):
        self.run_case('same')
        with self.assertRaises(FileExistsError):
            self.run_case('same')

    def test_unknown_schedule_and_unbound_registry_are_rejected(self):
        _, a = self.run_case('bad_ramp', protocol(ramps=({'term': 'made_up', 'start_step': 0, 'duration_steps': 2, 'final_scale': .1},)))
        _, b = self.run_case('bad_binding', system_registry_fingerprint='incorrect')
        self.assertEqual(a['status'], 'protocol_error')
        self.assertEqual(b['status'], 'protocol_error')

    def test_explicit_initial_velocities_preserved_without_constraints(self):
        vel = np.zeros_like(self.xyz)
        path, result = self.run_case('velocities', protocol(driven_steps=0, off_steps=0, ramps=(), hills=()), initial_velocities_nm_ps=vel)
        self.assertEqual(result['status'], 'budget_completed_unvalidated_product', result)
        first = sorted((path / 'frames').glob('*.npz'))[0]
        with np.load(first) as s:
            np.testing.assert_array_equal(s['velocities_nm_ps'], vel)


if __name__ == '__main__':
    unittest.main()
