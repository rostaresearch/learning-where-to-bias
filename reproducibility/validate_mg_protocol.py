"""Archive T09 runner checks and screen supplied reference candidates; bounded diagnostic MD only."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np
import openmm

from common import ROOT, sha, write_json
from validate_coordination import load_frame
from test_coordination import fixture
from test_bias_forces import build_system
from test_mg_protocol import options, protocol
sys.path.insert(0, str(ROOT / 'src'))
from mg_protocol import run_episode, rescore_run, Protocol
from mg_coordination import registry_from_psf, measure_frame


def inventory(out, registry, config):
    candidates = []
    trajectories = []
    for folder, directories, names in os.walk(ROOT):
        directories[:] = [n for n in directories if n not in {'.git', '.venv_reproduce', '.idea', '__pycache__'}]
        for name in names:
            p = Path(folder) / name
            if p.suffix.lower() in {'.dcd', '.xtc', '.trr', '.nc'}:
                trajectories.append(str(p.relative_to(ROOT)))
            if p.suffix.lower() in {'.pdb', '.cif', '.mmcif'}:
                candidates.append(p)
    grouped = {}
    for p in candidates:
        grouped.setdefault(sha(p), []).append(p)
    rows = []
    for fingerprint, paths in grouped.items():
        p = paths[0]
        item = {'sha256': fingerprint, 'paths': [str(x.relative_to(ROOT)) for x in paths],
                'canonical_product_gate': None, 'reference_validated': False}
        try:
            if p.suffix.lower() != '.pdb':
                raise ValueError('Needs an explicit mmCIF topology mapping')
            # Only the known input/restart zero-cell format receives the documented 101-A box.
            override = 101. if p.name in {'traj_0.restart.pdb', 'step3_input.pdb'} else None
            xyz, box, mapping = load_frame(p, registry, override)
            measured = measure_frame(xyz, box, registry, config, registry.keys)
            item.update(mapping_status='checked_names_elements_residues', mapping=mapping,
                        total_donors=measured['total_hard_donors'], donors=measured['hard_donor_counts'],
                        MgP_A=measured['MgP_A'], candidate_composition_match=measured['candidate_composition_match'],
                        geometry=measured['octahedral_angle_diagnostic'])
        except Exception as exc:
            item.update(mapping_status='not_scored', reason=str(exc))
        rows.append(item)
    result = {'unique_structure_files': len(grouped), 'total_structure_paths': len(candidates),
              'structures': rows, 'trajectory_files_found': trajectories,
              'scope': 'Local uncompressed files, excluding tooling directories; no unseen remote/archive content assumed',
              'canonical_reference_available': False,
              'candidate_composition_count': sum(x.get('candidate_composition_match', False) for x in rows),
              'reason': 'Composition alone cannot establish reference provenance/calibrated geometry or Hamiltonian compatibility'}
    write_json(out / 'reference_inventory.json', result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--full-system-smoke', action='store_true', help='Exactly 2 driven + 1 bias-off steps at 2 fs; not physical reference MD')
    args = ap.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+', args.run_id):
        raise SystemExit('Simple run ID required')
    out = ROOT / 'reproducibility/runs' / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    # Freeze source before any tests, contexts or read-only inventory.
    source_paths = [ROOT / 'src' / n for n in ['mg_protocol.py', 'mg_coordination.py', 'mg_bias_forces.py']]
    source_paths += [Path(__file__), ROOT / 'reproducibility/test_mg_protocol.py', ROOT / 'reproducibility/test_coordination.py',
                     ROOT / 'reproducibility/test_bias_forces.py', ROOT / 'reproducibility/validate_coordination.py',
                     ROOT / 'reproducibility/coordination_v1.json', ROOT / 'src/step3_input.psf', ROOT / 'src/traj_0.restart.pdb',
                     ROOT / 'reproducibility/runs/model_20260924_03/current_base_system.xml']
    preserved = [p for p in (ROOT / 'src').iterdir() if p.is_file()]
    preserved += [ROOT / 'Paper A/manuscript_JCIM.docx', ROOT / 'Paper A/supporting_information_JCIM.docx']
    before = {p: sha(p) for p in set(source_paths + preserved)}
    write_json(out / 'input_sha256.json', {str(p.relative_to(ROOT)): h for p, h in before.items()})
    (out / 'code').mkdir()
    for p in source_paths:
        if p.suffix in {'.py', '.json'}:
            shutil.copy2(p, out / 'code' / p.name)
    ledger = []
    try:
        r, p, box, c, _, _ = fixture()
        xml = openmm.XmlSerializer.serialize(build_system(r, box))
        common = dict(background_xml=xml, registry=r, positions_A=p, coordinate_keys=r.keys,
                      observation_config=c, bias_options=options(), system_registry_fingerprint=r.fingerprint)
        print('Run and archive synthetic active/removal and failure cases', flush=True)
        for label, proto in [
            ('synthetic_active', protocol()),
            ('synthetic_zero', protocol(driven_steps=0, off_steps=0, ramps=(), hills=())),
            ('synthetic_safety_stop', protocol(total_force_limit_kJ_mol_nm=1e-12)),
            ('synthetic_bad_seed', protocol(thermostat_seed=0))]:
            result = run_episode(out / label, proto, **common)
            expected = 'safety_stop' if label.endswith('safety_stop') else 'protocol_error' if label.endswith('bad_seed') else 'budget_completed_unvalidated_product'
            if result['status'] != expected:
                raise AssertionError((label, result))
            if result['observations']:
                rescore_run(out / label)
            ledger.append({'attempt': label, 'expected_status': expected, **result})
        config_path = ROOT / 'reproducibility/coordination_v1.json'
        config = json.loads(config_path.read_text())
        registry = registry_from_psf(ROOT / 'src/step3_input.psf', config['selection'])
        print('Screen available structures for reference composition and provenance', flush=True)
        inv = inventory(out, registry, config)
        print(f"Screened {inv['unique_structure_files']} unique structures; {inv['candidate_composition_count']} composition candidates", flush=True)
        if args.full_system_smoke:
            path = ROOT / 'src/traj_0.restart.pdb'
            xyz, box, mapping = load_frame(path, registry, 101.)
            xyz += 50.5 - xyz.mean(axis=0)  # Same translation used for background restraint reference.
            protocol_full = Protocol(dt_ps=.002, temperature_K=300., friction_per_ps=1.,
                driven_steps=2, off_steps=1, chunk_steps=1, thermostat_seed=202609251, velocity_seed=202609252,
                total_force_limit_kJ_mol_nm=1e8, bias_force_limit_kJ_mol_nm=100.,
                parent_id=sha(path), system_role='supplied_noncanonical_restart_T09_numerical_smoke_only',
                ramps=({'term': 'water', 'start_step': 0, 'duration_steps': 1, 'final_scale': .01},))
            source = ROOT / 'reproducibility/runs/model_20260924_03/current_base_system.xml'
            write_json(out / 'full_system_coordinate_mapping.json', mapping)
            print('100,027-atom Reference runner: exactly 3 MD steps (0.006 ps); diagnostic thresholds only', flush=True)
            result = run_episode(out / 'full_system_smoke', protocol_full, background_xml=source.read_text(),
                registry=registry, positions_A=xyz, coordinate_keys=registry.keys, observation_config=config,
                bias_options=options(), system_registry_fingerprint=registry.fingerprint,
                source_files=[source, path, ROOT / 'src/step3_input.psf', config_path, Path(__file__)])
            ledger.append({'attempt': 'full_system_smoke', **result})
            if result['status'] != 'budget_completed_unvalidated_product' or result['steps_completed'] != 3:
                raise AssertionError(result)
            print('Independently rescore every full-system saved observation', flush=True)
            rescore_run(out / 'full_system_smoke')
        changed = [str(p.relative_to(ROOT)) for p, h in before.items() if sha(p) != h]
        if changed:
            raise AssertionError('Changed inputs: ' + str(changed))
        write_json(out / 'attempt_ledger.json', ledger)
        validation = {'status': 'passed', 'unchanged_input_count': len(before), 'changed_inputs': changed,
                      'full_system_smoke': args.full_system_smoke, 'full_system_MD_ps': .006 if args.full_system_smoke else 0,
                      'synthetic_attempts_including_expected_failures': 4,
                      'independent_offline_rescoring': 'passed for every saved observation',
                      'elapsed_seconds': time.perf_counter() - start,
                      'not_established': ['canonical reference or four-water physical outcome', 'production-platform numerical acceptance',
                                         'calibrated aligned Mg/GDP/reference gate', 'BC/DAgger controller integration',
                                         'long-term integration or equilibrium validity']}
        write_json(out / 'validation.json', validation)
        print(json.dumps(validation, indent=2), flush=True)
    except BaseException as exc:
        write_json(out / 'attempt_ledger.json', ledger)
        write_json(out / 'validation.json', {'status': 'failed_or_interrupted', 'error_type': type(exc).__name__, 'error': str(exc)})
        raise


if __name__ == '__main__':
    main()
