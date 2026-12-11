"""Shared, hash-checked setup for the shell-repair pilot (no historical file is modified)."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import openmm
from openmm import unit

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / 'src'), str(ROOT / 'reproducibility/runs/canonical_gate_20261005_01')]
from mg_coordination import registry_from_psf, measure_frame  # noqa: E402

CONFIG_PATH = ROOT / 'reproducibility/coordination_v1.json'
PSF_PATH = ROOT / 'src/step3_input.psf'
MODEL_PATH = ROOT / 'reproducibility/runs/model_20261003_setup_01/current_base_system.xml'
ENDPOINTS = ROOT / 'reproducibility/runs/reference_endpoints_20261003_01'
EXPECTED = {'model': None}
import os
PLATFORM = os.environ.get('PILOT_PLATFORM', 'OpenCL')        # 'CUDA' on a cluster GPU node
PROPS = ({'OpenCLPlatformIndex': '0', 'DeviceIndex': '0', 'Precision': 'mixed'} if PLATFORM == 'OpenCL'
         else {'Precision': 'mixed'} if PLATFORM in ('CUDA', 'HIP') else {})
BOX_A = 101.0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def load_basics():
    config = json.loads(CONFIG_PATH.read_text())
    registry = registry_from_psf(PSF_PATH, config['selection'])
    return config, registry


def fresh_system():
    system = openmm.XmlSerializer.deserialize(MODEL_PATH.read_text())
    if any(f.getForceGroup() == 30 for f in system.getForces()):
        raise ValueError('Background model unexpectedly occupies bias force group 30')
    return system


def restraint_anchors(system):
    anchors, targets = [], []
    for force in system.getForces():
        if isinstance(force, openmm.CustomExternalForce):
            for k in range(force.getNumParticles()):
                atom, values = force.getParticleParameters(k)
                anchors.append(int(atom)); targets.append(np.asarray(values) * 10)
    return np.array(anchors), np.array(targets)


def align_to_anchor_frame(positions, registry, system):
    """Same documented segment-lattice + global translation used by the endpoint controls."""
    anchors, targets = restraint_anchors(system)
    pos = positions.copy(); seg_shift = {}
    for segment in sorted({registry.atoms[i]['segment'] for i in anchors}):
        sel = np.array([registry.atoms[i]['segment'] == segment for i in anchors])
        shift = np.rint((targets[sel].mean(0) - pos[anchors[sel]].mean(0)) / BOX_A) * BOX_A
        idx = [i for i, a in enumerate(registry.atoms) if a['segment'] == segment]
        pos[idx] += shift; seg_shift[segment] = shift.tolist()
    translation = (targets - pos[anchors]).mean(0)
    pos += translation
    return pos, {'segment_lattice_translations_A': seg_shift, 'whole_system_translation_A': translation.tolist(),
                 'anchor_RMS_A': float(np.sqrt(np.mean(np.sum((pos[anchors] - targets) ** 2, 1))))}


def load_start(name):
    path = ENDPOINTS / f'{name}_input.npz'
    with np.load(path) as z:
        pos, box = z['positions_A'].copy(), z['box_A'].copy()
    if not np.allclose(box, np.eye(3) * BOX_A, atol=1e-6):
        raise ValueError('Unexpected cell')
    return pos, {'source': str(path.relative_to(ROOT)), 'sha256': sha(path)}


def state_arrays(state):
    return (np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)),
            np.asarray(state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)),
            np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)))
