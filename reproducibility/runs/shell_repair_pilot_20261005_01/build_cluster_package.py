"""Build a small, self-contained cluster package (inputs + scripts only; no trajectories)."""
import hashlib
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
R = 'reproducibility/runs/'
FILES = [
    'src/mg_bias_forces.py', 'src/mg_coordination.py', 'src/step3_input.psf',
    'reproducibility/coordination_v1.json',
    R + 'model_20261003_setup_01/current_base_system.xml',
    R + 'canonical_gate_20261005_01/shell_gate.py', R + 'canonical_gate_20261005_01/gate_v1.json',
    R + 'canonical_gate_20261005_01/calibrate.py', R + 'canonical_gate_20261005_01/calibration_summary.json',
    R + 'reference_resolution_20261003_01/repair2_4OBE/after_k0.npz',
    R + 'reference_resolution_20261003_01/repair2_6MBT/after_k0.npz',
] + [R + f'reference_endpoints_20261003_01/{s}_input.npz' for s in ('learned_0', 'learned_1', 'learned_2', 'endpoint_100ns')] + [
    R + 'shell_repair_pilot_20261005_01/' + f for f in
    ('setup_common.py', 'run_pilot.py', 'analyze_pilot.py', 'select_fisher.py', 'fisher_cv.json', 'PLAN.md',
     'README_CLUSTER.md', 'job_slurm.sh', 'job_sge.sh')]

out = ROOT / R / 'cluster_package_shell_repair_20261005.zip'
manifest = []
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for rel in FILES:
        p = ROOT / rel
        z.write(p, 'mg_shell_repair/' + rel)
        manifest.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}')
    z.writestr('mg_shell_repair/SHA256SUMS.txt', '\n'.join(manifest) + '\n')
print(out, round(out.stat().st_size / 1e6, 1), 'MB', len(FILES), 'files')
