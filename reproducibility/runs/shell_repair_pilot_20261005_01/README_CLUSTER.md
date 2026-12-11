# Mg-shell repair pilot: cluster package

Inputs and scripts only (no trajectories). Unzip anywhere; keep the folder layout.

## Environment
Python 3.12, OpenMM 8.6.1 (CUDA build on GPU nodes), numpy. Example:
```
conda create -n mgshell -c conda-forge python=3.12 openmm=8.6.1 numpy
```
Check: `python -c "import openmm; print([openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])"`

## One run = one GPU task (~25 min on a modern GPU; ~2.5 h on a GTX 1050)
```
cd mg_shell_repair/reproducibility/runs/shell_repair_pilot_20261005_01
export PILOT_PLATFORM=CUDA
python run_pilot.py job ARM START SEED      # e.g. job PG learned_0 1
```
ARM: `EW`, `E`, `W`, `B0`, `P`, `PG`. START: `learned_0`, `learned_1`, `endpoint_100ns`. SEED: 1, 2, ...
Seeds depend on START and SEED only, so all arms of one (START, SEED) share velocities.
Output: `runs/ARM_START_sSEED/` (records.json, outcome.json, compact frames ~30 MB, checkpoints).
Then: `python analyze_pilot.py` -> `runs_summary.csv` (frozen canonical gate `gate_v1.json`).

## Array jobs
`job_slurm.sh` (SLURM) and `job_sge.sh` (SGE, e.g. Myriad) run the task list in `TASKS` by array index.
Copy only `runs/` back (records.json + outcome.json are enough for the gate analysis).

## What is fixed (do not change between runs)
Gate (`canonical_gate_20261005_01/gate_v1.json`), Fisher CV (`fisher_cv.json`), bias strengths and schedule
(`run_pilot.py` constants), background System XML. See `PLAN.md` for the prespecified design and addenda.
