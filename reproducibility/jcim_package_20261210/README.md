# Learning Where to Bias: data, code and figures for reproduction

This package accompanies the JCIM submission *Learning Where to Bias: A Sequence Policy for Adaptive Gaussian Bias
Placement in Molecular Dynamics*. It holds the code, inputs, trained policies, demonstrations, test records, end
structures and figure scripts for the manuscript and Supporting Information (SI), with the files at
the same relative paths as in our project, so every command below runs from this folder.

The final Ras policy is the three-CV policy with the 13 Å phosphate (Pi) release target,
`reproducibility/runs/mgcv3_pi13_20261013_01/`. `MANIFEST.json` lists SHA-256 checksums for the packaged files.

## 1. Quick checks (no MD, a few minutes)

```bash
pip install -r requirements.txt
python reproducibility/jcim_package_20261210/verify_manuscript_numbers.py   # Table 2, Section 3.5, SI S5.2, Table S2
python reproducibility/jcim_package_20261210/make_figures.py                # results figures -> figures_JCIM/regenerated/
```

`verify_manuscript_numbers.py` recomputes the numbers reported for the final policy from the stored records and exits
with 0 only if all of them match. It checks the environment code, that 12 of 12 demonstrations and 8 of 8 test episodes
met the stopping criteria, that the trained network loads, every value in Table 2, the event times in Figure 8, the
statements of Section 3.5 and SI Section S5.2 (500 frames per continuation, minimum Mg–P of 7.7 Å, four waters in
every frame, 3 of 4,000 frames outside the geometric bounds), and the bounds and endpoint ranges of Table S2. For the
last two checks it measures the saved end structures again with the gate code. `--skip-coords` skips those checks, which
need `openmm`.

`make_figures.py` redraws each results figure with the code that drew it, from the packaged data, and names the output
by its number in the manuscript. `figures_JCIM/submitted/` holds the same figures as submitted. A regenerated figure plots
the same data as the submitted one. It can differ in layout, because the coauthors adjusted titles, units and legends
after the figures were drawn. The driver applies those edits as literal source replacements (listed at its top), so
units and labels match the submission.

## 2. Where each result comes from

| Result | Script | Data |
|---|---|---|
| Fig. 3 (1D and 2D benchmarks) | `make_figures.py` → `build_revision.py` | `Paper A/Draft/Draft_by_Edina/data/analytical_*.csv`; potentials in `shared_and_support/scratch/transformer_{1d,2d}_benchmark/code/` |
| Table S1 (1D benchmark cost) | — | `shared_and_support/scratch/transformer_1d_benchmark/data/` (KOMBI: `mfptopt_iterative_1d.json`; at-particle: `metad_iterative_1d.json`; learned policy: `eval_1d_*.json`); aggregate in `reproducibility/runs/recovery_20260924_03/tables/Table_S1_baseline_aggregate_evidence.csv` |
| Fig. S1 (reactive current) | `build_revision.py` | `recovery_20260924_03/tables/route_model_TF_gentle_per_episode.csv` (from `reproducibility/route_model.py`) |
| Fig. S4 (architectures, 20 seeds) | `build_revision.py` | `recovery_20260924_03/tables/n20_training_seed_endpoints.csv`, `results_analytical_2d_n20/` |
| Fig. S5 (memory test) | `ms_figures.py` | `reproducibility/runs/memory_ablation_20261005_01/runs/` |
| Section 3.2, Table S3 (two-CV policy) | — | `recovery_20260924_03/tables/Table_1_checkpoint_component.csv`, `results_protein_mcv/eval_*.json`, policies in `checkpoints/` |
| Fig. S6 (two-CV with and without O3B hills) | `reproducibility/analyze_paths.py` | `shared_and_support/scratch/ras_pathway_conservation/data/` |
| Fig. S7, S8 (two-CV endpoint, 100 ns) | `build_revision.py` | `recovery_20260924_03/tables/endpoint_all_donors_within_5A.csv`; `Draft_by_Edina/data/ras_100ns_*.csv` |
| Fig. 4, S12 (two-CV and targeted structures) | `pymol_render.py`, `compose_pymol.py` | `Paper A/Draft/Revised_2026-10-28/pdb_states/` (Fig. 4: `start_learned_0`, `P_learned_0_s1`, `PG_learned_0_s1`; S12: B0, P, PG, EW endpoints) |
| Fig. 5, S9, S10, S11; Table S4 (targeted runs) | `ms_figures.py` | `reproducibility/runs/shell_repair_pilot_20261005_01/` (`final_evaluation.json`, `runs/*/records.json`, extracted traces in `figures/cache/`) |
| Table S2 (calibrated product criterion) | `canonical_gate_20261005_01/calibrate.py`, `verify_manuscript_numbers.py` | `canonical_gate_20261005_01/gate_v1.json`, `calibration_summary.json` |
| Table S5 (release depth) | `pi_depth_check_20261013_01/run_check.py` | `pi_depth_check_20261013_01/RESULTS.md`, `runs/` |
| Table S6 (three-CV actions, expert) | `mgcv3_pi13_20261013_01/code/env_protein_mgcv3.py`, `src/collect_mgcv3_demos.py` | — |
| Fig. 7 (CV time courses) | `policy_figures.py` | `mgcv3_pi13_20261013_01/checkpoints/demos.pkl`, `demos.log`, `eval/eval_s*.json` |
| Fig. 8 (order of events) | `story_figures.py` | `Revised_2026-10-28/inputs/policy_event_times.json` (recomputed from `eval/` by `verify_manuscript_numbers.py`) |
| Fig. 9 (learned endpoint, after 1 ns) | `pymol_render.py` | `pdb_states/BC_s5001_episode.pdb`, `BC_s5001_biasoff.pdb` (episode 2) |
| Table 2, Fig. S13 (1 ns without bias) | `verify_manuscript_numbers.py`, `jcim_package_20261210/figure_S13.py` | `mgcv3_pi13_20261013_01/eval/eval_s*.json` (500 bias-off frames per episode) |
| Table 1 (Mg²⁺ shell at each stage) | — | start: `src/step3_input.pdb`; two-CV: `endpoint_all_donors_within_5A.csv`; targeted: `shell_repair_pilot_20261005_01/final_evaluation.json`; three-CV: `eval/`; reference: `canonical_gate_20261005_01/` |

All paths under `reproducibility/runs/` are shortened above to the run folder. Test episode *n* of the final policy is
evaluation seed 4999 + *n* (`eval_s5000` is episode 1).

## 3. Rerunning the simulations

Requirements as in `requirements.txt`; a GPU is strongly recommended. OpenMM picks CUDA, then OpenCL, then CPU. On our
GPU one Ras episode took about 1 h and its 1 ns continuation about 2.5 h. The Langevin integrator is not seeded, so a
rerun gives new trajectories with the same statistics, not a replay.

```bash
R=reproducibility/runs/mgcv3_pi13_20261013_01
# final policy: evaluate the trained network on new seeds (finished seeds in --out are skipped)
python $R/launch.py eval_mgcv3.py --ckpt $R/checkpoints/transformer_bc.pt --seeds 5008-5015 --bias-off-ps 1000 --out $R/eval_more
# final policy from scratch: 12 demonstrations -> behavior cloning (80 epochs) -> 8 test episodes (resumable)
python $R/supervise.py
# release-depth test (Table S5)
PYTHONPATH=src python reproducibility/runs/pi_depth_check_20261013_01/run_check.py
# targeted shell-repair runs (Section 3.3)
python reproducibility/runs/shell_repair_pilot_20261005_01/run_pilot.py
# two-CV policy (Section 3.2): demonstrations and behavior cloning, then 40-episode evaluation
PYTHONPATH=src python src/train_mgcv_bc.py --demos 16 --eval 8
PYTHONPATH=src python src/eval_mgcv.py
# analytical benchmarks: 2D architectures (20 seeds), memory test, 1D benchmark
PYTHONPATH=src python src/sweep_analytical_2d.py
python reproducibility/runs/memory_ablation_20261005_01/memory_ablation.py
python shared_and_support/scratch/transformer_1d_benchmark/code/train_bc_1d.py
```

`launch.py` runs the scripts in `src/` against the 13 Å copy of the environment in `code/` and refuses to start if any
other environment is loaded; `ENV_DIFF.txt` shows that the copy differs from `src/env_protein_mgcv3.py` only in the
release target. `PLAN.md` and `RESULTS.md` in the run folder give the plan written before the run and its results.
Every script states its options with `--help` or in its first lines.

System inputs: `src/step3_input.psf`, `src/step3_input.pdb` and `src/toppar/` (CHARMM36m, CHARMM-modified TIP3P), the
serialized OpenMM system in `reproducibility/runs/model_20261003_setup_01/`, coordination definitions in
`reproducibility/coordination_v1.json`, and the two GDP·Mg pose templates in
`reproducibility/runs/reference_resolution_20261003_01/repair2_*/after_k0.npz`.

## 4. Folder guide

| Folder | Content |
|---|---|
| `src/` | Environments, agents (causal Transformer, MLP), behavior cloning, DAgger, evaluation; CHARMM inputs |
| `reproducibility/` | Coordination and bias-force specifications and tests, analysis helpers, `jcim_package_20261210/` (this package's scripts) |
| `reproducibility/runs/mgcv3_pi13_20261013_01/` | Final three-CV policy: 13 Å environment copy, demonstrations, trained network, test records, end coordinates, `verify_results.py` |
| `reproducibility/runs/shell_repair_pilot_20261005_01/` | Targeted shell-repair runs (records, extracted traces, analysis code) |
| `reproducibility/runs/pi_depth_check_20261013_01/` | Release-depth test |
| `reproducibility/runs/canonical_gate_20261005_01/` | Calibrated GDP·Mg product criterion |
| `reproducibility/runs/memory_ablation_20261005_01/` | Memory test on the 2D potential |
| `reproducibility/runs/recovery_20260924_03/` | Analysis tables and code for the analytical benchmarks and the two-CV policy |
| `shared_and_support/scratch/` | 1D and 2D benchmark code, data and models; two-CV pathway records |
| `results_analytical_2d_n20/`, `results_protein_mcv/`, `checkpoints/` | 2D architecture comparison; two-CV policy evaluations and checkpoints |
| `Paper A/Draft/Revised_2026-10-28/` | Figure scripts, their inputs, structures (`pdb_states/`) and PyMOL renders (`figures/pymol/`) |
| `figures_JCIM/` | `submitted/` and `regenerated/` figures, named by manuscript number |

The project code is available under the [MIT License](../../LICENSE). See the [CHARMM attribution](../../src/toppar/NOTICE.md) for the simulation inputs.
