# Manuscript reproducibility and issue resolution

This is the active execution area for the 24 September resolution plan. Original simulations, checkpoints, manuscripts, review documents, and supporting folders remain in their original locations. Organizing the project means giving those records a single indexed workflow; it does not mean moving or overwriting historical evidence.

Start with the [current evidence gallery](runs/recovery_20260924_03/index.html), [task-by-task status](TASK_STATUS.md), [131-finding resolution register](issue_resolution_register.csv), and [caption/manuscript changes](CAPTIONS_AND_MANUSCRIPT_CHANGES.md). The gallery separates original images, historical recipe redraws and corrected diagnostic candidates. Its [validation report](runs/recovery_20260924_03/reports/validation.json) records execution results; successful execution does not close the outstanding scientific tasks.

## Run the workflow

The latest component is the opt-in [T09 diagnostic protocol runner](PROTOCOL_RUNNER_SPECIFICATION.md), implemented in `src/mg_protocol.py`. It creates a fresh simulation for each attempt, uses separate thermostat/velocity seeds, preserves every requested integration step, records complete coordinate states and donor measurements, removes all temporary forces, and retains failed attempts. All 45 component tests pass. The [archived run report](runs/protocol_20260925_01/REPORT.md) records the full-system check and local reference inventory. This Reference-platform runner is not yet a calibrated product classifier or a production controller. Reproduce with a new, unused run ID:

```powershell
.\.venv_reproduce\Scripts\python.exe -B -m unittest discover -s reproducibility -p 'test*.py' -v
.\.venv_reproduce\Scripts\python.exe -B reproducibility/validate_mg_protocol.py --run-id protocol_NEW --full-system-smoke
```

The optional full-system check launches exactly 0.006 ps of diagnostic MD. Its deliberately loose monitoring thresholds and numerical fixture strengths are not production recommendations. The next scientific dependency is a provenance-backed canonical GDP/Mg reference and its model validation, not a plot adjusted to four waters.

The preceding component is the opt-in [T08 force implementation and specification](BIAS_FORCE_SPECIFICATION.md). It adds periodic Gaussian hills, coordination restraints and a temporary Pi wall with explicit units, initially inactive terms, sampled ramp helpers and complete removal. Diagnostic targets/strengths are not a selected physical repair protocol. Its [completed validation](runs/forces_20260925_04/validation.json) passed, including the 0.08-ps Reference integration/removal check. Reproduce with a new, unused run ID:

```powershell
.\.venv_reproduce\Scripts\python.exe -B -m unittest discover -s reproducibility -p 'test_*.py'
.\.venv_reproduce\Scripts\python.exe -B reproducibility/validate_bias_forces.py --run-id forces_NEW
```

The preceding work is [T07 shared geometry and donor measurements](runs/coordination_20260925_03/REPORT.md), documented in the [observation schema](COORDINATION_SCHEMA.md). The observation module is separate from the historical MD environment; its canonical-product gate remains unavailable pending reference calibration. Reproduce the three-structure audit with:

```powershell
.\.venv_reproduce\Scripts\python.exe -B -m unittest discover -s reproducibility -p 'test_*.py'
.\.venv_reproduce\Scripts\python.exe -B reproducibility/validate_coordination.py --run-id coordination_NEW
```

The preceding work package is [T02 physical-model verification](runs/model_20260924_03/REPORT.md), with a separate [Methods draft](MODEL_METHODS_DRAFT.md). It builds and serializes the current local OpenMM System without creating a simulation Context or running MD. Install the model environment and run that audit with:

```powershell
.\.venv_reproduce\Scripts\python.exe -m pip install -r reproducibility/requirements_model.txt
.\.venv_reproduce\Scripts\python.exe -B reproducibility/test_model_specification.py
.\.venv_reproduce\Scripts\python.exe -B reproducibility/model_specification.py --run-id model_NEW
```

The figure workflow remains:

From the project root in PowerShell:

```powershell
python -m venv .venv_reproduce
.\.venv_reproduce\Scripts\python.exe -m pip install -r reproducibility/requirements.txt
.\.venv_reproduce\Scripts\python.exe -B reproducibility/test_analysis.py
.\.venv_reproduce\Scripts\python.exe -B reproducibility/reproduce.py --run-id my_new_run
```

Use a new run ID each time. Existing output directories are rejected. The figure workflow launches no training, atomistic MD, or remote login; the separate T08/T09 validation commands above can run explicitly documented numerical MD checks. Figure 2 executes the original numerical replay of stored analytical bias/noise histories; this is explicitly recorded rather than described as a simple image redraw.

Open `runs/<run-id>/index.html` to compare every original embedded manuscript/SI figure with available redraws and corrected candidates. Consult `reports/validation.json` first: a script can run successfully without resolving a scientific limitation.

## Organization

| Location | Purpose |
|---|---|
| `shared_and_support/` | Original transferred datasets, scripts, checkpoints and scratch records |
| `comments_and_reviews/` | Original scientific correspondence and historical protocol descriptions |
| `src/`, `results_*/`, `checkpoints/` | Existing scientific implementation and historical runs |
| `Paper A/Draft/Draft_by_Edina/` | Draft figures, original rendering scripts, derived exports |
| `Paper A/manuscript_JCIM.docx`, `supporting_information_JCIM.docx` | Authoritative embedded figure/table versions being compared |
| `Paper A/provenance/` | Earlier immutable T01 captures, predating scratch recovery |
| `reproducibility/common.py` | Restricted numerical archive loading, event definitions, hashing, I/O |
| `reproducibility/analyze_paths.py` | Exact Figure 5 CSV reproduction; corrected cohort/event analyses; expert contact diagnostics |
| `reproducibility/audit_structures.py` | Periodic all-donor endpoint screen and local PSF atom/protonation inventory |
| `reproducibility/route_model.py` | Static accumulated-bias reactive-current reconstruction and grid sensitivity |
| `reproducibility/reproduce.py` | Single entry point, archived/corrected figure separation, complete artifact registry |
| `reproducibility/test_analysis.py` | Scientific edge-case tests |
| `reproducibility/runs/<id>/historical/` | Redraws of original recipes, including known analytical defects; not submission figures |
| `reproducibility/runs/<id>/corrected/` | Revised diagnostic candidates with explicit scope |
| `reproducibility/runs/<id>/tables/` | Machine-readable numerical evidence and per-path events |
| `reproducibility/runs/<id>/reports/` | Hash inventory, validation, numerical reproduction and figure/table status |

Every run freezes the Python source files, package versions, input hashes and generated-file hashes. Source files are hashed again after completion. Archives are read in place; duplicate paths are not counted as extra experiments. A content hash verifies bytes, not their use in a historical simulation. The local environment is a new analysis environment, not a recovered historical MD environment.

## What scratch recovery established

### Figure 5: an exact data chain

`scratch/ras_pathway_conservation/pathway_collect.py` collects per-action vectors from the BC Transformer. Its `--cv1-only` mode zeros the Mg–O3B hill amplitude; it does not select the separate expert matched-depth environment mode. In particular, do not transfer the later `cv2_enabled=False` stopping-rule description to this learned ablation. The same CN-containing gate remains in the imported default environment. Exact historical environment/checkpoint content hashes were not stored.

The collector produced `scratch/mgcv_pathway/out/pathways.npz` and `out_1d/pathways.npz`; copies and analysis exports are in `scratch/ras_pathway_conservation/data/` and `data/cv1only/`. The latter two are the canonical inputs for this workflow. The fifteen two-CV seeds are 40000–40014; the five stored one-CV seeds are 40000–40004. The one-CV job requested six episodes, but only five are stored; its termination reason is unknown. Shared seed labels do not by themselves verify identical random streams or fully paired physical starting conditions.

`analyze_pathway.py` linearly interpolates each path onto 25 action-progress points and writes `pathway_envelopes.csv` and `pathway_events.csv`. Those four exports match Edina's prefixed manuscript CSVs byte for byte. The workflow independently repeats the arithmetic and requires exact numerical equality.

Three necessary corrections are implemented in new outputs:

1. Historical means condition on success when at least two successes exist. That uses 14/15 two-CV paths but all 5 one-CV paths. Corrected means use all saved paths in both arms; successful-only averages remain documented as historical evidence.
2. Historical events use Pi ≥6.0 Å and CN ≥2.6; later plotting lines use Pi ≥7.4 Å and CN ≥2.8. New events explicitly use 7.4/2.8 and preserve separate O3B exclusion ≥4.5 Å. Counts happen to agree across these thresholds for these paths; event times need not.
3. Events, final-frame outcomes and joint Pi/CN attainment are separately tabulated. None is called full canonical product formation. Persistence sensitivity uses 1/2/3 saved observations and is not post-bias persistence.

The historical two-CV endpoint average is approximately 3.018 continuous CN, versus 2.954 when all fifteen paths are included. Seed 40013 reaches approximately 3.958 at one final saved observation, while Thr35 remains approximately 1.98 Å from Mg. Thus a near-four CN excursion exists in this ensemble, but the six recorded features cannot establish a four-water, one-β, no-α, Thr35-off motif. This ensemble is distinct from the selected 100-ns trajectory, where Edina reports no four-water saved frame.

### Endpoint structures and local topology

Both selected endpoint PDBs are recovered under `scratch/codex_ras_figures_20260826/`. Their SHA-256 values exactly match Edina's report. The new audit screens every O/N/S atom, applies each orthorhombic PDB box, exports distances and cutoff sensitivity, and draws the complete close-donor shell. It does not infer trajectory populations from two structures.

The local PSF explicitly labels the free phosphate residue `H2PO4`, with two hydrogen atoms and summed charge approximately −1 e. This is evidence about the local input topology, not proof of historical preparation or suitability of that protonation state. All relevant topology atom indices, names, types, charges and masses are exported.

### Analytical route metric

The recovered `transformer_2d_benchmark/code/transformer_pareto_2d.py` and `pareto_distortion_2d.py` expose the estimator: construct a four-neighbour reversible rate model from the analytical surface; add the final accumulated bias; solve its stationary committor/current; compare normalized positive net currents. It is not a direct empirical overlap of the nonstationary driven trajectories.

The new sparse implementation uses the same rate convention, Boltzmann stationary distribution justified by detailed balance, single nearest-grid-node A/B and reflecting grid boundaries. It validates committor residuals/current normalization, compares all twenty gentle-Transformer episodes against archived per-episode values at N=40, and reports N=30/50 sensitivity. It does not convert static-model times into physical speedups or substitute the eight-run `paths_M.json` for the missing selected twenty-run MLP cohort. Numerical differences from archived values remain visible.

## Boundaries of current corrections

- Normalized action progress is not physical reaction progress or an unbiased kinetic clock. Different stop times can align terminal gate crossings artificially.
- Water CN is dimensionless and continuous. Integer water counts require distances/atom identities; full-shell geometry requires coordinates.
- First crossing, already-satisfied-at-start, and not observed before the end are distinct event statuses. An unobserved event is not proof of impossibility. The finite driven window is an observation limit, not automatically a formal noninformative statistical censoring model.
- A one-observation terminal crossing does not demonstrate persistence. Opposite-direction water changes are not pooled as entry.
- Bootstrap architecture intervals use the training seed as the sampling unit and are exploratory, unadjusted contrasts. Absence of a clear difference does not prove parity/equivalence.
- Fisher contrasts on all ablation paths are labeled exploratory independent-sample calculations; five shared seed labels and possible dependencies preclude presenting them as a definitive paired causal test.
- Historical rendering preserves questionable wording to document the original. Only corrected candidates should be considered for later manuscript integration.

## Remaining evidence and next work

The figure/table registry covers all six main figures, twelve SI figures and three tables. An archived image is not numerical reproduction. A redraw from aggregate CSVs is not reproduction from full trajectories. The registry and `TASK_STATUS.md` keep these distinctions explicit.

Missing primary inputs still include the full 100-ns DCD with time/box/topology binding, the dense audit's original script/clean output, production logger/runtime records, selected twenty-run MLP route comparison and full 99-row regression design, and original Fisher-501/401 protocol/trajectory records. The recovered donor-report Markdown files are reports, not the missing audit implementation.

Until these are recovered, full T03, selected-comparison T05/T06, and the affected manuscript claims remain open. Prospective model controls, CV/force validation, MD pilots, bias-off persistence and conditional retraining follow T07–T14 of the existing plan; they are not replaced by plot generation. Do not edit a target curve to four waters or force new analyses to reproduce a desired chemical result.
