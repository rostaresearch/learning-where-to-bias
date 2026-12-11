# T09: prospective diagnostic runner, recorded states, and episode isolation

`src/mg_protocol.py` is an opt-in successor component. It does not alter or import the historical molecular environments, overwrite their checkpoints, or reinterpret their files. This version supports an explicit fixed schedule on OpenMM's Reference platform. It does not train or invoke a learned policy and does not implement the missing reference-calibrated canonical-product gate.

## Episode identity and randomness

Every attempt constructs a **fresh System, Langevin-middle integrator, and Context** from the supplied background System XML. A persistent Context is not reset by only changing positions or reseeding velocities. No prior hills, thermostat state, policy history, or time counter can carry into the next attempt through this API.

Thermostat and velocity seeds are separate, explicit, positive signed 32-bit integers. Zero is rejected because OpenMM treats it as automatic seed selection. An optional complete velocity array permits matched initial velocities; it is saved before velocity-constraint projection. Supplied arrays and generated velocities are distinguished in the manifest. Equal seeds across interventions are not presented as proof of identical stochastic paths on every platform. Reproducibility is tested on the current Reference/runtime combination only.

The requested initial positions are saved. Positions and velocities are projected onto the background constraints using the declared tolerance. No minimization, translation, topology replacement, or HMR is silently performed by the runner. Any caller preparation, including the known source-model translation, must have an explicit input record. The saved initial observation contains the actual post-projection state. The run manifest includes all particle masses through the full System XML; an integrator description alone is not a mass specification.

## Hamiltonian and atom-order binding

The caller supplies a registry fingerprint and coordinate keys in exactly the System's atom order. Mismatched fingerprints, missing keys, and reordered coordinates fail before dynamics. An OpenMM System alone does not encode enough chemical identity to prove its atom mapping: the fingerprint is an explicit caller attestation backed by the archived PSF/topology/source hashes. This limitation is recorded rather than hidden.

The background force inventory includes class, name, force group, and reciprocal group where applicable. Fixed-box operation rejects background barostats and additional stochastic thermostats. `BiasBundle` is the sole owner of added temporary forces; duplicate namespaces, occupied groups, invalid boxes, and changed boxes are rejected by its existing checks. The initial augmented System, background System, integrator, coordinate registry, observation configuration, protocol, code snapshots, and source hashes are archived separately.

## Schedules and propagation

The protocol declares a driven-step budget, a bias-off-step budget, and an integration chunk size. Every requested integration step is propagated exactly, including the last partial chunk. A zero budget causes no integration. The maximum scalar/coordinate observation spacing is one ps; all chunk boundaries are recorded. This is an upper-bound requirement, not evidence that one ps resolves every ligand exchange.

Ramps begin at zero and use the T08 smoothstep function. This driver applies sampled values **piecewise constantly between chunks**; the energy is not continuously interpolated within an integrator step. Ramp starts, ramp ends, hill-deposition steps, removal time, and final budget are explicit boundaries. A newly deposited hill has zero activation and ramps over its declared number of steps. A zero-amplitude action consumes no slot; exhaustion is an explicit failure and cannot overwrite another hill.

Saved observations bracket parameter changes: `after_integration_before_schedule_update` and `after_schedule_update` can have the same physical time but different Hamiltonians. The first observation is the fresh zero-bias state. These duplicate-time records document interventions; they must not be counted as extra independent trajectory frames or naively averaged as time occupancy.

At the prescribed end of the driven phase, every temporary term is removed, all hill amplitudes/records are cleared, and the empty bundle is re-enabled. Added energy and force must remain exactly zero on every subsequent recorded bias-off state. Background forces remain. Apparent shell formation never shortens an arm's prescribed duration in this runner; no historical arm-dependent reward or stopping behavior is inherited.

## Logged scientific quantities

Each observation has a non-pickled compressed NumPy state file containing full positions in Å, velocities in nm/ps, the periodic box in Å, actual step index, and time in ps. Its JSON companion includes:

- T07 donor identities and distances within the declared export radius, group-resolved hard counts and smooth readouts, total coordination, Pi separation, candidate-composition flags, and the angular diagnostic.
- Total potential and kinetic energy, added-force energy, Context parameters, complete hill parameters/fractions, term-resolved energies, maximum per-atom forces, and the Mg reaction-force vector for each added term.
- The largest total and added per-atom force norms, independent bias energy/force reconstruction errors, phase, observation reason, and file hash.
- Minimum-image Mg displacement from the initial snapshot, explicitly **not** an aligned reference displacement or unwrapped diffusion measurement.
- Null aligned-reference Mg and GDP-pose metrics, with the reason that no calibrated reference is available. Full coordinates are retained for later validated alignment/pose analysis. This null is not a zero displacement or a passed criterion.

All water oxygen identities are interchangeable in the smooth force coordinate; no incoming water is selected by name. The full coordinates permit later changes to membership cutoffs and full-donor rescoring. The integer water count and total donor count are separate fields. Neither is called `n_shell`.

`rescore_run(run_directory)` reconstructs the registry from the archive, verifies the file hashes, and independently recomputes each chemical observation with the shared T07 definitions. No MD, external topology file, or original live Context is needed. Stored code/version records document the software needed for reproducing these observations. A binary checkpoint is also retained for successful numerical runs, but it is runtime/platform-specific and is not a portable thermostat-RNG state specification.

## Force monitoring and accounting for failures

An independent NumPy chain-rule calculation decomposes the added force into every coordination term, the temporary Pi wall, and individual hills, including reactions on Mg. The assembled energy/force must agree with OpenMM's dedicated bias group on the Reference platform within the stated numerical tolerances (1e-7 kJ/mol and 1e-6 kJ/mol/nm maximum-component error).

Explicit total and added per-atom force limits are required. The runner checks them at every recorded boundary, saves the failing state, and stops without clipping the force. It does not guarantee that a larger force did not occur inside a chunk. Production force limits and monitoring cadence require physical/numerical calibration; the very loose full-background ceiling in a short diagnostic fixture is not a recommended production safety limit.

Every newly created attempt directory immediately receives `attempt.json`. Existing directories cannot be overwritten. `events.jsonl` is flushed after each event, and `outcome.json` records normal budget completion, a safety stop, numerical failure, protocol error, or interruption handled by Python. A process killed outside Python may leave only a started attempt; that remains an incomplete attempt and must not disappear from an ensemble ledger.

Normal budget completion is named `budget_completed_unvalidated_product`, not success. Candidate composition seen, absent at the final observation, and loss observed after force removal are separate descriptive flags. No candidate-composition observation is promoted to a canonical product, calibrated persistence result, equilibrium population, or native rate.

## Validation and boundaries of completion

Twelve added tests check exact step accounting, zero-step behavior, schedule boundaries, removal, offline rescoring and tamper detection, isolated reproducible episodes, separate velocity/thermostat seeds, failure retention, invalid atom mapping, zero seeds, bad cadence, capacity exhaustion, explicit velocities, and overwrite rejection. The existing 33 analysis/model/CV/force tests remain applicable.

The archiving driver is `reproducibility/validate_mg_protocol.py`. Its optional `--full-system-smoke` runs exactly **two driven plus one bias-off 2-fs steps** on the supplied 100,027-atom noncanonical restart: 0.006 ps total. It is a bounded numerical/logging test, not a canonical-reference control, chemical rescue, or production run. Its independent offline rescore covers every recorded state. The driver also records deliberate synthetic failures and screens locally available uncompressed structures without changing them.

T09's diagnostic runner can be validated separately from its future scientific use. Remaining work includes reference-based aligned Mg/GDP/protein metrics, calibrated simultaneous persistence criteria, accepted production-platform precision/tolerances and performance, frozen physical schedules/limits, and controller integration when the pilot supports it. T10 reference controls still precede T11 intervention comparisons and T13 retraining.

## Reproduction

From the project root, using the existing `.venv_reproduce` environment:

```powershell
& '.venv_reproduce/Scripts/python.exe' -B -m unittest discover -s reproducibility -p 'test*.py' -v
& '.venv_reproduce/Scripts/python.exe' -B 'reproducibility/validate_mg_protocol.py' --run-id NEW_UNIQUE_RUN_ID --full-system-smoke
```

The commands create new run outputs and diagnostic trajectories. They do not edit the original manuscripts or historical research results. Only a completed run-specific `validation.json` reporting `passed` establishes completion of the archived check.
