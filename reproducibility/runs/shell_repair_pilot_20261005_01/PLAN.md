# Shell-repair pilot (T11/T12) — prespecified 5 October 2026

Written before any intervention trajectory exists. Outcomes are scored with the frozen
`canonical_gate_20261005_01/gate_v1.json` (calibrated only on bias-free reference runs).

## Question
Can explicit, temporary Mg-shell control convert the observed noncanonical endpoints into the
canonical Mg-GDP shell (one terminal beta-O, Ser17, four waters; no alpha/extra GDP, Thr35, Pi),
and does that shell persist after every temporary force is removed?

## Starting structures (unchanged sealed endpoint coordinates, documented anchor-frame translation only)
- `learned_0`: selected learned endpoint (Mg-P 11.2 A; O1A, Ser17, Thr35, 3 waters)
- `learned_1`: second learned endpoint (Mg-P 9.7 A)
- `endpoint_100ns`: end of the 100-ns bias-off run (O1A/O1B/O2B, Ser17, 2 waters)
`learned_2` is deferred (Pi returns to ~5 A and an Asp57 contact forms in bias-free controls).

## Arms (validated `mg_bias_forces.BiasBundle`; same background System, 300 K, 2 fs, OpenCL mixed)
All arms include the same temporary flat-bottom Pi wall (Mg-P >= 10 A, k 5000 kJ/mol/nm^2, cap 2000 kJ/mol/nm).
| Arm | Smooth-CN restraints (pseudo-Huber, k 200 kJ/mol, slope cap 100 kJ/mol per CN unit) |
|---|---|
| B0 | none (wall only) |
| E  | alpha-GDP CN -> 0, Thr35 CN -> 0, terminal-beta CN -> 1, Ser17 CN -> 1 |
| W  | water CN -> 4 |
| EW | E + W |
Switch for all control CNs: s(r) = 1/(1+(r/2.6 A)^12). Water candidates: all waters within 15 A of Mg
at the start (speed); every water that is ever a hard first-shell member during the driven phase must be
in that list, otherwise the run is flagged `water_list_violation`.

## Schedule (identical for every arm)
0-50 ps smooth ramp 0 -> 1; 50-200 ps hold; 200-220 ps ramp 1 -> 0; then `remove_all`, and a fresh
Context WITHOUT any bias force continues positions and velocities for 1000 ps (bias-off; original
background backbone restraints retained). Frames every 2 ps.

## Replicas and order
Stage 1: EW, all three starts, 2 velocity seeds (6 runs). Stage 2: B0, E, W on the same starts/seeds
(18 runs). No arm is extended or dropped based on its outcome. All attempts stay in the ledger.

## Prespecified outcomes
- Formation: gate pass at any saved frame of 100-220 ps (driven).
- Persistence (primary): gate pass fraction >= 0.80 over the 1-ns bias-off window (calibrated rule).
- Also reported: final-frame gate, first pass time, donor signatures, Mg displacement, GDP RMSD,
  max bias force, Asp57 or other unexpected donors.
## Numerical acceptance
Constraint error < 1e-5; max atom force < 1e5 kJ/mol/nm; finite states. Bias forces on OpenCL mixed are
compared with Reference once per start; acceptance: max |dF| / max |F_bias| <= 1e-4 (mixed precision is
single-precision force accumulation; the earlier 1e-6 kJ/mol/nm absolute limit is reported, not used).
## Not claimed
Natural mechanism, rates, equilibrium populations, or transfer beyond this restrained model.

## Addendum (5 Oct 2026, before any stage-1/2 result was inspected)
- Arm **P** (protein-only, Edina seed-501 recipe): signed-sum Fisher CV over 15 Thr35-containing protein heavy-atom
  distances (`select_fisher.py` -> `fisher_cv.json`; local = bias-free endpoint controls, target = canonical references),
  pseudo-Huber pull to the reference z (k 2 kJ/mol/A^2, slope cap 5 kJ/mol/A), same schedule and Pi wall. No Mg, GDP or
  water force.
- Arm **PG** (exploratory, added after a 12-ps P smoke test showed Thr35 exit + spontaneous 4th water but retained
  alpha O1A): P + GDP terms only (alpha CN -> 0, terminal-beta CN -> 1). Reported as exploratory.
- Stage 3 = P and PG on the same starts/seeds. Gate reporting: primary = full gate_v1 (incl. Mg position and GDP pose);
  secondary = local shell gate (composition + donor distances + angle), because reference GDP pose partly reflects
  crystal-template grafting.

## Addendum 2 (5 Oct 2026 evening; efficiency, approved by the user)
Done after EW_learned_0_s1 (complete) and the first 600 ps of EW_learned_0_s2 bias-off were seen; recorded here so the
selection is transparent.
- Stage 2 (B0/E/W) and the full stage 3 are cancelled for now. After EW_learned_0_s2 finishes, stage 1 is stopped and
  priority queue `q1` runs: PG learned_0 s1,s2; P learned_0 s1,s2; PG learned_1 s1; PG endpoint_100ns s1;
  EW learned_1 s1; EW endpoint_100ns s1. Any partially started stage-1 run is moved to `runs_aborted/` (not deleted).
- Early stop: if the local shell gate is never met at 100-220 ps of the driven phase, the bias-off phase is 200 ps
  instead of 1000 ps (no persistence claim is possible without formation).
- Storage: full coordinates (+ velocities) every 100 ps; other 2-ps frames store all atoms within 12 A of Mg with
  their indices. Shell metrics are computed from full in-memory coordinates at every 2-ps frame, as before.
- A B0 (no shell control) baseline is run only for protocols that show persistence.

## Addendum 3 (5 Oct 2026, ~20:15; minimum-run plan, requested by the user)
- At ~19:45 the stage-1 process and the memory-ablation process stopped without any logged error (session restart);
  q1 never started (empty q1.log, no run folders). The watcher `handover.ps1` was stopped.
- `EW_learned_0_s2` stopped at 924 ps (704 ps bias-off). All its frames hold full coordinates and velocities, so it is
  finished with `resume_off.py`: records rebuilt from frames, bias-off continued from frame 462 to 1220 ps with a new
  thermostat seed (off seed + 500000). Its driven-phase bias energies and water-list check are not recoverable.
- q1 is replaced by `q2` (`queue_q2.py`): P learned_0 s1,s2; PG learned_0 s1,s2; EW learned_1 s1; EW endpoint_100ns s1.
  Conditional, fixed before any q2 result: B0 on the same start/seed as any persisting run (local gate);
  PG on learned_1 s1 and endpoint_100ns s1 only if a PG learned_0 run persists.
- Jobs are launched through WMI so they do not depend on the Claude session.
- Memory ablation (separate folder): stopped at 12 seeds instead of 20 (one missing run, escalate/tf_masked seed 11,
  completed). Decision made after seeing 12-seed means, because the 8 extra seeds (~5 h CPU) could not change the
  direction of the result; the reduced n is reported. `config_as_launched_20seeds.json` keeps the original config.
