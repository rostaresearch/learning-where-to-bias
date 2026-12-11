# 13-Å repeat of the learned 3-CV policy (13 Oct 2026)

## Why
In the 10-Å run (`mgcv3_20261006_01`) the learned policy formed the reference GDP·Mg shell in 5/7 evaluation episodes
and the shell persisted in 5/5, but the full product (shell and Pi ≥ 7.4 Å) persisted in only 3/7: in two successes Pi
returned to 5–6 Å within 35–100 ps of bias removal. The release-depth check (`pi_depth_check_20261013_01/RESULTS.md`)
showed that distance decides: Pi held at 10 Å returned to ~7 Å, Pi moved to 13 or 15 Å stayed out for 500 ps (resting
near 11.5 Å in three of four runs), and the first shell was canonical in every frame.

## What changes
One line of the environment: `TARGET_CV1_A` 10.5 → 13.5 Å with the same ±0.5 Å radius. An episode can succeed only
with Mg–P ≥ 13 Å; the expert pushes Pi until 13.5 Å. Everything else is identical to the 10-Å run: CV2, CV3, action
ranges, expert rule for CV2/CV3, 80 actions of 10 ps, 12 demonstrations (seeds 1000–1011), 80 BC epochs, greedy
evaluation on seeds 5000–5007, 1 ns without bias after every success, calibrated gate.

The observation normalizes CV1 by the target span (now 10.18 Å instead of 7.18 Å), so the policy is trained from
scratch; the 10-Å checkpoint is not reused.

## Isolation
- `code/env_protein_mgcv3.py` is a copy of `src/env_protein_mgcv3.py` with that one change (`ENV_DIFF.txt`).
- `launch.py` runs the unchanged scripts in `src/` with `code/` ahead of `src/` on the module path and refuses to
  start unless the loaded environment is this copy with the 13.5-Å target.
- All outputs are written here: `checkpoints/` (demos, network), `eval/`, logs. Nothing in `src/`, `checkpoints/`
  (project root) or `mgcv3_20261006_01/` is written.

## Steps (`supervise.py`, resumable, restarts dead processes)
1. 12 expert demonstrations → `checkpoints/demos/`, `checkpoints/demos.pkl`
2. Behavior cloning → `checkpoints/transformer_bc.pt`
3. Evaluation, 8 seeds, with coordinates saved for every episode → `eval/`

No DAgger round: in the 10-Å run it was not evaluated far enough to matter, and BC alone answers the question here.

## Decision rules, fixed before the run
- Expert: if fewer than 8/12 demonstrations reach the gate, stop and inspect the failures before training (the
  known risk is Pi drifting far beyond the target while the fourth water has not entered).
- Result to report, whatever it is: reached k/8; first shell canonical ≥ 80% of bias-off frames; product (local gate
  ≥ 80% of bias-off frames); full gate; Mg–P median after bias removal. Compared directly with the 10-Å run.
- 80 actions were enough at 10 Å (successful episodes took 34–50). If demonstrations fail only by running out of
  actions, that is recorded as the reason, and the limit is raised in a new, separately named run.

## Limits
One starting structure, 8 evaluation seeds, backbone restraints retained, prescribed release depth, imitation of a
hand-written expert.
