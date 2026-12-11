# 13-Å repeat — results (17 Oct 2026)

Complete: 12 expert demonstrations, BC training, greedy evaluation on seeds 5000–5007 with 1 ns without bias after
every success (`eval/eval_s*.json`, `eval.log`). The evaluation process stopped once (17 Oct 01:14) and was restarted
by the supervisor; finished seeds were skipped. The run was also paused from 14 Oct 23:11 to 16 Oct 17:32.

## Comparison with the 10-Å run (same seeds, same scripts; only the release target differs)

| | 10 Å (`mgcv3_20261006_01`, 7 of 8 seeds) | 13 Å (this run, 8 seeds) |
|---|---|---|
| Expert demonstrations reaching the gate | 10/12 | 12/12 |
| Policy episodes reaching the gate | 5/7 | 8/8 |
| First shell canonical ≥ 80% of bias-off frames | 5/7 | 8/8 |
| Product persists (local gate ≥ 80% of bias-off frames) | 3/7 | 8/8 |
| Full gate ≥ 80% of bias-off frames | 1/7 | 4/8 |
| Mg–P median after bias removal, successes | 5.2–9.4 Å | 9.2–12.9 Å |
| Actions per successful episode | 34–50 | 37–52 |

## Per seed, 13 Å

| Seed | Actions | First shell | Local gate | Full gate | Mg–P median (Å) | Mg displacement median (Å) | GDP RMSD median (Å) |
|---|---|---|---|---|---|---|---|
| 5000 | 37 | 1.00 | 1.00 | 0.00 | 12.0 | 1.13 | 0.99 |
| 5001 | 40 | 1.00 | 1.00 | 0.98 | 12.9 | 0.71 | 0.50 |
| 5002 | 49 | 1.00 | 1.00 | 0.95 | 11.9 | 0.66 | 0.49 |
| 5003 | 46 | 1.00 | 1.00 | 0.01 | 10.4 | 0.90 | 0.98 |
| 5004 | 52 | 1.00 | 1.00 | 0.00 | 10.3 | 1.12 | 0.98 |
| 5005 | 44 | 1.00 | 1.00 | 0.95 | 9.2 | 0.58 | 0.49 |
| 5006 | 50 | 1.00 | 1.00 | 0.02 | 12.4 | 0.81 | 1.00 |
| 5007 | 43 | 1.00 | 1.00 | 0.91 | 11.3 | 0.82 | 0.54 |

Gate bounds: Mg displacement ≤ 1.01 Å, GDP heavy-atom RMSD ≤ 0.82 Å (calibrated on the reference runs).

## Reading
- Raising the release depth removed both failure modes of the 10-Å run: no episode failed, and Pi stayed out after
  bias removal in every episode (no frame-level fall-back; local gate ≥ 0.998).
- The first shell (one β-O, Ser17, four waters, Thr35 out) was canonical in every bias-off frame of every episode.
- The full gate splits the episodes into two groups by GDP pose: median GDP RMSD 0.49–0.54 Å (passes, 4 episodes) or
  0.98–1.00 Å (fails, 4 episodes), with no value in between. This looks like two discrete GDP conformations rather
  than noise, and it is the only reason the full gate fails; two of the four also exceed the Mg-displacement bound.
  Which GDP group an episode ends in is not explained yet.
- After release Pi settles at 9–13 Å, consistent with the resting position near 11.5 Å seen in the depth check.

## Limits
One starting structure, 8 evaluation seeds, backbone restraints retained, imitation of a hand-written expert, the
release depth chosen from the depth check (two episodes). The 10-Å comparison has 7 seeds (seed 5007 was not run).
