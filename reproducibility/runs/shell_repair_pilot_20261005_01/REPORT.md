# Shell-repair pilot (T11/T12): final result, 6 Oct 2026

Protocol, arms and outcomes were fixed in advance in [PLAN.md](PLAN.md) (including addenda 1–3, which record every
change of scope and why). Per-run numbers are in `final_evaluation.json` (from `evaluate_final.py`) and
`runs_summary.csv`. All 12 attempts are reported; none was dropped.

Gate: `gate_v1`, calibrated on 4OBE/6MBT reference MD (`../canonical_gate_20261005_01`). Primary = full gate
(shell composition β-O1B + Ser17 + 4 waters, donor distances, angle, Mg position, GDP pose). Secondary = local
shell gate (composition, distances, angle only). Persistence = gate passed in ≥ 80% of bias-off frames.

## Results (bias-off = fresh System with no bias force; 1 ns if the shell formed, else 200 ps)

| Arm | Start | Seed | Shell formed (driven) | Full gate, bias-off | Local gate, bias-off | Final shell |
|---|---|---|---|---|---|---|
| B0 (wall only) | learned_0 | 1 | no | 0.00 | 0.00 | O1A, Ser17, Thr35, 3 W |
| B0 (wall only) | learned_0 | 2 | no | 0.00 | 0.00 | O1A, Ser17, Thr35, 3 W |
| P (Edina protein-only Fisher) | learned_0 | 1 | no | 0.00 | 0.00 | O1A, O1B, Ser17, 3 W |
| P (Edina protein-only Fisher) | learned_0 | 2 | no | 0.00 | 0.00 | O1A, O1B, Ser17, 3 W |
| PG (P + GDP terms) | learned_0 | 1 | yes | **0.96** | **0.96** | O1B, Ser17, 4 W |
| PG | learned_0 | 2 | yes | 0.21 | **1.00** | O1B, Ser17, 4 W |
| PG | learned_1 | 1 | yes | 0.05 | **1.00** | O1B, Ser17, 4 W |
| PG | endpoint_100ns | 1 | yes | 0.04 | **1.00** | O1B, Ser17, 4 W |
| EW (direct shell CN control) | learned_0 | 1 | no | 0.00 | 0.00 | O1B, Ser17, Thr35, 3 W |
| EW | learned_0 | 2 | yes | **1.00** | **1.00** | O1B, Ser17, 4 W |
| EW | learned_1 | 1 | no | 0.00 | 0.00 | O1B, Ser17, Thr35, 3 W |
| EW | endpoint_100ns | 1 | no | 0.00 | 0.00 | O1A, O1B, Ser17, 3 W |

Where the full gate fails but the local gate passes (PG learned_0 s2, learned_1, endpoint_100ns), the only failing
field is GDP pose: median GDP RMSD 0.93–0.96 Å vs bound 0.82 Å (Mg position passes). The two fully passing runs have
GDP RMSD 0.46–0.48 Å.

Numerics: every mixed-precision vs Reference bias-force check passed (relative ≤ 7e-6); no constraint/force limit was
exceeded; no driven-phase water outside the biased candidate list became a first-shell member.

## Conclusions
1. **Without shell control the canonical shell does not form** (B0, 0/2). The Mg keeps Thr35 and α-O1A with 3 waters.
2. **Edina's protein-only push is not enough** (P, 0/2). It removes Thr35 from Mg, but α-O1A stays bound and the
   fourth water never enters. Releasing Thr35 is necessary but not sufficient.
3. **Adding GDP terms to the protein push repairs the shell reproducibly** (PG): the canonical composition
   (β-O1B, Ser17, 4 waters) formed in 4/4 runs on all three starts and persisted for 1 ns after all bias was removed
   (local gate 0.96–1.00). On the full gate (GDP pose included) it persisted in 1/4.
4. **Direct shell-coordination control is less reliable** (EW, 1/4 by either gate). Its failures are Thr35 staying
   or returning and only 3 waters entering, despite the water target of 4.
5. The decisive step is breaking the α-phosphate (O1A) contact while Thr35 is released; the fourth water then enters
   spontaneously and the shell is stable without bias.

## Limits (state in the manuscript)
- Small n: 1–2 seeds per arm/start. This is a pilot; frequencies such as 4/4 and 1/4 are not rate estimates.
- 1 ns bias-off persistence only; the background backbone restraints of the original model are retained.
- PG was added as an exploratory arm after a 12-ps P smoke test (addendum 1). The GDP-pose criterion partly reflects
  how GDP was placed in the reference template, so the local-gate result is the more defensible shell claim.
- Scope was reduced for run time (addenda 2–3): B0/E/W full set and P on other starts were not run.
- EW_learned_0_s2 was interrupted by a computer restart and finished from its last full frame with a new thermostat
  seed (`resume_off.py`); its driven-phase bias energies are not recoverable.
- Not claimed: natural mechanism, rates, equilibrium populations, or transfer beyond this restrained model.
