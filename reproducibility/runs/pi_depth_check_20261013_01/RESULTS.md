# Pi release-depth check — results (13 Oct 2026)

Protocol in `run_check.py`. Two successful learned-policy episodes that lost Pi after bias removal were restarted from
their end-of-episode coordinates (first shell formed, Mg–P ≈ 10.4 Å, all hills off). A half-harmonic wall on Mg–P moved
Pi to the target in 60 ps and held it 40 ps; then every bias was removed for 500 ps (frames every 2 ps, calibrated gate).
"hold" is the control: wall kept at the starting distance for the same 100 ps.

| Episode | Target | Mg–P at end of push (Å) | Mg–P after release: median / last 100 ps / minimum (Å) | First below 7.4 Å | First shell canonical | Local gate | Full gate |
|---|---|---|---|---|---|---|---|
| BC s5005 | hold (10.4 Å) | 10.4 | 7.6 / 7.4 / 6.8 | 102 ps | 1.00 | 0.67 | 0.49 |
| BC s5005 | 13 Å | 13.7 | 11.8 / 11.2 / 9.9 | never | 1.00 | 1.00 | 0.91 |
| BC s5005 | 15 Å | 15.2 | 15.4 / 15.1 / 14.6 | never | 1.00 | 1.00 | 0.84 |
| DAgger s5000 | hold (10.3 Å) | 10.2 | 7.0 / 6.8 / 6.2 | 22 ps | 1.00 | 0.05 | 0.05 |
| DAgger s5000 | 13 Å | 13.0 | 11.9 / 11.8 / 10.7 | never | 1.00 | 1.00 | 0.98 |
| DAgger s5000 | 15 Å | 14.9 | 11.4 / 11.3 / 10.5 | never | 1.00 | 1.00 | 0.99 |

For comparison, the original bias-off continuations of the same episodes (1 ns): Mg–P median 5.2 Å (BC s5005) and
5.6 Å (DAgger s5000), local gate 0.03 in both.

## Reading
- Distance, not settling time, decides: both controls lost Pi again (below 7.4 Å after 22 and 102 ps), all four runs
  pushed to 13 or 15 Å kept Pi out for 500 ps with the local gate at 1.00.
- The first shell (one β-O, Ser17, four waters, no Thr35) was canonical in every frame of every run, during the push
  and after release. Moving Pi farther did not disturb it.
- In three of the four pushed runs Pi relaxed to 11–12 Å and stayed there; in one (BC s5005, 15 Å) it stayed at 15 Å.
  Around 10 Å Pi is therefore still on the inward slope; about 11.5 Å looks like a resting position.
- The full gate (adds Mg position and GDP pose) passed 84–99% of frames in the pushed runs, against 2–3% originally.

## Limits
Two episodes, one run per condition, 500 ps of release (the original test was 1 ns). The push used a wall on Mg–P, not
the policy's hills, and only Pi was biased. This shows what a deeper release does to these two end states; it is not
an evaluation of a policy trained with a deeper target.
