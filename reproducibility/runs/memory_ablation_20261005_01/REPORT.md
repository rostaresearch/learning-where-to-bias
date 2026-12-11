# T14 memory ablation (2-D analytical benchmark) — result

Design: prespecified in `memory_ablation.py` (5 Oct 2026). Seeds reduced from 20 to 12 for run time (decision taken
after 72 runs; see `../shell_repair_pilot_20261005_01/PLAN.md` addendum 3). One extra run (markov/mlp seed 12) is kept
on disk and excluded. Full numbers: `analysis.json` (`analyze_memory.py`; paired by seed, bootstrap 95% CI, 10,000 resamples).

| Expert | Arch | Success (mean, 95% CI) | Amplitude RMSE |
|---|---|---|---|
| markov | tf_full | 0.821 (0.789–0.853) | 0.003 |
| markov | tf_masked | 0.853 (0.836–0.868) | 0.002 |
| markov | mlp | 0.800 (0.768–0.836) | 0.002 |
| escalate | tf_full | 0.796 (0.764–0.826) | **0.116** |
| escalate | tf_masked | 0.828 | 0.335 |
| escalate | mlp | 0.853 (0.831–0.875) | 0.337 |

Paired differences (tf_full − tf_masked): escalate success −0.033 (−0.071 to +0.001), amplitude RMSE −0.220
(−0.228 to −0.211); markov success −0.032 (−0.063 to −0.001). Interaction (does history help more when the expert
needs history?) on success: −0.001 (−0.056 to +0.047).

## Conclusion
- The Transformer does use episode history: only the full-history model reproduces the history-dependent expert's
  amplitudes (RMSE 0.12 vs 0.34 for the same network with history masked, and for the MLP).
- Using history does not improve the task outcome. Success is not higher with history on either expert, and the
  interaction is centred on zero. On this benchmark, success depends on hill placement from the current position,
  which a memoryless policy already learns.
- For the manuscript: do not claim that Transformer memory is what makes the agent succeed. Supported claim: the
  architecture can represent history-dependent policies (imitation), but on the analytical benchmark memory is not
  needed for success and full history slightly lowers it.
