# Transformer adaptive biasing — 2D analytical benchmark

**Honest reaching time + pathway faithfulness, vs the MFPT-optimal method and metadynamics.**
Generated 2026-07-15. For the RL adaptive-biasing paper.

---

## ⚠ CORRECTIONS (2026-07-17) — several headline claims below do NOT hold up

Arash independently audited this bundle (figures + p-values + architecture probes) and
found errors in the original analysis. **His audited version is authoritative** — use it
for the paper, not §2–§7 below:
`shared_and_support/scratch/transformer_2d_benchmark/`
(see its `figures/README.md`). The corrections, several verified here:

| original claim (§2–§7) | status | corrected |
|---|---|---|
| gentle **~2× faster** than orig | **wrong (horizon artifact)** | ~**1.29×** at like-for-like restart; ratio runs 1.11×→2.77× with T_max |
| Ω_J gap **0.48 vs 0.31** | **survivorship bug** (`transformer_pareto_2d.py:67` filters `if reached`) | counting all seeds: **0.477 vs 0.342**, gap 0.135 (still significant, p=0.005) |
| model **speedup** numbers | **confounded** | Pearson(log S, reaching time) = +0.45, p=0.046 — *wrong sign*; slow episodes deposit more hills → higher static-landscape speedup. Do not quote the speedups. |
| "gentle **amp 6**" policy | **training bug** | deposits **amp 7.99** (pinned at ceiling 8); `EXPERT_AMP=6` never runs at `--iters 0`. Bug-fixed amp-6 policy: 19/20, 20,042±1,602, Ω_J 0.469. |
| Transformer **reaches faster** (architecture) | **BC error, not architecture** | hand rule at ceiling 20 beats every learned policy (9,140, 20/20); V2/MLP tie the expert on speed (p=0.93/0.85) |

**What SURVIVES as a real result:** at *matched bias budget* the Transformer preserves the
reactive route better than a memoryless MLP — OLS `Ω_J ~ Σamp + is_transformer` gives
`is_transformer = +0.086, t=3.10, **p=0.0025**`. The architecture's contribution is *route
fidelity*, not speed. (Also honest: the shell/pathway references are oracle constructions
that need F exactly; the Transformer is not.)

---

This bundle contains the code, the two trained policies, and the JSON data behind
the 2D-benchmark table. Everything is reproducible from the code + eval JSONs alone
(the eval JSONs record every deposited Gaussian, so the Pareto analysis does not even
need the model weights).

---

## 1. What the benchmark is

A particle on the `surface.py` 9-well 2D free-energy surface must get from
**START (5.0, 4.0)** to **TARGET (1.1, 1.4)** (reach radius 0.3). Each policy
"action" deposits one Gaussian bias hill `(x0, y0, amp, sigma)`; the particle then
runs **400 Langevin MD steps** (dt = 2 fs, T = 300 K, kBT = 2.494 kJ/mol) under the
*accumulated* bias landscape. The horizon is **120 actions = 48 000 MD steps** —
set deliberately long so a policy runs to completion and the reaching time is **not
truncated / survivorship-biased** at a short horizon.

The policy is a **Transformer** (Decision-Transformer-style per-modality tokens,
pre-LayerNorm, state-dependent log-std) trained by **behaviour cloning** of a simple
hand expert (place a Gaussian just behind the particle, pointing away from target).

---

## 2. Headline results (the honest table)

| method | reach rate | **honest reaching time** (MD steps) | **Ω_J** (route, ↑) | D_edge (↓) | ρ_committor (↑) |
|---|---|---|---|---|---|
| Unbiased | ~0 % | ≥ 5×10⁷ | 1.0 | 0 | 1.0 |
| MetaD (converged, c=0.5) | — | — | 0.80 | 0.35 | 0.97 |
| **MFPT-optimal (our method)** | — | — | **0.67** | **0.35** | — |
| Transformer — original (amp≤20) | **80 %** | **23 050** (restart-MFPT) | 0.31 ± 0.16 | 0.62 | 0.81 |
| **Transformer — gentle (amp≤8)** | **100 %** | **12 640 ± 836** | **0.48 ± 0.12** | 0.56 | 0.85 |

`Ω_J` = reactive-current overlap with the unbiased route (1 = identical path).
`D_edge` = current-weighted edge-rate distortion (0 = FES untouched).
`ρ_committor` = Spearman correlation of the biased vs unbiased committor.
All three come from the discretised rate matrix `K` (N=40 grid) built from the same
FES — identical machinery to `pareto_distortion_2d.py` in the DHAM2D manuscript code,
so the numbers are directly comparable to the MFPT-optimal and metaD entries.

**Reaching time is the DIRECT env-rollout measurement in MD steps** (not a model
estimate) and is the honest apples-to-apples "how long to reach" metric.

---

## 3. The honest-MFPT point (why the numbers changed)

An earlier version reported the gentle policy's **median 7 200 MD steps** — but at a
short horizon it only reached **35 %** of the time. Reporting the median reaching time
of the lucky third is **survivorship bias**: it hides the 65 % that never arrive.

The fix, applied here:

1. **Run to completion** (horizon 120), so policies are not censored early.
2. **Count every seed.** When a policy reaches 100 % (gentle), the MFPT is just the
   mean over all seeds — no censoring needed: **12 640 ± 836 MD steps**.
3. When a policy does *not* reach 100 % (orig, 80 %), report a **restart-MFPT**
   `t_reached + (1−p)/p · T_max` that honestly charges for the failed restarts:
   **23 050 MD steps** (4 of 20 seeds wandered to d≈7–8.6 and never recovered).

Measured this way, the conclusion **reverses**: the gentle / amplitude-capped policy
is better on **every** axis — 100 % vs 80 % reliable, ~2× faster honestly, and more
pathway-faithful (Ω_J 0.48 vs 0.31). Building in pathway preservation did **not** cost
speed; honestly measured it improved speed, reliability and faithfulness together.

---

## 4. Where the Transformer sits vs the MFPT-optimal method

The gentle Transformer **reaches fast** and its bias landscape yields a large
model-estimated speedup, but it is **still less route-faithful than the MFPT-optimal
bias** (Ω_J 0.48 vs 0.67): it deposits many hills over the whole path, which
cumulatively deforms the FES more than a single optimal minimal bias. The hard
amplitude cap (amp≤8) narrowed the gap (0.31 → 0.48) but did not close it.

**Proposed next step (in the code, not yet run):** replace the *hard* cap with a
*learned* bias-economy — PPO fine-tuning with the `BIAS_ECONOMY` reward term
(`env.py`, penalises integrated deposited bias energy `amp·2π·σ²`). This should let
the policy learn *where* minimal bias suffices and approach MFPT-opt-level Ω_J while
keeping the speed and 100 % reliability.

---

## 5. Directory map

```
README_2D_BENCHMARK.md      this file
RESULTS.json                consolidated headline numbers (machine-readable)

code/
  surface.py                9-well 2D FES, START/TARGET, background & bias forces
  env.py                    Env2D: free-placement Gaussian actions + reward
                            (AMP_CEILING, BIAS_ECONOMY, MAX_ACTIONS via env vars)
  agents.py                 MLPAgent, TransformerAgent, TransformerAgentV2
  train.py                  BC pretrain + demo collection + action scaling helpers
  train_dagger.py           BC / DAgger trainer (iters=0 -> BC-only)
  eval_transformer_2d.py    greedy rollout -> eval JSON (records every deposited hill)
  transformer_pareto_2d.py  Ω_J / D_edge / ρ_committor / speedup for a policy's biases
  metad_pareto_2d.py        same metrics for the converged-metaD family V=-c·F
  pareto_distortion_2d.py   the metric library (from the DHAM2D manuscript code)
  test_agent_v2.py          unit test for the V2 architecture (causality etc.)

models/
  transformer_gentle_h120/  agent.pt (446 KB) + args.json   <- RECOMMENDED policy
  transformer_orig_h120/     agent.pt + args.json

data/
  eval_gentle_h120.json     per-seed rollout: reached, reaching_md_steps, biases, traj
  eval_orig_h120.json
  pareto_gentle_h120_summary.json   per-episode Ω_J/D_edge/ρ + summary
  pareto_orig_h120_summary.json
  metad_pareto_2d_summary.json
  logs/                     human-readable .out logs of the three analyses
```

---

## 6. Reproduce

Pure numpy/scipy/torch — no GPU needed (each policy trains in ~1 min on CPU).

```bash
# 1. train the gentle (recommended) policy — BC only, long honest horizon
MAX_ACTIONS=120 AMP_CEILING=8 EXPERT_AMP=6 \
  python code/train_dagger.py --agent transformer --iters 0 \
  --seed-demos 60 --seed-bc-epochs 80 --eval-episodes 20 --tag gentle_h120

# (original aggressive policy: drop AMP_CEILING/EXPERT_AMP -> defaults 20 / 12)
MAX_ACTIONS=120 python code/train_dagger.py --agent transformer --iters 0 \
  --seed-demos 60 --seed-bc-epochs 80 --eval-episodes 20 --tag orig_h120

# 2. greedy eval at the same honest horizon -> eval JSON (records the biases)
MAX_ACTIONS=120 AMP_CEILING=8 python code/eval_transformer_2d.py \
  --checkpoint models/transformer_gentle_h120/agent.pt --n-seeds 20 --out eval_gentle_h120.json

# 3. pathway faithfulness on the deposited biases (needs only the eval JSON)
python code/transformer_pareto_2d.py eval_gentle_h120.json

# 4. metaD reference family
python code/metad_pareto_2d.py
```

Honest MFPT from an eval JSON: if `reach_rate == 1`, MFPT = mean of
`reaching_md_steps` over all seeds; otherwise use the restart estimator in §3.

---

## 7. One-line takeaway for the paper

> ⚠ **SUPERSEDED — see the CORRECTIONS block at the top.** The corrected takeaway:
> on the 2D benchmark the Transformer's *speed* matches a plain hand-expert clone (the
> apparent advantage was BC error), but at **matched bias budget it preserves the reactive
> route better than a memoryless MLP** (Ω_J +0.086, p=0.0025) — route fidelity is the real,
> architecture-specific contribution. The originally-claimed "2× faster" (really ~1.3×,
> horizon-dependent) and the Ω_J gap 0.48 vs 0.31 (survivorship-inflated; 0.477 vs 0.342
> counting all seeds) should not be used.
>
> ~~Original (do not use): a behaviour-cloned Transformer with a capped bias amplitude
> reaches in 12,640 ± 836 MD steps at 100% reliability while preserving the reactive route
> better than the uncapped policy (Ω_J 0.48 vs 0.31)...~~
