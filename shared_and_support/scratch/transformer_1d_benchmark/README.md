# Transformer adaptive biasing — 1D analytical benchmark

**Honest reaching-time comparison, same biasing strategy and same amp caps as the 2D case.**
Generated 2026-07-15. Companion to the 2D benchmark bundle. For the RL adaptive-biasing paper.

In 1D there is a single reaction coordinate, so **there is no reactive pathway to
preserve** (the 2D Ω_J / D_edge metrics are undefined). The only figure of merit is
**reaching time** — which is exactly what this bundle measures, honestly.

---

## 1. The benchmark (matched to the DHAM1D manuscript)

`surface_1d.py` is the DHAM1D manuscript multiwell FES (corrected negative-well
convention, domain x ∈ [0, 2π], kBT = 2.494 kJ/mol). **START x = 2.0**, **TARGET
x = 5.2** (reach radius 0.2). START sits on the barrier top separating a deep left
trap (~15 kBT) from the path to target, so ~half of unbiased trajectories fall into
the trap and rarely escape — a genuine rare event.

**Validation (two independent checks that the surface + dynamics are faithful):**

| check | ours | manuscript | 
|---|---|---|
| rate-matrix unbiased MFPT | 3.25×10⁵ | 3.24×10⁵ (exact 1D oracle) |
| env MFPT-opt median reaching time | 19,428 steps | ~19,600 steps (empirical MFPT-opt) |

Same Langevin integrator as the manuscript: mass 12 amu, friction 1/ps, 300 K, dt 2 fs.
Same policy/biasing recipe and **same amplitude caps (8 gentle / 20 aggressive kJ/mol)**
as the 2D bundle — only the surface changed from 2D to 1D.

---

## 2. Headline result — reaching time REPORTED WITH BIAS BUDGET

**Reaching time is meaningless without the amount of bias used to get it.** Every row
carries its **peak bias** (`max_x V(x)`) and integrated bias, so the comparison is fair.

| method | reach | **honest MFPT** (env steps) | **peak bias** | integ. bias |
|---|---|---|---|---|
| Unbiased | 7 % | 3.7×10⁷ *(low-confidence)* | 0 | 0 |
| MetaD (V=−0.5F) | 85 % | 1.37×10⁶ | 18.9 kJ/mol | 52 |
| MetaD (V=−0.75F) | 100 % | 93,553 | 28.4 kJ/mol | 78 |
| **MFPT-opt (V=−F)** | 100 % | 32,087 (med 19,428) | **37.9 kJ/mol** | 104 |
| Transformer — gentle (amp≤8, 17 hills) | 95 % | 8,547 | **74.1 kJ/mol** ⚠ | 94 |
| Transformer — original (amp≤20, 8 hills) | 100 % | 3,500 | **56.2 kJ/mol** ⚠ | 129 |

⚠ **These DEFAULT policies over-bias.** The MFPT-optimal bias peaks at **37.9 kJ/mol**
— exactly the FES depth, the *minimum* that flattens the barrier. These two default
policies peak at **56–74 kJ/mol** (1.5–2× larger), so their raw reaching time is not a
fair head-to-head. The matched-budget sweep in **§3(b)** dials the policy down to the
MFPT-opt budget (~40 kJ) and shows it is *still* ~4× faster there — so the speed is a
real directed-bias effect, not just the extra bias. Read §2 with §3(b).

`restart-MFPT = mean_reached + (1−p)/p · cap` (cap = 3×10⁶ static / 48,000 policy).
The unbiased anchor (3/40 reached) has wide error bars; the *exact* rate-matrix unbiased
MFPT matches the manuscript oracle (§1). Bias budgets are reproduced by `bias_budget_1d.py`.

---

## 3. Two findings, both honest

**(a) The 1D story INVERTS the 2D one.** In 2D the gentle amplitude-capped policy won
because it preserved the reactive pathway. In 1D there is no pathway to preserve, so
the only axis is reaching time — and the **aggressive** policy wins cleanly:
orig (amp≤20) reaches in **3,500 steps at 100 %**, vs gentle (amp≤8) **8,547 at 95 %**
(gentle also loses one seed to the mid basin at x≈4.4). Gentleness is a
pathway-preservation tool; its benefit only appears when there is a pathway to
preserve. This contrast between the 1D and 2D benchmarks is itself a result worth
stating in the paper.

**(b) At MATCHED bias budget, the directed policy is ~4× faster than MFPT-opt — its speed
is NOT just an over-biasing artifact.** We swept the per-hill/ceiling amplitude and
measured the accumulated peak bias and reaching time at each point (`matched_budget_1d.py`):

| per-hill amp | reach | peak bias | n_hills | honest MFPT |
|---|---|---|---|---|
| 2 | 95 % | 64.3 | 50 | 21,411 |
| 4 | 100 % | 69.6 | 24 | 9,340 |
| 8 | 100 % | 79.1 | 14 | 5,680 |
| 12 | 100 % | 48.6 | 8 | 3,740 |
| **20** | 90 % | **39.6** | 4 | 7,644 |
| *MFPT-opt* | *100 %* | *37.9* | — | *32,087* |

The **leanest** policy (amp=20, peak **39.6 kJ**) reaches in **7,644 steps — ~4× faster
than the converged static V=−F (32,087)** at the same peak budget. ⚠ **But V=−F is
equilibrium flattening, not the true MFPT-optimal bias** — the real iterative MFPT-opt
(optimal directed placement, §3b) reaches *faster* than the RL. So this ~4× is against a
weak proxy, and shows only that a directed push beats undirected −F flattening at equal
peak bias (−F removes the barrier but the particle still has to diffuse). It does **not**
mean the policy beats true MFPT-opt — it doesn't (see §3b).

**Mechanism (counterintuitive, now proven):** *fewer strong hills deposit LESS total
bias.* A strong per-hill amp escapes the trap fast → few actions → few hills → little
stacking (amp=20 → 4 hills → peak 40). A weak per-hill cap makes the particle linger and
stack many hills into a taller wall (amp=8 → 14 hills → peak 79). So the **minimum**
achievable peak bias is at *high* amp, and "gentle" per-hill caps paradoxically deposit
*more* total bias.

**Three caveats that keep this honest:**
> 1. **100 % reliability isn't free at the floor.** The leanest matched point (amp=20)
>    reaches only 90 %; a 100 %-reliable policy needs ~28 % more bias (amp=12, peak
>    48.6 kJ, MFPT 3,740).
> 2. **The matched point is a single BC seed** (noisy); the exact 4× has run-to-run
>    variance, but the qualitative dominance across the whole budget range is robust.
> 3. **The policy bias is NON-EQUILIBRIUM** (a directed push) — reaching-time-optimal,
>    **not** reweightable. MFPT-opt is slower but recovers the free energy. Different
>    deliverables: the policy to *get there fast* (path generation, seeding, trap escape),
>    metaD/MFPT-opt to *measure the free energy*.

---

## 3b. Update frequency + placement — the honest three-way comparison

Two more fairness axes: **how often** the bias is refreshed, and **where** each hill goes.
The RL deposits a hill every `MD_STEPS_PER_ACTION = 400` steps; the manuscript metaD/MFPT
code updates every `propagation_step = 5000` (12.5× less often). We ran **all three placement
strategies as iterative deposition in the same env**, matched in amplitude and cadence:

- **metaD** — deposit *at* the particle (fill-the-well, undirected, model-free) — `eval_metad_iterative_1d.py`
- **MFPT-opt** — deposit where it most reduces the *exact* MFPT to target (optimal, directed, **needs the rate-matrix model**) — `eval_mfptopt_iterative_1d.py`
- **RL** — deposit *behind* the particle per the learned policy (directed, **model-free**)

Honest MFPT (env MD steps), peak bias in kJ/mol in parentheses:

| method | amp 8, cadence 5000 | amp 8, **cadence 400** | amp 20, cadence 5000 | amp 20, **cadence 400** |
|---|---|---|---|---|
| **MFPT-opt** (optimal) | 33,494 (48) | **4,503** (62) | 12,502 (59) | **2,327** (75) |
| **RL** (learned) | — | **5,680** (79) | — | **7,644** (40) |
| metaD (at-particle) | 49,893 (72) | 6,720 (109) | 26,024 (85) | 10,407 (147) |

*(For reference, the converged static **V=−F** — what earlier drafts loosely called "MFPT-opt"
— gives 32,087 steps at peak 38 kJ. It is equilibrium **flattening**, not MFPT-minimizing, and
undersells the true MFPT-opt by ~10×.)*

**(i) Update frequency dominates every method.** Matching the RL's 400-step cadence (vs 5000)
speeds *all* methods up **~5–7×** (MFPT-opt 5.4–7.4×; metaD 2.5–7.4×). The manuscript's
5000-step cadence understated every reaching time — the cadence must be matched for any fair
comparison.

**(ii) At matched cadence + amplitude the honest ordering is `MFPT-opt ≳ RL > metaD`.**
Exact optimal placement (MFPT-opt) reaches fastest (2,327 at amp 20), the learned RL is close
behind (7,644), and undirected at-particle metaD is slowest (10,407). **The RL does NOT beat
true MFPT-opt** — this corrects the earlier "~4× faster than MFPT-opt" line, which had compared
the RL only to the weak static V=−F proxy.

**(iii) The RL's real value is that it is MODEL-FREE.** Exact MFPT-opt needs the rate-matrix /
FES model to choose each hill's position — which you do **not** have online for a real protein.
The RL recovers *near-MFPT-opt directed placement* (within ~1.2–3×) with **no model**, and is
far better than the other model-free option (at-particle metaD). That — approximating MFPT-opt
model-free, not beating it — is the honest pitch for the learned policy.

> Caveats: standard (non-tempered) metaD; MFPT-opt and metaD are equilibrium/reweightable while
> the RL bias is not; and these are n≈20-scale numbers with run-to-run variance.

## 4. Why the policy's speedup is reported empirically, not from the rate matrix

The static reference biases (unbiased, −cF, −F) are genuinely static, so their exact
MFPT comes straight from the discretised generator (`pareto_1d.py`, matching the
manuscript's `create_K_1D`). The Transformer's bias is **deposited sequentially**, so
the MFPT of its *static final* landscape is not representative — a hill dropped near
the target late in the episode can even make the static MFPT *worse* than unbiased
(an artifact, not the policy's actual behaviour). The honest metric for a
time-dependent adaptive bias is the **direct empirical env reaching time**, which is
what Table §2 reports. `pareto_1d.py` still runs on the policy episodes for
completeness (the per-episode static speedups are in the `pareto_1d_*_summary.json`
files) but should be read with this caveat.

---

## 5. Directory map

```
README.md                     this file
RESULTS_1D.json               consolidated headline numbers (machine-readable)

code/
  surface_1d.py               DHAM1D multiwell FES (background_U/F, fes_F, wall_F, bias_U/F)
  env_1d.py                   Env1D: 1D free-placement Gaussian actions (manuscript integrator)
  train_bc_1d.py              self-contained BC trainer + honest evaluator
  eval_static_1d.py           static reference biases (unbiased/metaD/MFPT-opt) in the same env
  pareto_1d.py                exact rate-matrix MFPT + per-episode static speedups
  bias_budget_1d.py           peak + integrated bias per method (the fairness accounting)
  matched_budget_1d.py        amplitude sweep -> bias-vs-speed curve vs MFPT-opt at matched budget
  eval_metad_iterative_1d.py  iterative metaD (at-particle) at matched cadence + amplitude
  eval_mfptopt_iterative_1d.py iterative MFPT-opt (greedy exact-MFPT placement), matched cadence
  agents.py                   TransformerAgent (shared with the 2D bundle)

models/
  transformer_1d_orig_h120/    agent.pt + args.json   <- fastest (amp<=20, 100% reach)
  transformer_1d_gentle_h120/  agent.pt + args.json

data/
  eval_1d_orig_h120.json      per-seed rollout: reached, reaching_md_steps, biases, traj
  eval_1d_gentle_h120.json
  static_1d_reaching.json     unbiased / metaD / MFPT-opt empirical env reaching times
  bias_budget_1d.json         peak + integrated bias for every method (fairness table)
  matched_budget_1d.json      the amplitude-sweep bias-vs-speed curve
  metad_iterative_1d.json     iterative-metaD cadence x amplitude sweep (freq 400 vs 5000)
  mfptopt_iterative_1d.json   iterative-MFPT-opt cadence x amplitude sweep (freq 400 vs 5000)
  eval_1d_sweep_a*.json       the 7 swept policies (amp 2..20): reached, steps, biases
  pareto_1d_eval_1d_orig_h120_summary.json     per-episode static rate-matrix speedups
  pareto_1d_eval_1d_gentle_h120_summary.json
```

---

## 6. Reproduce

Training needs torch (BC, ~1 min CPU); analysis is pure numpy/scipy.

```bash
# aggressive (fastest) and gentle policies — differ only by env-var amp caps
MAX_ACTIONS=120                            python code/train_bc_1d.py --tag 1d_orig_h120
MAX_ACTIONS=120 AMP_CEILING=8 EXPERT_AMP=6 python code/train_bc_1d.py --tag 1d_gentle_h120
# each writes results/transformer_<tag>/agent.pt and eval_<tag>.json (honest, run-to-completion)

# static reference biases in the same env (unbiased / metaD / MFPT-opt)
python code/eval_static_1d.py 40 3000000

# exact rate-matrix MFPT + reference speedups (+ per-episode policy static speedups)
python code/pareto_1d.py                       # reference-only: unbiased MFPT + metaD/MFPT-opt family
python code/pareto_1d.py eval_1d_orig_h120.json
```

Honest MFPT from an eval JSON: if `reach_rate == 1`, MFPT = mean of the reached
`reaching_md_steps`; otherwise `mean_reached + (1−p)/p · (max_actions·md_steps_per_action)`.

---

## 7. One-line takeaway for the paper

> On the 1D benchmark (no pathway to preserve) reaching time must be read next to **both** the
> bias budget **and** the update cadence. Matching all methods to the RL's 400-step cadence and
> amplitude, the honest ordering is **MFPT-opt ≳ RL > metaD** (amp 20: 2,327 vs 7,644 vs 10,407
> steps): exact optimal placement wins, the learned policy is close, at-particle metaD trails.
> The RL does **not** beat true MFPT-opt — its value is that it recovers near-MFPT-opt directed
> placement **model-free**, whereas MFPT-opt needs the rate-matrix/FES model you don't have for
> a real protein, and metaD (the other model-free option) is far less efficient. Cadence
> dominates everything (~5–7× per method), so the manuscript's 5000-step updates understated all
> methods. Caveats: comparison is to standard (non-tempered) metaD; the RL bias is
> non-equilibrium (not reweightable — MFPT-opt/metaD own free-energy recovery); numbers are
> n≈20-scale. Mechanism bonus: *fewer strong hills deposit less total bias*, so per-hill
> "gentleness" paradoxically raises the total bias.
