# T08: prospective bias-force primitives and numerical validation

`src/mg_bias_forces.py` is an opt-in successor component. The legacy environment, checkpoints, datasets and manuscript are unchanged. No physical intervention is selected merely because these force primitives are numerically correct. The strengths/targets in `test_bias_forces.py` are test fixtures, not recommended production settings.

## Units and energy definitions

Public distance parameters use Å, while OpenMM evaluates distances in nm. Hill amplitudes enter in kcal/mol and are multiplied by 4.184. Widths and centres are divided by 10. Coordination numbers are dimensionless. Reported forces use kJ mol⁻¹ nm⁻¹; finite-difference steps use nm. Misinterpreting an Å derivative as an nm derivative creates a factor-of-ten error.

### Periodic Gaussian distance hills

For each hill, `U(r) = A exp[−(r−μ)²/(2σ²)]`, with all three quantities converted to OpenMM units. The radial force on the partner away from Mg is `A(r−μ)/σ² exp[−(r−μ)²/(2σ²)]`; Mg receives the opposite reaction. A repulsive hill behind the current distance therefore pushes outward. Its maximum radial-force magnitude is `A exp(−1/2)/σ`.

Families are explicitly named `pi` and `fixed_O3B`. The latter targets one atom identity and is not an identity-flexible β restraint. Capacity is fixed when constructing the System. Exhaustion raises an error instead of overwriting an old hill. A zero-amplitude action consumes no slot.

Every requested hill is checked against an explicit per-hill radial-force limit using the formula above; an excessive request is rejected, not clipped. Multiple hills and other terms can still exceed that bound in combination. A newly allocated nonzero hill starts with **activation fraction zero** by default. `set_hill_fraction` updates a chosen slot from zero to one using a driver-sampled schedule. Static finite-difference tests explicitly request fraction one; this is not evidence of a production deposition schedule.

### Smooth coordination energies

Each coordination variable sums `s(r)=1/[1+(r/r0)^n]` over its configured atoms, using periodic distances. The available groups are water oxygens, eligible terminal β oxygens, α/bridging GDP oxygens, Ser17 and Thr35. Every candidate water is included; nearest-water identity switching is avoided. The α term groups terminal α, PA–PB bridge and alpha ester bridge atoms; it does **not** directly exclude every other GDP donor. All donors remain visible to the T07 measurements.

For `x=C−Ctarget`, the restraint uses a pseudo-Huber energy:

`U(C)=k δ² [sqrt(1+(x/δ)²)−1] = k x²/[sqrt(1+(x/δ)²)+1]`.

The second expression is used to avoid small-x cancellation. `dU/dC = k x/sqrt(1+(x/δ)²)`, so its magnitude is bounded by `kδ`. Configuration specifies k and the slope cap; δ is their ratio. Near the target, the energy approaches `½k x²`. The full chain rule produces forces on every affected atom and on Mg.

This is a **CV-energy slope bound**, not a bound on the total Cartesian force on Mg: Mg receives the sum of all donor reactions. Terms can oppose or reinforce one another. No nonconservative clipping of force vectors is applied. The prospective runner must separately monitor total and per-term forces and stop when a prespecified limit is exceeded.

The diagnostic fixture uses a broader water switch (`r0=3.5 Å`, n=6) and narrow ligand switches (`r0=2.6 Å`, n=16). The first-shell validator remains the separate T07 hard-count measurement. The water energy attracts or repels according to its instantaneous broad CN relative to its target; a target value of four does not mean four first-shell waters. Recruitment thresholds and weights require reference calibration. No term constrains total donor count to six or prescribes a five-coordinate pathway.

### Temporary Pi lower wall

Let `x=max(0, rwall−r)` in nm. The wall uses the same pseudo-Huber form with length-valued δ. It pushes Pi outward only below its operational lower boundary; the radial force magnitude is bounded by `kδ` in kJ mol⁻¹ nm⁻¹. Energy and force are continuous at the boundary, but the second derivative need not be. This diagnostic wall is a separate intervention and must be removed along with the other temporary forces.

The numerical fixture uses an 8-Å wall for testing. This does not select the 12–13-Å separation protocol discussed in the experimental plan, nor does it match the Pi-distance distribution between arms.

## Scheduling and removal

All coordination and wall scales start at zero. The schedule helper uses `λ=λ0+(λ1−λ0)(3u²−2u³)` for clipped `u=(t−t0)/T`; its derivative is zero at both endpoints. A driver must evaluate this schedule at a declared cadence. A helper function alone does not imply a ramp was applied during a historical simulation.

Parameters outside the validated numerical domain, nonfinite values, invalid widths/scales, occupied force groups and duplicate parameter namespaces are rejected. The force bundle uses a dedicated force group so added energy and force can be checked separately from the background Hamiltonian. Background comparisons include every pre-existing force group, including a separately assigned reciprocal-space group. The reconstructed CHARMM System uses groups 0–6 (mask 127); selecting only group 0 gives an invalid additivity comparison. A regression test places a background restraint in group 3.

`remove_all` sets the common master scale and every coordination/wall scale to zero, zeroes all installed hill amplitudes in the live Context, clears the hill records and resets capacity counters. `resume_empty` re-enables only an empty zero-scale bundle. Tests verify zero added energy/force even after that re-enable, preventing a master switch from merely hiding residual hills. These operations cover every term installed by this bundle; the future protocol runner must also register and remove any separately added guardrails. Common background restraints are retained and documented.

## Periodic scope and derivative limits

Every distance/CN force explicitly enables periodic boundary conditions. This force version accepts only a fixed axis-aligned orthorhombic cell, matching the current 101-Å cubic model. The T07 observation code supports general skew cells, but numerical force parity for those cells is not inferred from observation support. Skewed or changed boxes are rejected by the checked control operations.

All periodic radial CVs have image-branch boundaries. Smooth switching in r is not a proof of global differentiability at a nearest-image tie. The tests cover the supported box, independent atom wrapping, switch regions and actual recovered configurations; they do not establish general triclinic force continuity. A future runner must use the checked API and fixed-box protocol rather than directly changing Context parameters/box vectors behind it.

## Validation design and limits

- Independent NumPy energies use T07 geometry and the declared unit conversions.
- Central differences of OpenMM energy verify analytic forces, including reaction forces on Mg, with a 1e-5-nm displacement. The acceptance bound is `2e-5 + 1e-5 |Ffd|` kJ mol⁻¹ nm⁻¹.
- Actual-structure tests include Mg, Pi phosphorus, α/β/bridging GDP atoms, Ser17, Thr35 and nearby water oxygens. All 30,664 water oxygens remain included in the force CV during these calculations.
- Independent atom wrapping plus a common translation must preserve added energy/forces; the force CVs must agree with the NumPy switch calculation on the same coordinates.
- Synthetic checks cover known force signs, β identity exchange, wall-boundary continuity, capacity exhaustion, real zero actions, schedules, removal, and short fixed-Hamiltonian integration.
- A full-system test uses the previously reconstructed 100,027-atom System. The supplied restart is projected onto its distance constraints with added terms off; no minimization is performed in the completed protocol. It runs 20×2 fs with weak diagnostic terms and 20×2 fs after removal. It tests finite states and energy/force additivity/removal at fixed coordinates. It does not claim minimization convergence, release, canonical-shell formation, equilibrium behavior, or long-term stability.

The force ceiling of 100 kJ mol⁻¹ nm⁻¹ used in snapshot/smoke diagnostics is a numerical test bound, not a validated physical safety threshold. Reference-platform tests do not validate CPU/GPU production integration or guarantee bitwise reproducibility on another runtime.

### CPU diagnostic and retained failed attempts

The corrected, non-integrating [CPU probe](runs/cpu_additivity_corrected_20260925.json), using all background groups, did not meet the same strict absolute 1e-6 additivity threshold: energy error was 4.88e-4 kJ/mol and maximum force error 2.69e-3 kJ mol⁻¹ nm⁻¹. Two repeated background force evaluations at unchanged coordinates differed by up to 2.56e-3 kJ mol⁻¹ nm⁻¹. The observed discrepancy is therefore comparable to repeat-evaluation variation; these measurements alone do not diagnose an error in the added force expression. No CPU production tolerance has been accepted and no CPU integration validation is claimed. Platform-specific reproducibility and numerical acceptance must be established before production use.

The much larger discrepancies in earlier attempts used an incomplete background mask and are superseded, as explained in the [diagnostic correction](runs/CPU_ADDITIVITY_CORRECTION.md). The first full-system attempt was interrupted during minimization, before integration. Failed and interrupted records are retained; only a run with a completed `validation.json` reporting `passed` is a completed validation.

## Remaining work

T09 must integrate per-step/decision scheduling, complete term inventory, force monitoring, logging, reset, independent thermostat/velocity RNG policy and all-attempt accounting. T07 reference calibration and T10 reference/model controls remain prerequisites for physical intervention comparisons and retraining. Correct forces cannot repair an unjustified physical target or establish that the Mg parameter model reproduces the desired chemistry.
