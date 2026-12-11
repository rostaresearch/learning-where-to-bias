# T07: shared Mg-coordination observation schema, version 1

Implementation: `src/mg_coordination.py`. Configuration: `reproducibility/coordination_v1.json`. This module measures structure; it does not add forces, change rewards, terminate episodes or alter the historical simulation environment.

## Coordinates, identities and units

`measure_frame(positions_A, cell_A, registry, config, coordinate_keys)` accepts finite N×3 coordinates in Å and a 3×3 cell matrix whose **rows** are the lattice vectors in Å. Coordinate keys are `(segment, residue ID, residue name, atom name)` tuples in the actual coordinate-array order. All keys must be unique and match the full registry; coordinates are reordered explicitly by those identities. Missing atoms, duplicated keys and incompatible array sizes are errors.

`registry_from_psf` uses explicit PSF connectivity, types and charges. OpenMM's PSF topology supplies elements; atom-name guesses do not supply elements. The full input PSF hash is recorded by the audit. The registry has an order-independent identity/connectivity/chemistry fingerprint, and the results also record the analysis-configuration hash.

`measure_openmm_state` converts positions and cell vectors from OpenMM quantities to Å and then calls the same `measure_frame` function. The caller must supply verified keys in the State's atom order. The adapter has a unit-conversion test; integration with a running simulation and its logger remains future work. A raw OpenMM State does not itself establish atom identities.

The validation runner accepts the known phosphate residue-name exports H2PO4→H2PO and H2PO4→H2P, recording them explicitly. It checks atom names and explicit element fields and assumes index-preserving PDB output. Identical-water permutations cannot be detected solely from names; this is insufficient to claim water residence times. The restart lacks element fields: OpenMM infers `POT` as P for 102 atoms, whereas PSF gives K. The runner uses the PSF element and records these corrections. A conflicting **explicit** PDB element is rejected. This does not imply the simulation used phosphorus parameters for potassium, since the simulation builds from PSF topology.

## Periodic geometry

For a row-vector displacement d and lattice matrix B, fractional coordinates are f=dB⁻¹. For orthogonal lattice vectors, rounding f to its nearest integer gives the nearest periodic image. Fractional rounding alone can be wrong for a skewed cell.

The general implementation starts with the rounded image, of length R, and explicitly considers every integer translation m that could improve it. If σmin is the smallest singular value of B, then `||(f−m)B|| ≤ R` implies `||f−m|| ≤ R/σmin`. After initial rounding, `|f_i| ≤ 1/2`, so the search cube with integer radius `ceil(1/2 + R/σmin)` contains every possible improvement. The implementation uses the maximum initial R for the input batch and tests all candidates in that cube. It rejects searches exceeding 15,625 candidates instead of silently using an approximation.

Cells must be finite, right handed, nonsingular and sufficiently conditioned. Hard donor cutoffs must be smaller than half the minimum spacing between opposing cell faces, ensuring the local shell is unambiguous under the chosen nearest-image convention. Smooth CN sums contain one nearest-image contribution per atom, not an infinite periodic-replica sum.

Image ties are resolved deterministically by search order. The nearest-image vector is nondifferentiable on image boundaries; no claim of globally smooth periodic forces follows from this observation routine. T08 must validate actual bias energies and forces separately. The orthogonality test uses an absolute Gram-matrix tolerance scaled by 1e-12 of its largest diagonal entry.

## Donor groups

All O, N and S atoms are screened as **candidate close donors**. This is an inclusive geometric screen, not an electronic bonding calculation. Noncanonical or chemically unexpected close atoms must remain visible.

| Field | Definition |
|---|---|
| `water` | Water-residue oxygen, using explicitly configured water residue names |
| `gdp_beta_terminal` | GDP oxygen with PB as its only heavy bonded neighbour and no bonded H |
| `gdp_alpha_terminal` | GDP oxygen with PA as its only heavy bonded neighbour and no bonded H |
| `gdp_alpha_beta_bridge` | GDP oxygen bonded to both PA and PB |
| `gdp_alpha_ester_bridge` | Other GDP oxygen bonded to PA |
| `gdp_other` | All remaining candidate GDP donors, including sugar/base atoms and protonated phosphate oxygens excluded from terminal candidates |
| `ser17`, `thr35` | Exact configured protein oxygen identities |
| `pi` | All candidate donors in the selected free-phosphate residue |
| `unexpected` | Every remaining O/N/S candidate; never omitted from total coordination |

The selectors bind Mg, Pi P, GDP, Ser17 and Thr35 to this topology. A different construct/reference requires a separately verified mapping. Current GDP O1B/O2B/O3B are terminal β candidates; O3A is a PA–PB bridge. Membership can exchange between eligible β identities. Identical local atom types/charges do not imply identical protein environments.

## Hard counts versus smooth coordination

The diagnostic primary cutoff is 2.6 Å, with sensitivity at 2.4, 2.5, 2.8 and 3.0 Å. These are explicit analysis choices, **not newly calibrated chemical boundaries**. Hard membership is `distance ≤ cutoff + 1e-10 Å`; the tiny tolerance handles floating-point subtraction at the boundary and is not scientific uncertainty. The runtime rejects a configured boundary tolerance larger than 1e-6 Å.

For each group, the smooth count is

`C = Σ_i s(r_i),   s(r)=1/[1+(r/r0)^n]`, with default `r0=2.6 Å`, `n=16`.

The exported radial derivative is `ds/dr = −n s(1−s)/r` for r>0, with its limiting value 0 at r=0. Its units are Å⁻¹. The switch implementation uses logarithms to avoid power overflow. An atom overlapping Mg is rejected by the frame scorer, although the isolated switch function has a defined zero-distance limit. This derivative is not a tested force from a complete bias potential.

Two donors at r0 each contribute 0.5, so a β smooth sum near one can mean **two** first-shell contacts. Conversely, a broad water switch can produce a value near four when **zero** waters satisfy the 2.6-Å hard criterion. Both counterexamples are tested. `total_hard_donors` is the sum of integer counts across all groups; it is never copied from water CN.

Individual candidate identities, distances, switch weights and derivatives are exported within 5 Å. Counts and smooth group sums use the complete candidate registry, not only the exported neighbourhood.

## Composition rule and unavailable product gate

`candidate_composition_match` requires all of the following at the same frame:

- Mg–Pi phosphorus separation ≥7.4 Å, with the stated numerical tolerance, and no first-shell Pi donors;
- exactly one terminal β donor and no other GDP donor;
- Ser17 present and Thr35 absent;
- exactly four first-shell water oxygens and no unexpected candidate donors.

This is an operational **composition diagnostic** at a stated cutoff. It does not test the full physical reference state. `canonical_product_gate` is always `null`, with status `unavailable_reference_calibration_required`. Do not convert this null to false/true in a stopping rule. This version rejects a configuration whose calibration label is changed to “validated”; changing a label cannot supply missing reference evidence.

The module explicitly lists missing reference checks: aligned Mg position, GDP pose, protein structure and calibrated geometry tolerances. It also records `persistence_assessed=false` and `historical_gate_recomputed=false`. Neither a static frame nor the new composition rule establishes bias-off stability, equilibrium occupancy or the original policy's stopping event.

## Angular diagnostic

For exactly six close donors, unit Mg-to-donor vectors provide 15 pair angles. The algorithm evaluates every partition into three disjoint trans pairs and selects the assignment minimizing the RMS deviation from three 180° and twelve 90° angles. It exports the RMS, maximum deviation, angles and trans-pair donor ordinals. For other donor counts the result is unavailable.

This rotation- and identity-independent octahedral diagnostic measures angular shape only. Distances and ligand identities remain separate. A near-octahedral shell of the wrong ligands is still noncanonical. No success tolerance is assigned without a physical reference.

## Validation and next work

Run the pure/synthetic checks and the recovered-structure audit from the project root:

```powershell
.\.venv_reproduce\Scripts\python.exe -B -m unittest discover -s reproducibility -p 'test_*.py'
.\.venv_reproduce\Scripts\python.exe -B reproducibility/validate_coordination.py --run-id coordination_NEW
```

Use `requirements_model.txt` for the environment. New output directories are required. Tests check skew images against independent exhaustive enumeration; global translation and independent wrapping; zero/one/multiple donors; atom and registry reordering; equivalent β identity exchange; α/bridging/unexpected donors; hard/smooth counterexamples; ideal/distorted octahedral shapes; numerical switch derivatives; explicit unit conversion; and missing-versus-conflicting element metadata.

T07's observation component is implemented. Remaining T07 work is reference calibration and integration of the final state criteria. T08 must supply and validate any bias forces; T09 must integrate complete logging and controlled reset/RNG behavior. The historical environments, checkpoints, results and manuscript remain unchanged.
