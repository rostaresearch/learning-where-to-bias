# T02 physical model and protocol verification

**Result:** the current local 100,027-atom model builds successfully. This is a source/topology/parameter reconstruction, not a historical runtime recovery or a dynamics validation. No simulation was launched.

## Verified local model

| Quantity | Verified value |
|---|---|
| Atoms / waters | 100027 / 30664 |
| Total charge | 0.000000 e |
| Pi | H2PO4, -1.000 e; explicit H: H2, H1 |
| Mg LJ | epsilon = -0.015 kcal/mol (CHARMM signed convention); Rmin/2 = 1.185 Å |
| Mg-specific NBFIX | None in the loaded parameter set |
| Water | OT/HT CHARMM water types; charges and LJ values exported; rigid water in this build |
| Distance constraints | 95928: 65264 X–H bonds plus 30664 water H–H distances |
| HMR | No mass change from input PSF in current short-run build |
| Short-run integration | Langevin, 300 K, 1 ps⁻¹, 2 fs; fixed 10.1-nm cubic box |
| Backbone restraints | 1398 atoms; 60 loop N/CA/C atoms excluded |
| Build runtime | OpenMM 8.6.1; historical runtime version unknown |

PME, 1.0-nm cutoff and 0.9-nm switching are passed explicitly. The actual force objects, currently resolved defaults, masses, constraints and ordered hashes of every parameter file are recorded in `model_specification.json` and `parameter_load_order.json`. The System XML includes background restraints and no Gaussian hills. It must not be used as an authenticated historical production checkpoint.

## Identity, connectivity and starting shell

The coordinate and topology atom names match at all indices after OpenMM normalization. Seven Pi residue labels are explicitly mapped from PDB H2PO to PSF H2PO4; no order remapping is silently performed. The full atom registry retains raw PSF names alongside OpenMM names.

Connectivity identifies O1B, O2B and O3B as terminal β-phosphate oxygen candidates. O3A is the PA–PB bridge; O5′ is the alpha ester bridge. Equal local type/charge does not make positions equivalent within the protein. Full chemical state assessment requires all these donors, not just the originally logged O2B/O3B.

The unminimized restart has Mg–P = 3.3213 Å, and 6 donors within 2.6 Å: PROA:17:SER:OG, PROA:35:THR:OG1, HETB:167:GDP:O2B, HETC:169:H2PO4:O2, WATA:1:TIP3:OH2, WATA:8:TIP3:OH2. This uses the explicit 101-Å box from current code because the restart CRYST1 contains zero edges. The environment subsequently minimizes; do not equate this snapshot with the minimized episode start.

## Protocols must stay distinct

| Protocol | Evidence | Status |
|---|---|
| Current base environment | 5000 requested steps/action, saved readout every 40 steps: 10 ps/action at 2 fs | Current source, not every historical call |
| Learned Figure 5 collector | CLI default 1000 steps/action and inherited readout stride; same policy with CV2 amplitude ablation | 2 ps/action under current imported defaults; exact runtime binding remains open |
| Current matched-depth expert continuation | Default 1000 steps/action, stride 50; release at 12.5 Å; 100-ps continuation, 2-ps logging | Short-run source defaults; per-run saved overrides must be retained |
| Selected 100-ns continuation | Manuscript reports 4-fs Langevin-middle with HMR to 4 Da | Production driver, exact HMR selection and runtime not recovered |

All source constants and CLI declarations are captured with line numbers in `source_protocols.json`. Values without a runtime record remain defaults. Current backbone coefficient is **100 kcal mol⁻¹ nm⁻² in U=kΔr²**, equivalent to K=836.8 kJ mol⁻¹ nm⁻² in U=½KΔr². Restrained N/CA/C atoms include the second protein segment; listed mobile loops are selected only in PROA. Gaussian-bias removal retains these restraints.

## Findings and actions

### T02-01 — Major
Location: `src/env_protein.py:PSF_FILE/TOPPAR`. Local Pi is H2PO4 with two H and charge -1 e; state this model explicitly; suitability still needs reference controls.

### T02-02 — Major
Location: `src/toppar/ and parameter_load_order.json`. Mg uses the resolved additive LJ type without Mg-specific NBFIX in the loaded set. This is a parameter inventory, not evidence of model validity or invalidity.

### T02-03 — Major
Location: `src/env_protein.py:_make_slot_force; src/env_protein_mgcv.py:_water_cn/_cv2`. Bias CustomBondForce is nonperiodic and readouts use raw displacements. Prospective T07/T08 must share periodic geometry and test boundary-crossing cases; quantify before alleging historical numerical error.

### T02-04 — Major
Location: `src/env_protein.py:reset and __init__`. Velocity initialization is seeded but the persistent Langevin integrator is not explicitly seeded/reset; same episode seed alone does not define the full stochastic stream.

### T02-05 — Moderate
Location: `src/env_protein.py:_propagate`. Nonmultiple step requests are truncated; requests below logging frequency, including zero, propagate one block. Supported manuscript cadence pairs divide exactly; prospective driver must enforce or fix this.

### T02-06 — Major
Location: `src/env_protein.py:_add_backbone_posres`. Restraint is k*displacement^2, without 1/2. State coefficient/units and retained atom selection; removal of Gaussian hills does not remove these restraints.

### T02-07 — Major
Location: `src/extend_unbiased.py and absent production_md.py`. Current short driver is 2-fs Langevin/no HMR; reported 100-ns run is 4-fs Langevin-middle/HMR. Exact long driver, HMR scope and runtime settings remain unverified.

### T02-08 — Major
Location: `src/traj_0.restart.pdb and env_protein.py:BOX_EDGE_NM`. Restart CRYST1 is zero; current code supplies 10.1-nm cubic box. This reconstructs current code, not documented original equilibration.

### T02-09 — Moderate
Location: `ligand_connectivity.csv`. O1B/O2B/O3B are terminal PB oxygen candidates with the same local type and charge; O3A bridges PA and PB. Gate design must avoid falsely treating O3B as the only eligible terminal beta oxygen.

## What is still required

1. Original structure accession, construct/mutations, chain mapping and preparation/equilibration commands. `protein_residues_and_restraints.csv` records actual residue identities and protonation atoms; it does not invent an accession, pH or experimental construct.
2. Original 100-ns trajectory and production driver, topology/runtime binding, HMR scope, precision and seeds. The new supporting-folder/archive-member search is recorded in `primary_input_search.json`; no matching files were found.
3. Canonical GDP reference preparation/calibration under this model before stronger forcing, as required by T07/T10. No force-field suitability conclusion follows from a successful System build.
4. Implement versioned shared periodic geometry, full donor classification and explicit RNG/logging, then force and reset tests (T07–T09). Preserve the historical environment for reproduction.

## Acceptance status

The recoverable local topology/parameter/short-source component of T02 is complete and executable. T02 remains **partial** because original preparation, long-production runtime and physical reference validation are not supplied. T03 remains endpoint-only. This report advances the prerequisites without asserting that all materials for MD are now available.

## Reproduce

From the project root:

```powershell
.\.venv_reproduce\Scripts\python.exe -m pip install -r reproducibility/requirements_model.txt
.\.venv_reproduce\Scripts\python.exe -B reproducibility/model_specification.py --run-id model_NEW
```

Use a new run ID. The script refuses to overwrite an existing run. See `validation.json`, `findings.csv`, `model_specification.json`, and `SHA256SUMS`.
