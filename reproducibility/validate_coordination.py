"""Freeze a T07 observation audit on the three recovered structures; no MD."""
import argparse
import copy
import json
from pathlib import Path
import re
import shutil
import sys
import time
import numpy as np
from common import ROOT,SCRATCH,sha,write_json,write_csv
sys.path.insert(0,str(ROOT/'src'))
from mg_coordination import registry_from_psf,measure_frame,radial_switch
from audit_structures import EXPECTED


def check_pdb_element(explicit,inferred,topology):
    """Explicit conflicting labels fail; absent labels use the bonded topology authority."""
    explicit=explicit.strip().upper();inferred=inferred.upper();topology=topology.upper()
    if explicit and explicit!=topology:raise ValueError('Explicit PDB element conflicts with PSF element')
    return not explicit and inferred!=topology


def load_frame(path,registry,box_override_A=None):
    from openmm import app,unit
    pdb=app.PDBFile(str(path));atoms=list(pdb.topology.atoms())
    if len(atoms)!=len(registry.atoms):raise ValueError('PDB/registry atom counts differ')
    raw=[line for line in path.read_text().splitlines() if line.startswith(('ATOM  ','HETATM'))]
    if len(raw)!=len(atoms):raise ValueError('Multiple models or alternate atoms need an explicit mapping')
    aliases=[];element_fallbacks=[]
    for i,(a,b) in enumerate(zip(registry.atoms,atoms)):
        if a['normalized_atom']!=b.name:
            raise ValueError(f'PDB atom-order mismatch at index {i}')
        if check_pdb_element(raw[i][76:78],b.element.symbol,a['element']):
            element_fallbacks.append({'index0':i,'inferred_PDB_element':b.element.symbol,'PSF_element':a['element']})
        if a['normalized_residue']!=b.residue.name:
            if (a['normalized_residue'],b.residue.name) not in {('H2PO4','H2PO'),('H2PO4','H2P')}:
                raise ValueError(f'PDB residue mismatch at {i}: {a["normalized_residue"]} / {b.residue.name}')
            aliases.append({'index0':i,'PSF_residue':a['normalized_residue'],'PDB_residue':b.residue.name})
    p=np.asarray(pdb.positions.value_in_unit(unit.angstrom))
    if box_override_A is None:
        box=pdb.topology.getPeriodicBoxVectors()
        if box is None:raise ValueError('PDB missing periodic box')
        b=np.asarray(box.value_in_unit(unit.angstrom))
    else:b=np.eye(3)*box_override_A
    return p,b,{'atom_names_and_residues_validated':True,'explicit_elements_checked':True,
        'element_authority':'PSF; absent PDB elements are not inferred from atom names',
        'missing_element_inference_corrections':element_fallbacks,'phosphate_residue_aliases':aliases,
        'identity_mapping':'Index-preserving coordinate export assumed after all-name/element/residue validation; PSF keys retained despite PDB residue renumbering. Identical-water permutations are not detectable from names alone.',
        'box_source':'PDB CRYST1' if box_override_A is None else 'Explicit current-source 101-A cube; restart CRYST1 is zero'}


def run(out):
    config_path=ROOT/'reproducibility/coordination_v1.json';config=json.loads(config_path.read_text())
    psf=ROOT/'src/step3_input.psf'
    frames=[('restart',ROOT/'src/traj_0.restart.pdb',101.),
            ('selected_endpoint',SCRATCH/'codex_ras_figures_20260826/endpoint_0.pdb',None),
            ('100ns_endpoint',SCRATCH/'codex_ras_figures_20260826/endpoint_0_100ns.pdb',None)]
    source_paths=[psf,config_path,ROOT/'src/mg_coordination.py',Path(__file__),ROOT/'reproducibility/test_coordination.py']+[p for _,p,_ in frames]
    before={p:sha(p) for p in source_paths}
    for _,p,_ in frames:
        if p.name in EXPECTED and before[p]!=EXPECTED[p.name]:raise ValueError('Endpoint hash no longer matches recovered audit')
    print('Build topology-aware observation registry',flush=True)
    registry=registry_from_psf(psf,config['selection'])
    write_csv(out/'donor_registry.csv',[{'index0':i,'atom_key':registry.keys[i],'group':g,'element':registry.atoms[i]['element'],
        'atom_type':registry.atoms[i]['atom_type'],'charge_e':registry.atoms[i]['charge_e']} for i,g in enumerate(registry.groups) if g is not None])
    results=[];summary=[];invariance=[];maps=[]
    expected={'restart':{'water':2,'ser17':1,'thr35':1,'gdp_beta_terminal':1,'pi':1},
              'selected_endpoint':{'water':3,'ser17':1,'thr35':1,'gdp_alpha_terminal':1},
              '100ns_endpoint':{'water':2,'ser17':1,'gdp_alpha_terminal':1,'gdp_beta_terminal':2}}
    rng=np.random.default_rng(20260925)
    for label,path,override in frames:
        print('Measure '+label,flush=True)
        p,b,mapping=load_frame(path,registry,override);maps.append({'structure':label,'source':path.relative_to(ROOT).as_posix(),**mapping})
        for cutoff in [2.4,2.5,2.6,2.8,3.0]:
            c=copy.deepcopy(config);c['donor_cutoff_A']=cutoff
            start=time.perf_counter();r=measure_frame(p,b,registry,c,registry.keys);elapsed=time.perf_counter()-start
            if r['total_hard_donors']!=6:raise AssertionError('Recovered snapshot total changed')
            if {g:n for g,n in r['hard_donor_counts'].items() if n}!=expected[label]:raise AssertionError('Recovered donor identities changed')
            results.append({'structure':label,'source_sha256':before[path],**r})
            summary.append({'structure':label,'cutoff_A':cutoff,'MgP_A':r['MgP_A'],
                'total_hard_donors':r['total_hard_donors'],**r['hard_donor_counts'],
                'water_smooth_CN':r['smooth_coordination']['water'],
                'octahedral_angle_RMS_deg':r['octahedral_angle_diagnostic']['rms_angle_deviation_deg'],
                'candidate_composition_match':r['candidate_composition_match'],'canonical_product_gate':'unavailable; not calibrated',
                'single_call_wall_seconds':elapsed})
            if cutoff==2.6:
                shifted=p+rng.integers(-3,4,size=p.shape)@b+np.array([17.1,-22.8,4.3])
                rr=measure_frame(shifted,b,registry,c,registry.keys)
                delta=max(abs(r['smooth_coordination'][g]-rr['smooth_coordination'][g]) for g in r['smooth_coordination'])
                angle_delta=abs(r['octahedral_angle_diagnostic']['rms_angle_deviation_deg']-rr['octahedral_angle_diagnostic']['rms_angle_deviation_deg'])
                if r['hard_donor_counts']!=rr['hard_donor_counts'] or delta>1e-9 or angle_delta>1e-6:raise AssertionError('PBC invariance failed')
                water=[i for i,g in enumerate(registry.groups) if g=='water']
                raw_distance=np.linalg.norm(p[water]-p[registry.mg_index],axis=1)
                legacy_cn=float(radial_switch(raw_distance,2.6,16)[0].sum())
                invariance.append({'structure':label,'counts_identical_after_independent_wrapping':True,
                    'max_smooth_CN_difference':delta,'angle_RMS_difference_deg':angle_delta,
                    'current_snapshot_direct_distance_CN':legacy_cn,'periodic_CN':r['smooth_coordination']['water'],
                    'scope':'Snapshot comparison only; not a correction of unrecorded historical coordinates'})
    write_json(out/'snapshot_measurements.json',results);write_csv(out/'cutoff_summary.csv',summary)
    write_json(out/'mapping_validation.json',maps);write_json(out/'periodic_invariance.json',invariance)
    write_json(out/'registry_summary.json',{'fingerprint':registry.fingerprint,'n_atoms':len(registry.atoms),
        'n_candidate_donors':sum(g is not None for g in registry.groups),'PSF_sha256':before[psf],
        'beta_terminal_keys':[registry.keys[i] for i,g in enumerate(registry.groups) if g=='gdp_beta_terminal']})
    write_csv(out/'input_hashes.csv',[{'path':p.relative_to(ROOT).as_posix(),'sha256':v} for p,v in before.items()])
    changed=[p.relative_to(ROOT).as_posix() for p,v in before.items() if sha(p)!=v]
    if changed:raise ValueError('Inputs changed during audit: '+repr(changed))
    write_json(out/'validation.json',{'status':'passed','n_snapshot_cutoff_combinations':len(results),
        'expected_donor_compositions_reproduced':True,'periodic_wrapping_invariance':'passed',
        'changed_sources':changed,'new_MD':False,'T07_status':'measurement component implemented; canonical gate/reference/force integration incomplete'})
    report=['# T07 shared periodic geometry and donor measurements','',
       'The versioned observation module reproduces the known donor compositions at all five cutoffs for the restart and both hash-verified endpoints. Independent atom wrapping and a common translation leave counts, smooth CNs and angular diagnostics unchanged within the recorded numerical tolerances. No MD or changes to the historical environment were performed.','',
       '| Structure | Waters | Terminal β | Terminal α | Ser17 | Thr35 | Pi donors | Total | Angular RMS deviation (degrees) |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['cutoff_A']==2.6:report.append(f"| {r['structure']} | {r['water']} | {r['gdp_beta_terminal']} | {r['gdp_alpha_terminal']} | {r['ser17']} | {r['thr35']} | {r['pi']} | {r['total_hard_donors']} | {r['octahedral_angle_RMS_deg']:.3f} |")
    report+=['','The angle score compares six donor vectors with the best assignment of three trans and twelve cis angles; it is rotation/identity independent. A low score does not establish the intended ligand chemistry. None of these structures meets the candidate composition rule. The complete canonical-product gate is `null` in every result because reference-calibrated geometry, Mg location, GDP pose and protein checks remain unavailable.','',
       '## Delivered','',
       '- `src/mg_coordination.py`: explicit Å units, row-vector cells, exact bounded closest-image search for skew cells, registry/connectivity classification, hard counts, smooth CN and radial derivative, geometry diagnostic, read-only OpenMM State adapter.',
       '- `reproducibility/coordination_v1.json`: versioned diagnostic thresholds and topology selectors. Cutoff tolerance is 1e-10 Å for numerical roundoff; it is not chemical uncertainty or reference calibration.',
       '- Full candidate-donor registry; per-snapshot donor identities, distances, counts, smooth values and geometry; 2.4/2.5/2.6/2.8/3.0-Å sensitivity; source/config hashes and mapping checks.',
       '- Named unit tests cover skew cells against an independent exhaustive search, atom reorder, wrapping, β identity exchange, empty/single shells, competing donors, ideal/distorted geometry, switch derivatives and coordination-number counterexamples.','',
       '## Scope and next dependency','',
       'This is the T07 **measurement component**, not a validated MD controller. The OpenMM State adapter uses the same array measurement code and has a unit-conversion test, but it has not been integrated into a running environment. Forces and derivatives of complete bias energies remain T08 work. Full pose/alignment/reference calibration and final termination criteria remain open. Persistence cannot be inferred from single structures.','',
       'Snapshot names/residue labels are checked against the PSF after OpenMM normalization. Missing PDB element fields use the PSF element, not atom-name inference: in the restart, OpenMM infers the 102 POT atoms as P, although the PSF correctly assigns K. These corrections are logged. Explicit conflicting element fields are rejected. This is a PDB-reader metadata issue, not proof of incorrect ions in the simulation, which uses PSF topology. PSF keys are retained through PDB residue renumbering; the coordinate export is assumed to preserve atom order. Identical-water permutations cannot be detected from names alone. This does not affect shell counts, but water-residence claims would need a validated trajectory identity mapping.','',
       'Use `reproducibility/validate_coordination.py --run-id NEW_ID` with the analysis environment and `requirements_model.txt`. Existing run IDs are rejected. Read `validation.json`, `cutoff_summary.csv`, `snapshot_measurements.json`, `periodic_invariance.json`, and `SHA256SUMS`.']
    (out/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run-id',required=True);a=ap.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',a.run_id):raise SystemExit('Use a simple run ID')
    out=ROOT/'reproducibility/runs'/a.run_id
    if out.exists():raise SystemExit('Refusing to overwrite '+str(out))
    out.mkdir(parents=True)
    for p in [Path(__file__),ROOT/'src/mg_coordination.py',ROOT/'reproducibility/coordination_v1.json',ROOT/'reproducibility/test_coordination.py',ROOT/'reproducibility/common.py',ROOT/'reproducibility/audit_structures.py']:
        shutil.copy2(p,out/p.name)
    try:run(out)
    except Exception as e:
        import traceback
        write_json(out/'FAILURE.json',{'error':str(e),'traceback':traceback.format_exc()});raise
    (out/'SHA256SUMS').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file()),encoding='utf-8')
    print('PASS '+str(out),flush=True)


if __name__=='__main__':main()
