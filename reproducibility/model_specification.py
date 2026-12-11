"""T02: inspect and serialize the current physical model; never create a Context or run MD.

Current source evidence is kept separate from historical runtime claims. Outputs are
immutable per run, and hashes are checked again after the build.
"""
import argparse
import ast
from collections import Counter, defaultdict
import importlib.util
import inspect
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import numpy as np
from common import ROOT, sha, write_json, write_csv, minimum_image


def raw_psf(path):
    lines=Path(path).read_text().splitlines()
    start=next(i for i,s in enumerate(lines) if '!NATOM' in s)
    n=int(lines[start].split()[0]);atoms=[]
    for i,line in enumerate(lines[start+1:start+1+n]):
        v=line.split()
        if int(v[0])!=i+1:raise ValueError('Nonsequential PSF numbering')
        atoms.append(dict(index0=i,segment=v[1],resid=v[2],residue=v[3],atom=v[4],
                          atom_type=v[5],charge_e=float(v[6]),mass_Da=float(v[7])))
    start=next(i for i,s in enumerate(lines) if '!NBOND' in s)
    n_bonds=int(lines[start].split()[0]);values=[]
    for line in lines[start+1:]:
        if len(values)>=2*n_bonds:break
        values.extend(int(s)-1 for s in line.split())
    if len(values)!=2*n_bonds:raise ValueError('Invalid PSF bond section')
    adjacent=[set() for _ in atoms]
    for i,j in zip(values[::2],values[1::2]):
        if i==j or min(i,j)<0 or max(i,j)>=len(atoms):raise ValueError('Invalid bond')
        adjacent[i].add(j);adjacent[j].add(i)
    return atoms,adjacent


def phosphate_roles(atoms,adjacent):
    """Derive terminal versus bridging O from explicit topology, not O1/O2/O3 labels alone."""
    roles={}
    for a in atoms:
        if a['residue']!='GDP' or not a['atom'].startswith('O'):continue
        neighbors=[atoms[j] for j in adjacent[a['index0']]]
        heavy=[b for b in neighbors if b['mass_Da']>2]
        names={b['atom'] for b in heavy}
        if names=={'PB'}:role='terminal_beta_candidate'
        elif 'PA' in names and 'PB' in names:role='alpha_beta_bridge'
        elif names=={'PA'}:role='terminal_alpha'
        elif 'PA' in names:role='alpha_ester_bridge'
        else:role='other_GDP_oxygen'
        roles[a['index0']]=role
    return roles


def source_record(path):
    text=path.read_text(encoding='utf-8-sig');tree=ast.parse(text);constants=[];arguments=[]
    for node in tree.body:
        if isinstance(node,ast.Assign):
            names=[n.id for t in node.targets for n in ast.walk(t) if isinstance(n,ast.Name)]
            if any(n.isupper() for n in names):constants.append({'line':node.lineno,'expression':ast.get_source_segment(text,node)})
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument':
            arguments.append({'line':node.lineno,'expression':ast.get_source_segment(text,node)})
    return {'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),'constants':constants,'CLI_arguments':arguments}


def legacy_propagated_steps(steps,frequency):
    """Exact arithmetic in the archived _propagate, for reporting its edge-case defect."""
    return max(1,steps//frequency)*frequency


def atom_label(a):return f"{a['segment']}:{a['resid']}:{a['residue']}:{a['atom']}"


def run(out):
    import openmm
    from openmm import app,unit
    sources=[ROOT/'src'/n for n in ['env_protein.py','env_protein_mgcv.py','extend_unbiased.py','extend_ras_unbiased_sw.py','collect_release_features.py']]
    sources += [ROOT/'shared_and_support/scratch/ras_pathway_conservation/pathway_collect.py']
    top=ROOT/'src/toppar.str'
    params_paths=[top.parent/s.split('!')[0].strip() for s in top.read_text().splitlines() if s.split('!')[0].strip()]
    inputs=sources+[top,ROOT/'src/step3_input.psf',ROOT/'src/traj_0.restart.pdb',ROOT/'src/step3_input.pdb']+params_paths
    # Search active supporting records and inspect tar member names without extracting them.
    candidates=[];archive_records=[]
    for folder in ['shared_and_support','comments_and_reviews']:
        for p in (ROOT/folder).rglob('*'):
            if not p.is_file():continue
            if p.suffix.lower() in {'.dcd','.xtc','.trr'} or p.name=='production_md.py':candidates.append(p.relative_to(ROOT).as_posix())
            if p.name.endswith(('.tar.gz','.tgz','.tar')):
                with tarfile.open(p,'r:*') as archive:
                    names=[m.name for m in archive.getmembers() if m.isfile()]
                archive_records.append({'path':p.relative_to(ROOT).as_posix(),'n_members':len(names),
                    'matching_primary_files':[n for n in names if n.endswith(('.dcd','.xtc','.trr','production_md.py'))]})
                inputs.append(p)
    inputs=list(dict.fromkeys(inputs));before={p:sha(p) for p in inputs}
    write_json(out/'source_protocols.json',[source_record(p) for p in sources])
    write_json(out/'primary_input_search.json',{'supporting_folders':candidates,'archive_members':archive_records,
                  'scope':'Exact trajectory suffixes and production_md.py name; not proof that remotely stored or renamed artifacts do not exist.'})
    # Import declarations/helpers only; do NOT instantiate ProteinEnv.
    expected_root=ROOT/'src';old=os.environ.get('PROTEIN_INPUT_ROOT')
    os.environ['PROTEIN_INPUT_ROOT']=str(expected_root)
    try:
        spec=importlib.util.spec_from_file_location('audited_env_declarations',sources[0])
        env=importlib.util.module_from_spec(spec);spec.loader.exec_module(env)
    finally:
        if old is None:os.environ.pop('PROTEIN_INPUT_ROOT',None)
        else:os.environ['PROTEIN_INPUT_ROOT']=old
    print('Load topology, coordinates and ordered parameters',flush=True)
    atoms,adjacent=raw_psf(env.PSF_FILE);roles=phosphate_roles(atoms,adjacent)
    psf=app.CharmmPsfFile(env.PSF_FILE);pdb=app.PDBFile(env.PDB_FILE);params=env._read_params(env.TOPPAR)
    parsed=list(psf.topology.atoms());coords_atoms=list(pdb.topology.atoms())
    if len(parsed)!=len(atoms) or len(coords_atoms)!=len(atoms):raise ValueError('Coordinate/topology atom count mismatch')
    aliases=[]
    for i,(a,b) in enumerate(zip(parsed,coords_atoms)):
        if a.name!=b.name:raise ValueError(f'Atom order/name mismatch at {i}: {a.name}/{b.name}')
        if a.residue.name!=b.residue.name:
            if (a.residue.name,b.residue.name)!=('H2PO4','H2PO'):raise ValueError(f'Unknown residue alias at {i}')
            aliases.append({'index0':i,'PSF_residue':a.residue.name,'PDB_residue':b.residue.name})
    raw_positions=np.asarray(pdb.positions.value_in_unit(unit.nanometer))
    shift=env.BOX_EDGE_NM/2-raw_positions.mean(axis=0)
    shifted=unit.Quantity(raw_positions+shift,unit.nanometer)
    psf.setBox(*([env.BOX_EDGE_NM*unit.nanometer]*3))
    print('Build current PME/HBonds System (no Context, minimization or dynamics)',flush=True)
    system=psf.createSystem(params,nonbondedMethod=app.PME,nonbondedCutoff=env.NONBONDED_CUTOFF,
                            switchDistance=env.SWITCH_DISTANCE,constraints=app.HBonds)
    loops=env._resolve_loop_atom_indices(psf,pdb)
    restraint,n_restraints=env._add_backbone_posres(system,psf,
        type('Reference',(),{'positions':shifted})(),env.BACKBONE_K,loops|{env.ATOM1_INDEX,env.ATOM2_INDEX})
    restrained={int(restraint.getParticleParameters(i)[0]) for i in range(restraint.getNumParticles())}
    protein_rows=[];groups=defaultdict(list);residues=defaultdict(list)
    for i,a in enumerate(atoms):
        a.update(element=parsed[i].element.symbol if parsed[i].element else None,
                 OpenMM_atom_name=parsed[i].name,role=roles.get(i,''),backbone_restrained=i in restrained)
        groups[(a['segment'],a['residue'])].append(a)
        residues[(a['segment'],a['resid'],a['residue'])].append(a)
    write_csv(out/'atom_registry.csv',atoms)
    composition=[]
    for (segment,resname),group in sorted(groups.items()):
        composition.append({'segment':segment,'residue':resname,'n_residues':len({a['resid'] for a in group}),
                            'n_atoms':len(group),'charge_e':sum(a['charge_e'] for a in group),
                            'mass_Da':sum(a['mass_Da'] for a in group)})
    write_csv(out/'composition.csv',composition)
    for (seg,resid,rn),group in residues.items():
        if seg.startswith('PRO'):
            protein_rows.append({'segment':seg,'resid':resid,'residue':rn,'charge_e':sum(a['charge_e'] for a in group),
                'atom_names':[a['atom'] for a in group], 'restrained_backbone_atoms':[a['atom'] for a in group if a['backbone_restrained']]})
    write_csv(out/'protein_residues_and_restraints.csv',protein_rows)
    ligands=[]
    for a in atoms:
        if a['residue'] in {'GDP','H2PO4','MG'}:
            ligands.append({**a,'bonded_index0':sorted(adjacent[a['index0']]),
                'bonded_atoms':[atom_label(atoms[j]) for j in sorted(adjacent[a['index0']])]})
    write_csv(out/'ligand_connectivity.csv',ligands)
    relevant_types=sorted({a['atom_type'] for a in atoms if a['residue'] in {'GDP','H2PO4','MG'} or a['atom_type'] in {'OT','HT','OH1'}})
    lj=[]
    for t in relevant_types:
        p=params.atom_types_str[t]
        lj.append({'atom_type':t,'CHARMM_epsilon_kcal_mol':p.epsilon,'CHARMM_Rmin_half_A':p.rmin,
             'epsilon14_kcal_mol':p.epsilon_14,'Rmin_half14_A':p.rmin_14,'nbfix_by_partner':p.nbfix})
    write_csv(out/'resolved_LJ_types.csv',lj)
    write_json(out/'parameter_load_order.json',[{'order':i,'path':p.relative_to(ROOT).as_posix(),'sha256':before[p]} for i,p in enumerate(params_paths)])
    signature=inspect.signature(psf.createSystem)
    defaults={k:str(v.default) for k,v in signature.parameters.items() if v.default is not inspect.Parameter.empty}
    integrator=openmm.LangevinIntegrator(env.T_KELVIN*unit.kelvin,env.FRIC,env.STEPSIZE)
    slot=env.ProteinEnv._make_slot_force(env.ATOM1_INDEX,env.ATOM2_INDEX,2)
    force_rows=[]
    for i,f in enumerate(system.getForces()):
        row={'index':i,'class':type(f).__name__,'uses_PBC':f.usesPeriodicBoundaryConditions()}
        for getter in ['getEnergyFunction','getNonbondedMethod','getCutoffDistance','getSwitchingDistance','getUseSwitchingFunction','getEwaldErrorTolerance','getUseDispersionCorrection','getUseLongRangeCorrection','getNumParticles','getNumExceptions']:
            if hasattr(f,getter):row[getter[3:]]=str(getattr(f,getter)())
        force_rows.append(row)
    mass_delta=max(abs(system.getParticleMass(i).value_in_unit(unit.dalton)-a['mass_Da']) for i,a in enumerate(atoms))
    if mass_delta>1e-6:raise ValueError('Unexpected particle mass changes')
    bonds=set(tuple(sorted((i,j))) for i,js in enumerate(adjacent) for j in js)
    hg_bonds={p for p in bonds if any(atoms[i]['element']=='H' for i in p)}
    hh_pairs={p for p in hg_bonds if all(atoms[i]['element']=='H' for i in p)}
    xh_bonds=hg_bonds-hh_pairs
    if len(hh_pairs)!=len([a for a in atoms if a['atom_type']=='OT']):
        raise ValueError('Unexpected water H-H topology-pair count')
    constraint_pairs={tuple(sorted((int(system.getConstraintParameters(i)[0]),int(system.getConstraintParameters(i)[1])))) for i in range(system.getNumConstraints())}
    if not hg_bonds<=constraint_pairs:raise ValueError('Some H-bond constraints are missing')
    eligible=[a for a in atoms if a['role']=='terminal_beta_candidate']
    if {a['atom'] for a in eligible}!={'O1B','O2B','O3B'}:raise ValueError('Unexpected terminal beta connectivity')
    pi=[a for a in atoms if a['residue']=='H2PO4'];waters=[a for a in atoms if a['element']=='O' and a['residue'] in {'TIP3','HOH','WAT'}]
    # Input snapshot audit uses the explicitly declared box, because restart CRYST1 is zero.
    mg=env.ATOM1_INDEX;positions_A=raw_positions*10
    disp=minimum_image(positions_A-positions_A[mg],np.ones(3)*env.BOX_EDGE_NM*10)
    distances=np.linalg.norm(disp,axis=1)
    donor_rows=[{**a,'distance_A':float(distances[a['index0']])} for a in atoms if a['element'] in {'O','N','S'} and distances[a['index0']]<=5]
    write_csv(out/'restart_donors_within_5A.csv',donor_rows)
    close=[a for a in donor_rows if a['distance_A']<=2.6]
    data={'scope':'Current local model rebuilt with installed OpenMM; not recovered historical runtime, equilibrium validation, or production rerun.',
       'openmm_version':openmm.__version__,'python':sys.version,'input_root_override_for_this_audit':str(expected_root),
       'caller_PROTEIN_INPUT_ROOT':old,'n_atoms':len(atoms),'n_PSF_NBOND_entries':len(bonds),
       'n_OpenMM_topology_bonds':len(psf.bond_list),'n_waters':len(waters),
       'net_charge_e':sum(a['charge_e'] for a in atoms),'Pi_charge_e':sum(a['charge_e'] for a in pi),
       'Pi_hydrogens':[a['atom'] for a in pi if a['element']=='H'],
       'Pi_protonated_oxygen_atoms':[atom_label(atoms[j]) for a in pi if a['element']=='H' for j in adjacent[a['index0']]],
       'terminal_beta_candidates':[{k:a[k] for k in ['index0','atom','atom_type','charge_e']} for a in eligible],
       'beta_equivalence_scope':'Same terminal-PB topology, type and charge; no assumption of geometric equivalence in the protein environment.',
       'Mg_LJ':next(r for r in lj if r['atom_type']=='MG'),
       'Mg_NBFIX_entries':[{ 'pair':k,'values':v} for k,v in params.nbfix_types.items() if 'MG' in k],
       'PDB_PSF_aliases':aliases,'createSystem_defaults_in_current_OpenMM':defaults,
       'n_constraints':system.getNumConstraints(),'all_H_involving_PSF_pairs_constrained':hg_bonds<=constraint_pairs,
       'n_XH_bonds':len(xh_bonds),'n_water_HH_pairs':len(hh_pairs),
       'constraint_note':'CHARMM water H-H entries in PSF NBOND encode water geometry; they are not covalent H-H bonds. X-H plus water H-H constraints counted separately.',
       'mass_max_difference_from_PSF_Da':mass_delta,
       'n_backbone_restraints':n_restraints,'n_loop_backbone_atoms_freed':len(loops),
       'freed_loop_residues':sorted({atoms[i]['resid'] for i in loops},key=int),
       'restraint_energy':'U = k |r-r0|^2; k=418.4 kJ mol^-1 nm^-2; conventional 1/2 K form has K=836.8 kJ mol^-1 nm^-2.',
       'temperature_K':env.T_KELVIN,'friction_per_ps':env.FRIC.value_in_unit(unit.picosecond**-1),
       'step_ps':env.STEPSIZE.value_in_unit(unit.picosecond),'box_edges_nm':[env.BOX_EDGE_NM]*3,
       'initial_coordinate_shift_nm':shift.tolist(),'ensemble_implementation':'Fixed box, no barostat in constructed System',
       'integrator_constraint_tolerance':integrator.getConstraintTolerance(),'integrator_default_RNG_seed':integrator.getRandomNumberSeed(),
       'legacy_custom_bond_uses_PBC':slot.usesPeriodicBoundaryConditions(),
       'legacy_custom_restraint_uses_PBC':restraint.usesPeriodicBoundaryConditions(),
       'forces':force_rows,'restart_MgP_A':float(distances[env.ATOM2_INDEX]),
       'restart_donors_2p6A':[atom_label(a) for a in close],
       'restart_water_donors_2p6A':sum(a['residue'] in {'TIP3','HOH','WAT'} for a in close),
       'legacy_step_edge_cases':[{'requested':n,'frequency':f,'actual':legacy_propagated_steps(n,f)} for n,f in [(1000,40),(5000,40),(1001,40),(20,40),(0,40)]],
       'not_performed':['Context creation','energy minimization','force/dynamics stability tests','MD','canonical GDP reference preparation','historical 100-ns rebuild']}
    write_json(out/'model_specification.json',data)
    (out/'current_base_system.xml').write_text(openmm.XmlSerializer.serialize(system),encoding='utf-8')
    (out/'current_integrator.xml').write_text(openmm.XmlSerializer.serialize(integrator),encoding='utf-8')
    # Explicit technical findings are actionable, but do not mutate legacy behavior.
    findings=[
      ('T02-01','Major','src/env_protein.py:PSF_FILE/TOPPAR','Local Pi is H2PO4 with two H and charge -1 e; state this model explicitly; suitability still needs reference controls.'),
      ('T02-02','Major','src/toppar/ and parameter_load_order.json','Mg uses the resolved additive LJ type without Mg-specific NBFIX in the loaded set. This is a parameter inventory, not evidence of model validity or invalidity.'),
      ('T02-03','Major','src/env_protein.py:_make_slot_force; src/env_protein_mgcv.py:_water_cn/_cv2','Bias CustomBondForce is nonperiodic and readouts use raw displacements. Prospective T07/T08 must share periodic geometry and test boundary-crossing cases; quantify before alleging historical numerical error.'),
      ('T02-04','Major','src/env_protein.py:reset and __init__','Velocity initialization is seeded but the persistent Langevin integrator is not explicitly seeded/reset; same episode seed alone does not define the full stochastic stream.'),
      ('T02-05','Moderate','src/env_protein.py:_propagate','Nonmultiple step requests are truncated; requests below logging frequency, including zero, propagate one block. Supported manuscript cadence pairs divide exactly; prospective driver must enforce or fix this.'),
      ('T02-06','Major','src/env_protein.py:_add_backbone_posres','Restraint is k*displacement^2, without 1/2. State coefficient/units and retained atom selection; removal of Gaussian hills does not remove these restraints.'),
      ('T02-07','Major','src/extend_unbiased.py and absent production_md.py','Current short driver is 2-fs Langevin/no HMR; reported 100-ns run is 4-fs Langevin-middle/HMR. Exact long driver, HMR scope and runtime settings remain unverified.'),
      ('T02-08','Major','src/traj_0.restart.pdb and env_protein.py:BOX_EDGE_NM','Restart CRYST1 is zero; current code supplies 10.1-nm cubic box. This reconstructs current code, not documented original equilibration.'),
      ('T02-09','Moderate','ligand_connectivity.csv','O1B/O2B/O3B are terminal PB oxygen candidates with the same local type and charge; O3A bridges PA and PB. Gate design must avoid falsely treating O3B as the only eligible terminal beta oxygen.')]
    write_csv(out/'findings.csv',[dict(id=i,severity=s,location=l,finding=f) for i,s,l,f in findings])
    write_csv(out/'input_hashes.csv',[{'path':p.relative_to(ROOT).as_posix(),'sha256':v} for p,v in before.items()])
    changes=[p.relative_to(ROOT).as_posix() for p,v in before.items() if sha(p)!=v]
    write_json(out/'validation.json',{'system_build':'passed','input_files_rehashed':len(before),'changed_sources':changes,
       'coordinate_atom_order':'all names match after OpenMM normalization; seven explicitly recorded phosphate residue aliases',
       'mass_and_Hbond_constraints':'passed','terminal_beta_connectivity':'passed',
       'historical_runtime_verified':False,'T02_complete':False,'MD_launched':False})
    if changes:raise ValueError('Input changed during audit')
    write_report(out,data,findings,archive_records,candidates)
    return data


def write_report(out,d,findings,archives,candidates):
    lines=['# T02 physical model and protocol verification','',
        '**Result:** the current local 100,027-atom model builds successfully. This is a source/topology/parameter reconstruction, not a historical runtime recovery or a dynamics validation. No simulation was launched.','',
        '## Verified local model','', '| Quantity | Verified value |','|---|---|',
        f"| Atoms / waters | {d['n_atoms']} / {d['n_waters']} |",
        f"| Total charge | {d['net_charge_e']:.6f} e |",
        f"| Pi | H2PO4, {d['Pi_charge_e']:.3f} e; explicit H: {', '.join(d['Pi_hydrogens'])} |",
        f"| Mg LJ | epsilon = {d['Mg_LJ']['CHARMM_epsilon_kcal_mol']} kcal/mol (CHARMM signed convention); Rmin/2 = {d['Mg_LJ']['CHARMM_Rmin_half_A']} Å |",
        '| Mg-specific NBFIX | None in the loaded parameter set |',
        '| Water | OT/HT CHARMM water types; charges and LJ values exported; rigid water in this build |',
        f"| Distance constraints | {d['n_constraints']}: {d['n_XH_bonds']} X–H bonds plus {d['n_water_HH_pairs']} water H–H distances |",
        '| HMR | No mass change from input PSF in current short-run build |',
        '| Short-run integration | Langevin, 300 K, 1 ps⁻¹, 2 fs; fixed 10.1-nm cubic box |',
        f"| Backbone restraints | {d['n_backbone_restraints']} atoms; {d['n_loop_backbone_atoms_freed']} loop N/CA/C atoms excluded |",
        f"| Build runtime | OpenMM {d['openmm_version']}; historical runtime version unknown |",'',
        'PME, 1.0-nm cutoff and 0.9-nm switching are passed explicitly. The actual force objects, currently resolved defaults, masses, constraints and ordered hashes of every parameter file are recorded in `model_specification.json` and `parameter_load_order.json`. The System XML includes background restraints and no Gaussian hills. It must not be used as an authenticated historical production checkpoint.','',
        '## Identity, connectivity and starting shell','',
        'The coordinate and topology atom names match at all indices after OpenMM normalization. Seven Pi residue labels are explicitly mapped from PDB H2PO to PSF H2PO4; no order remapping is silently performed. The full atom registry retains raw PSF names alongside OpenMM names.', '',
        'Connectivity identifies O1B, O2B and O3B as terminal β-phosphate oxygen candidates. O3A is the PA–PB bridge; O5′ is the alpha ester bridge. Equal local type/charge does not make positions equivalent within the protein. Full chemical state assessment requires all these donors, not just the originally logged O2B/O3B.', '',
        f"The unminimized restart has Mg–P = {d['restart_MgP_A']:.4f} Å, and {len(d['restart_donors_2p6A'])} donors within 2.6 Å: "+', '.join(d['restart_donors_2p6A'])+'. This uses the explicit 101-Å box from current code because the restart CRYST1 contains zero edges. The environment subsequently minimizes; do not equate this snapshot with the minimized episode start.','',
        '## Protocols must stay distinct','',
        '| Protocol | Evidence | Status |','|---|---|',
        '| Current base environment | 5000 requested steps/action, saved readout every 40 steps: 10 ps/action at 2 fs | Current source, not every historical call |',
        '| Learned Figure 5 collector | CLI default 1000 steps/action and inherited readout stride; same policy with CV2 amplitude ablation | 2 ps/action under current imported defaults; exact runtime binding remains open |',
        '| Current matched-depth expert continuation | Default 1000 steps/action, stride 50; release at 12.5 Å; 100-ps continuation, 2-ps logging | Short-run source defaults; per-run saved overrides must be retained |',
        '| Selected 100-ns continuation | Manuscript reports 4-fs Langevin-middle with HMR to 4 Da | Production driver, exact HMR selection and runtime not recovered |','',
        'All source constants and CLI declarations are captured with line numbers in `source_protocols.json`. Values without a runtime record remain defaults. Current backbone coefficient is **100 kcal mol⁻¹ nm⁻² in U=kΔr²**, equivalent to K=836.8 kJ mol⁻¹ nm⁻² in U=½KΔr². Restrained N/CA/C atoms include the second protein segment; listed mobile loops are selected only in PROA. Gaussian-bias removal retains these restraints.','',
        '## Findings and actions','']
    for i,s,l,f in findings:lines.extend([f'### {i} — {s}',f'Location: `{l}`. {f}',''])
    lines.extend(['## What is still required','',
       '1. Original structure accession, construct/mutations, chain mapping and preparation/equilibration commands. `protein_residues_and_restraints.csv` records actual residue identities and protonation atoms; it does not invent an accession, pH or experimental construct.',
       '2. Original 100-ns trajectory and production driver, topology/runtime binding, HMR scope, precision and seeds. The new supporting-folder/archive-member search is recorded in `primary_input_search.json`; no matching files were found.' if not candidates and not any(a['matching_primary_files'] for a in archives) else '2. Inspect primary-input search candidates before closing production provenance.',
       '3. Canonical GDP reference preparation/calibration under this model before stronger forcing, as required by T07/T10. No force-field suitability conclusion follows from a successful System build.',
       '4. Implement versioned shared periodic geometry, full donor classification and explicit RNG/logging, then force and reset tests (T07–T09). Preserve the historical environment for reproduction.', '',
       '## Acceptance status','',
       'The recoverable local topology/parameter/short-source component of T02 is complete and executable. T02 remains **partial** because original preparation, long-production runtime and physical reference validation are not supplied. T03 remains endpoint-only. This report advances the prerequisites without asserting that all materials for MD are now available.','',
       '## Reproduce','', 'From the project root:','', '```powershell',
       '.\\.venv_reproduce\\Scripts\\python.exe -m pip install -r reproducibility/requirements_model.txt',
       '.\\.venv_reproduce\\Scripts\\python.exe -B reproducibility/model_specification.py --run-id model_NEW',
       '```','', 'Use a new run ID. The script refuses to overwrite an existing run. See `validation.json`, `findings.csv`, `model_specification.json`, and `SHA256SUMS`.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run-id',required=True);args=ap.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_id):raise SystemExit('Use an alphanumeric run ID')
    out=ROOT/'reproducibility/runs'/args.run_id
    if out.exists():raise SystemExit('Refusing to overwrite '+str(out))
    out.mkdir(parents=True)
    shutil.copy2(__file__,out/'model_specification.py')
    shutil.copy2(ROOT/'reproducibility/common.py',out/'common.py')
    for name in ['test_model_specification.py','requirements_model.txt','requirements.txt']:
        shutil.copy2(ROOT/'reproducibility'/name,out/name)
    try:
        run(out)
    except Exception as exc:
        import traceback
        write_json(out/'FAILURE.json',{'status':'failed','error':str(exc),'traceback':traceback.format_exc(),'MD_launched':False})
        raise
    (out/'SHA256SUMS').write_text(''.join(sha(p)+'  '+p.relative_to(out).as_posix()+'\n' for p in sorted(out.rglob('*')) if p.is_file()),encoding='utf-8')
    print('PASS T02 local model audit: '+str(out),flush=True)


if __name__=='__main__':main()
