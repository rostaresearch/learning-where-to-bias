"""T08 numerical audit: recovered snapshots plus a tiny full-system integration smoke test.

No manuscript production trajectory is rerun. Diagnostic parameters are not calibrated.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import numpy as np
os.environ.setdefault('OPENMM_CPU_THREADS','2')
import openmm
from openmm import unit
from common import ROOT,SCRATCH,sha,write_json,write_csv
sys.path.insert(0,str(ROOT/'src'))
from mg_coordination import registry_from_psf,minimum_image
from mg_bias_forces import TERMS,PREFIX,smooth_ramp
from validate_coordination import load_frame
from audit_structures import EXPECTED
from test_bias_forces import build_system,install,state_values,numpy_energy


def energy(context,group):
    return context.getState(getEnergy=True,groups=1<<group).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def finite_differences(context,bundle,p_A,ids,h_nm=1e-5):
    context.setPositions(p_A/10);e,forces=state_values(bundle.bias_state(context));rows=[]
    for i in ids:
        for axis in range(3):
            q=p_A.copy()/10;q[i,axis]+=h_nm;context.setPositions(q);ep=energy(context,bundle.group)
            q[i,axis]-=2*h_nm;context.setPositions(q);em=energy(context,bundle.group)
            fd=-(ep-em)/(2*h_nm);error=abs(fd-forces[i,axis])
            rows.append({'atom_key':bundle.registry.keys[i],'axis':axis,'analytic_force_kJ_mol_nm':forces[i,axis],
                         'finite_difference_force_kJ_mol_nm':fd,'abs_error_kJ_mol_nm':error,'step_nm':h_nm})
            if error>2e-5+1e-5*abs(fd):raise AssertionError('Finite-difference force failed')
    context.setPositions(p_A/10)
    return e,forces,rows


def snapshot_audit(reg,config,out):
    frames=[('restart',ROOT/'src/traj_0.restart.pdb',101.),
            ('selected_endpoint',SCRATCH/'codex_ras_figures_20260826/endpoint_0.pdb',None),
            ('100ns_endpoint',SCRATCH/'codex_ras_figures_20260826/endpoint_0_100ns.pdb',None)]
    summaries=[];fdrows=[];rng=np.random.default_rng(20260925)
    for label,path,override in frames:
        print('Finite differences and PBC: '+label,flush=True)
        if path.name in EXPECTED and sha(path)!=EXPECTED[path.name]:raise ValueError('Endpoint hash mismatch')
        p,box,mapping=load_frame(path,reg,override)
        system=build_system(reg,box,background=False);bundle=install(system,reg)
        integ=openmm.VerletIntegrator(.001*unit.picosecond)
        context=openmm.Context(system,integ,openmm.Platform.getPlatformByName('Reference'));context.setPositions(p/10)
        scales={name:.7 for name in (*TERMS,'wall')};bundle.set_scales(context,**scales)
        for family,(i,j) in bundle.pairs.items():
            distance=np.linalg.norm(minimum_image(p[j]-p[i],box))
            bundle.add_hill(context,family,amplitude_kcal_mol=.2,center_A=distance-.3,sigma_A=.8,activation_fraction=1.)
        water=np.array(bundle.indices['water']);d=np.linalg.norm(minimum_image(p[water]-p[reg.mg_index],box),axis=1)
        ids=sorted(set([reg.mg_index,reg.pi_p_index]+list(bundle.indices['alpha'])+list(bundle.indices['beta'])+
                      list(bundle.indices['ser17'])+list(bundle.indices['thr35'])+water[np.argsort(d)[:4]].tolist()))
        e,f,fd=finite_differences(context,bundle,p,ids);fdrows.extend({'structure':label,**r} for r in fd)
        reference=numpy_energy(bundle,p,scales)
        if abs(e-reference)>1e-8:raise AssertionError('Independent energy calculation failed')
        net=np.linalg.norm(f.sum(axis=0));peak=float(np.linalg.norm(f,axis=1).max())
        if net>1e-9 or peak>100:raise AssertionError('Force balance or diagnostic force ceiling failed')
        shifted=p+rng.integers(-3,4,size=p.shape)@box+np.array([11.,-32.,6.])
        context.setPositions(shifted/10);ee,ff=state_values(bundle.bias_state(context))
        pbc_error=float(np.max(abs(ff-f)))
        if abs(ee-e)>1e-8 or pbc_error>1e-8:raise AssertionError('Force PBC invariance failed')
        context.setPositions(p/10)
        # Check the actual CV values against exactly the same switch/r0 used in T07 functions.
        cvs=bundle.cn_force.getCollectiveVariableValues(context)
        from mg_coordination import radial_switch
        cv_delta=[]
        for name,value in zip(TERMS,cvs):
            sp=bundle.specs[name];dist=np.linalg.norm(minimum_image(p[list(bundle.indices[name])]-p[reg.mg_index],box),axis=1)
            cv_delta.append(abs(value-radial_switch(dist,sp.r0_A,sp.power)[0].sum()))
        if max(cv_delta)>1e-9:raise AssertionError('Force/observation CV mismatch')
        bundle.remove_all(context);bundle.resume_empty(context);off_e,off_f=state_values(bundle.bias_state(context))
        if off_e!=0 or np.any(off_f!=0):raise AssertionError('Residual added force after removal')
        summaries.append({'structure':label,'n_particles':len(p),'n_water_CV_atoms':len(water),'bias_energy_kJ_mol':e,
             'numpy_energy_error_kJ_mol':abs(e-reference),'max_force_FD_error_kJ_mol_nm':max(r['abs_error_kJ_mol_nm'] for r in fd),
             'n_FD_components':len(fd),'net_bias_force_kJ_mol_nm':net,'peak_bias_atom_force_kJ_mol_nm':peak,
             'periodic_force_max_difference_kJ_mol_nm':pbc_error,'CV_value_max_difference':max(cv_delta),
             'off_energy_kJ_mol':off_e,'off_max_force':float(abs(off_f).max()),'mapping':mapping,
             'config':bundle.metadata()})
        del context;del integ
    write_csv(out/'finite_difference_components.csv',fdrows);write_json(out/'snapshot_checks.json',summaries)
    return summaries


def full_system_smoke(reg,config,out):
    print('Load full physical System; Reference-platform numerical smoke test',flush=True)
    xml=ROOT/'reproducibility/runs/model_20260924_03/current_base_system.xml'
    system=openmm.XmlSerializer.deserialize(xml.read_text());bundle=install(system,reg)
    integ=openmm.LangevinIntegrator(300*unit.kelvin,1/unit.picosecond,.002*unit.picosecond)
    integ.setRandomNumberSeed(20260925);integ.setConstraintTolerance(1e-6)
    platform=openmm.Platform.getPlatformByName('Reference');context=openmm.Context(system,integ,platform)
    p,box,_=load_frame(ROOT/'src/traj_0.restart.pdb',reg,101.)
    # Reproduce the reference-frame translation in the source System's restraints.
    q=p/10;q+=5.05-q.mean(axis=0);context.setPositions(q)
    print('Project supplied restart onto constraints; no minimization',flush=True)
    context.applyConstraints(1e-6)
    context.setVelocitiesToTemperature(300*unit.kelvin,20260926)
    before=state_values(context.getState(getEnergy=True,getForces=True,groups=bundle.background_group_mask))
    # Full Hamiltonian comparison at identical positions: no integration between states.
    bundle.set_scales(context,**{name:.1 for name in (*TERMS,'wall')})
    pos=np.asarray(context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom))
    for family,(i,j) in bundle.pairs.items():
        r=np.linalg.norm(minimum_image(pos[j]-pos[i],box));bundle.add_hill(context,family,amplitude_kcal_mol=.05,center_A=r-.3,sigma_A=.8,activation_fraction=1.)
    added=state_values(bundle.bias_state(context));total=state_values(context.getState(getEnergy=True,getForces=True))
    energy_error=abs((total[0]-before[0])-added[0]);force_error=float(np.max(abs((total[1]-before[1])-added[1])))
    write_json(out/'full_system_additivity.json',{'platform':platform.getName(),'energy_error_kJ_mol':energy_error,
        'force_error_kJ_mol_nm':force_error,'background_energy_kJ_mol':before[0],
        'max_background_force_kJ_mol_nm':float(abs(before[1]).max()),'added_energy_kJ_mol':added[0]})
    if energy_error>1e-6 or force_error>1e-6:raise AssertionError(f'Full Hamiltonian additivity failed: energy={energy_error}, force={force_error}')
    logs=[]
    def record(stage):
        st=context.getState(getEnergy=True,getForces=True,getPositions=True)
        e,f=state_values(st);a,af=state_values(bundle.bias_state(context))
        xyz=np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        if not np.isfinite(xyz).all() or not np.isfinite([e,a]).all() or not np.isfinite(f).all():raise AssertionError('Nonfinite smoke state')
        peak=float(np.linalg.norm(af,axis=1).max())
        if peak>100:raise AssertionError('Diagnostic bias-force ceiling exceeded')
        logs.append({'stage':stage,'time_ps':st.getTime().value_in_unit(unit.picosecond),'potential_kJ_mol':e,
            'kinetic_kJ_mol':st.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole),
            'bias_energy_kJ_mol':a,'max_bias_atom_force_kJ_mol_nm':peak,'max_total_atom_force_kJ_mol_nm':float(np.linalg.norm(f,axis=1).max())})
    record('active_before_integration')
    print('Integrate 20 x 2 fs with weak diagnostic added terms',flush=True)
    integ.step(20);record('active_after_20_steps')
    background=state_values(context.getState(getEnergy=True,getForces=True,groups=bundle.background_group_mask))
    bundle.remove_all(context);bundle.resume_empty(context)
    total=state_values(context.getState(getEnergy=True,getForces=True));off=state_values(bundle.bias_state(context))
    if off[0]!=0 or np.any(off[1]!=0):raise AssertionError('Full-system removal failed')
    removal_energy_error=abs(background[0]-total[0]);removal_force_error=float(np.max(abs(background[1]-total[1])))
    if removal_energy_error>1e-7 or removal_force_error>1e-7:raise AssertionError('Background changed on removal')
    record('bias_removed_same_coordinates')
    print('Integrate 20 x 2 fs after complete added-force removal',flush=True)
    integ.step(20);record('off_after_20_steps')
    write_csv(out/'full_system_smoke.csv',logs)
    result={'platform':'Reference','openmm_version':openmm.__version__,'source_System_sha256':sha(xml),'background_group_mask':bundle.background_group_mask,
        'n_particles':system.getNumParticles(),'minimization_performed':False,'constraint_projection_tolerance':1e-6,
        'dt_ps':.002,'steps_active':20,'steps_off':20,'total_dynamics_ps':.08,
        'thermostat_seed':20260925,'velocity_seed':20260926,'constraint_tolerance':1e-6,
        'full_Hamiltonian_energy_additivity_error_kJ_mol':energy_error,'full_Hamiltonian_force_additivity_error_kJ_mol_nm':force_error,
        'removal_energy_error_kJ_mol':removal_energy_error,'removal_force_error_kJ_mol_nm':removal_force_error,
        'scope':'Numerical smoke test from the supplied restart. Not a canonical-reference control, release trajectory, stability measurement or production rerun.',
        'steps_use_fixed_scales':'Scale changes occur between fixed-Hamiltonian diagnostic stages; no work/kinetic interpretation.',
        'default_scales_zero':True}
    write_json(out/'full_system_validation.json',result)
    del context;del integ
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run-id',required=True);a=ap.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',a.run_id):raise SystemExit('Use simple run ID')
    out=ROOT/'reproducibility/runs'/a.run_id
    if out.exists():raise SystemExit('Refusing to overwrite '+str(out))
    out.mkdir(parents=True)
    sources=[ROOT/'src/mg_bias_forces.py',ROOT/'src/mg_coordination.py',Path(__file__),ROOT/'reproducibility/test_bias_forces.py',
        ROOT/'reproducibility/test_coordination.py',ROOT/'reproducibility/validate_coordination.py',ROOT/'reproducibility/common.py',
        ROOT/'reproducibility/audit_structures.py',ROOT/'reproducibility/coordination_v1.json',ROOT/'reproducibility/requirements_model.txt',ROOT/'reproducibility/requirements.txt']
    inputs=(sources+[ROOT/'src/step3_input.psf',ROOT/'src/traj_0.restart.pdb',ROOT/'reproducibility/runs/model_20260924_03/current_base_system.xml']+
        [SCRATCH/'codex_ras_figures_20260826'/n for n in EXPECTED])
    before={p:sha(p) for p in inputs}
    for p in sources:shutil.copy2(p,out/p.name)
    try:
        config=json.loads((ROOT/'reproducibility/coordination_v1.json').read_text())
        reg=registry_from_psf(ROOT/'src/step3_input.psf',config['selection'])
        summaries=snapshot_audit(reg,config,out);smoke=full_system_smoke(reg,config,out)
        changes=[str(p.relative_to(ROOT)) for p,v in before.items() if sha(p)!=v]
        if changes:raise AssertionError('Inputs changed during run')
        write_csv(out/'input_hashes.csv',[{'path':p.relative_to(ROOT).as_posix(),'sha256':v} for p,v in before.items()])
        write_json(out/'validation.json',{'status':'passed','changed_sources':changes,'snapshot_structures':len(summaries),
             'finite_difference_components':sum(r['n_FD_components'] for r in summaries),'new_dynamics':'0.08 ps numerical smoke test only',
             'not_established':['physical rescue protocol','canonical reference calibration','long-term numerical/chemical stability','triclinic force parity','CPU/GPU production-platform validation'],
             'T08_status':'v1 orthorhombic numerical components validated; production protocol calibration/integration open'})
        report=['# T08 force validation','',
            'The prospective force bundle passes independent-energy, finite-difference, reaction-force, periodic-wrapping, CV/readout parity, and complete-removal checks on the three recovered structures. Full-system testing uses the reconstructed 100,027-atom Hamiltonian. Original inputs and historical environments are unchanged.','',
            '| Snapshot | FD components | Maximum FD error (kJ mol⁻¹ nm⁻¹) | Peak bias atom force (kJ mol⁻¹ nm⁻¹) |',
            '|---|---:|---:|---:|']
        for r in summaries:report.append(f"| {r['structure']} | {r['n_FD_components']} | {r['max_force_FD_error_kJ_mol_nm']:.3g} | {r['peak_bias_atom_force_kJ_mol_nm']:.3g} |")
        report+=['','## Full-system numerical check','',
            'The cloned restart was projected onto the distance constraints with added terms off; no minimization was performed. A seeded Reference-platform Langevin test at 300 K and 2 fs ran 20 steps with weak diagnostic terms and 20 after their removal: **0.08 ps total**. This is a numerical smoke test, not a production simulation or a canonical-reference control. Finite states do not establish chemical or long-term integration validity.','',
            f"At fixed coordinates, added-energy additivity error was {smoke['full_Hamiltonian_energy_additivity_error_kJ_mol']:.3g} kJ/mol and maximum force additivity error {smoke['full_Hamiltonian_force_additivity_error_kJ_mol_nm']:.3g} kJ mol⁻¹ nm⁻¹. After removal and re-enabling the empty bundle, every added energy/force was zero; the background Hamiltonian comparison passed.",'',
            '## Scope','',
            'This version requires a fixed axis-aligned orthorhombic cell. The observation module supports skew cells, but that does not prove OpenMM force parity for those cells. Scales default to zero; numerical fixture targets and strengths are not recommended physical intervention settings. The broad water CV is distinct from the narrow first-shell validator. The slope cap bounds dU/dC, not the total Cartesian force on Mg.','',
            'T09 must integrate schedules, force monitoring, logging, RNG and reset semantics. Reference calibration and T10 physical controls remain required before scientific intervention comparisons or retraining. Historical manuscripts/results are not updated with these diagnostic trajectories.','',
            'See `snapshot_checks.json`, `finite_difference_components.csv`, `full_system_validation.json`, `full_system_smoke.csv`, `validation.json` and `SHA256SUMS`. Reproduce with `reproducibility/validate_bias_forces.py --run-id NEW_ID` in the model environment.']
        (out/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    except Exception as e:
        import traceback
        write_json(out/'FAILURE.json',{'error':str(e),'traceback':traceback.format_exc()});raise
    (out/'SHA256SUMS').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file()),encoding='utf-8')
    print('PASS '+str(out),flush=True)


if __name__=='__main__':main()
