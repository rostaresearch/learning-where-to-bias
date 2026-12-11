"""Quantify the failed strict CPU additivity tolerance, without integration or minimization."""
import argparse,json,os,sys
from pathlib import Path
os.environ.setdefault('OPENMM_CPU_THREADS','2')
import numpy as np
import openmm
from openmm import unit
from common import ROOT,sha,write_json
sys.path.insert(0,str(ROOT/'src'))
from mg_coordination import registry_from_psf,minimum_image
from mg_bias_forces import TERMS
from validate_coordination import load_frame
from test_bias_forces import install,state_values

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output)
    if out.exists():raise SystemExit('Refusing overwrite')
    cfg=json.loads((ROOT/'reproducibility/coordination_v1.json').read_text())
    reg=registry_from_psf(ROOT/'src/step3_input.psf',cfg['selection'])
    source=ROOT/'reproducibility/runs/model_20260924_03/current_base_system.xml'
    system=openmm.XmlSerializer.deserialize(source.read_text());bundle=install(system,reg)
    integ=openmm.VerletIntegrator(.002)
    context=openmm.Context(system,integ,openmm.Platform.getPlatformByName('CPU'),{'Threads':'2'})
    p,box,_=load_frame(ROOT/'src/traj_0.restart.pdb',reg,101.);q=p/10;q+=5.05-q.mean(axis=0)
    context.setPositions(q);context.applyConstraints(1e-6)
    bg=state_values(context.getState(getEnergy=True,getForces=True,groups=bundle.background_group_mask))
    bg2=state_values(context.getState(getEnergy=True,getForces=True,groups=bundle.background_group_mask))
    bundle.set_scales(context,**{n:.1 for n in (*TERMS,'wall')})
    q=np.asarray(context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom))
    for name,(i,j) in bundle.pairs.items():
        r=np.linalg.norm(minimum_image(q[j]-q[i],box))
        bundle.add_hill(context,name,amplitude_kcal_mol=.05,center_A=r-.3,sigma_A=.8,activation_fraction=1.)
    bias=state_values(bundle.bias_state(context));total=state_values(context.getState(getEnergy=True,getForces=True))
    err=total[1]-bg[1]-bias[1];ix=np.unravel_index(np.argmax(abs(err)),err.shape)
    result={'platform':'CPU','Threads':2,'openmm_version':openmm.__version__,'integration_performed':False,'background_group_mask':bundle.background_group_mask,
        'System_sha256':sha(source),'module_sha256':sha(ROOT/'src/mg_bias_forces.py'),'probe_sha256':sha(Path(__file__)),
        'energy_additivity_error_kJ_mol':abs(total[0]-bg[0]-bias[0]),
        'force_additivity_max_abs_error_kJ_mol_nm':float(abs(err).max()),'force_additivity_RMS_error_kJ_mol_nm':float(np.sqrt(np.mean(err**2))),
        'repeat_background_max_abs_force_difference_kJ_mol_nm':float(abs(bg[1]-bg2[1]).max()),
        'worst_component':{'index0':int(ix[0]),'axis':int(ix[1]),'background_force':float(bg[1][ix]),'added_force':float(bias[1][ix]),'total_force':float(total[1][ix])},
        'strict_1e_minus6_absolute_test_passed':bool(abs(err).max()<=1e-6 and abs(total[0]-bg[0]-bias[0])<=1e-6),
        'interpretation':'Observed backend numerical discrepancy. No relaxed production tolerance or CPU integration validation is asserted.'}
    write_json(out,result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
