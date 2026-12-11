"""T08 v1 force primitives for prospective diagnostics; never imported by legacy envs.

Public distance inputs are Angstrom, hill amplitude inputs kcal/mol. Coordination
energies use kJ/mol and dimensionless CN. This version requires a fixed, axis-aligned
orthorhombic box; general triclinic force/measurement parity is not asserted.
"""
from dataclasses import dataclass
import math
import numpy as np
import openmm
from openmm import unit

PREFIX='mgv1_'
TERMS=('water','beta','alpha','ser17','thr35')


def finite_nonnegative(value,name):
    if not np.isfinite(value) or value<0:raise ValueError(name+' must be finite and nonnegative')
    return float(value)


def smooth_ramp(time_ps,start_ps,duration_ps,initial,final):
    """C1 smoothstep. The driver must sample this schedule; no integrator side effects."""
    if not np.isfinite([time_ps,start_ps,duration_ps,initial,final]).all() or duration_ps<=0:
        raise ValueError('Finite schedule and positive duration required')
    if not 0<=initial<=1 or not 0<=final<=1:raise ValueError('Scales must be in [0,1]')
    x=np.clip((time_ps-start_ps)/duration_ps,0.,1.)
    return float(initial+(final-initial)*x*x*(3-2*x))


def validate_force_box(cell_nm):
    b=np.asarray(cell_nm,float)
    if b.shape!=(3,3) or not np.isfinite(b).all() or np.any(np.diag(b)<=0):raise ValueError('Invalid box')
    if not np.allclose(b,np.diag(np.diag(b)),rtol=0,atol=1e-12):
        raise ValueError('Force v1 requires axis-aligned orthorhombic box; triclinic observation support does not validate forces')
    return b


def pseudo_huber(x,k,delta):
    """Energy and dU/dx. Stable energy expression avoids small-x cancellation."""
    q=np.asarray(x,float)/delta;root=np.sqrt(1+q*q)
    return k*np.asarray(x,float)**2/(root+1),k*np.asarray(x,float)/root


@dataclass(frozen=True)
class CNRestraint:
    target: float
    k_kJ_mol: float
    slope_cap_kJ_mol: float
    r0_A: float
    power: int

    def validate(self):
        finite_nonnegative(self.target,'target')
        if not np.isfinite([self.k_kJ_mol,self.slope_cap_kJ_mol,self.r0_A]).all() or min(self.k_kJ_mol,self.slope_cap_kJ_mol,self.r0_A)<=0:
            raise ValueError('Positive finite k, slope cap and r0 required')
        if type(self.power) is not int or self.power<2:raise ValueError('Switch power must be integer >=2')


class BiasBundle:
    """Explicit opt-in terms, zero scales by default, checked hill capacity, full removal.

    CN slope caps are NOT per-atom total force caps. Forces are conservative gradients;
    no vector clipping is applied. All atom forces, including reaction on Mg, arise
    from OpenMM differentiation. Use a separate force-monitor stop criterion in T09.
    """
    def __init__(self,system,registry,cn_specs,*,hill_slots,pi_wall_A,pi_wall_k_kJ_mol_nm2,
                 pi_wall_cap_kJ_mol_nm,hill_force_cap_kJ_mol_nm,force_group=30):
        if set(cn_specs)!=set(TERMS):raise ValueError('Specify all CN terms explicitly')
        if type(hill_slots) is not int or hill_slots<1:raise ValueError('Positive integer hill capacity required')
        if type(force_group) is not int or not 0<=force_group<=31:raise ValueError('Invalid force group')
        if system.getNumParticles()!=len(registry.atoms):raise ValueError('Registry/System particle count mismatch')
        # Caller must bind the System atom order to the registry when constructing it.
        background_groups={f.getForceGroup() for f in system.getForces()}
        background_groups.update(f.getReciprocalSpaceForceGroup() for f in system.getForces()
                                 if hasattr(f,'getReciprocalSpaceForceGroup') and f.getReciprocalSpaceForceGroup()>=0)
        if force_group in background_groups:raise ValueError('Bias force group already occupied')
        self.background_group_mask=sum(1<<g for g in background_groups)
        for f in system.getForces():
            if hasattr(f,'getNumGlobalParameters'):
                for j in range(f.getNumGlobalParameters()):
                    if f.getGlobalParameterName(j).startswith(PREFIX):raise ValueError('Bias parameter namespace already used')
        self.box=validate_force_box(np.asarray([v.value_in_unit(unit.nanometer) for v in system.getDefaultPeriodicBoxVectors()]))
        self.specs=dict(cn_specs)
        for s in self.specs.values():s.validate()
        for v,n in [(pi_wall_A,'Pi wall'),(pi_wall_k_kJ_mol_nm2,'wall k'),(pi_wall_cap_kJ_mol_nm,'wall force cap')]:
            if finite_nonnegative(v,n)<=0:raise ValueError(n+' must be positive')
        if finite_nonnegative(hill_force_cap_kJ_mol_nm,'per-hill force cap')<=0:raise ValueError('Positive hill force cap required')
        self.hill_cap=float(hill_force_cap_kJ_mol_nm)
        if pi_wall_A/10>=min(np.diag(self.box))/2:raise ValueError('Pi wall must be inside half-box')
        self.wall_A=float(pi_wall_A);self.wall_k=float(pi_wall_k_kJ_mol_nm2);self.wall_cap=float(pi_wall_cap_kJ_mol_nm)
        self.registry=registry;self.group=force_group;self.hill_slots=hill_slots
        groups={'water':['water'],'beta':['gdp_beta_terminal'],
                'alpha':['gdp_alpha_terminal','gdp_alpha_beta_bridge','gdp_alpha_ester_bridge'],
                'ser17':['ser17'],'thr35':['thr35']}
        self.indices={name:[i for i,g in enumerate(registry.groups) if g in wanted] for name,wanted in groups.items()}
        if any(not ids for ids in self.indices.values()):raise ValueError('Empty force CV selection')
        self.indices={k:tuple(v) for k,v in self.indices.items()}
        pieces=[]
        for name in TERMS:
            pieces.append(f'{PREFIX}s_{name}*{PREFIX}k_{name}*(cv_{name}-{PREFIX}t_{name})^2/(sqrt(1+((cv_{name}-{PREFIX}t_{name})/{PREFIX}d_{name})^2)+1)')
        self.cn_force=openmm.CustomCVForce(PREFIX+'on*('+ '+'.join(pieces)+')')
        self.cn_force.addGlobalParameter(PREFIX+'on',1.)
        for name in TERMS:
            s=self.specs[name]
            for suffix,value in [('s',0.),('k',s.k_kJ_mol),('t',s.target),('d',s.slope_cap_kJ_mol/s.k_kJ_mol)]:
                self.cn_force.addGlobalParameter(PREFIX+suffix+'_'+name,value)
            cv=openmm.CustomBondForce(f'1/(1+(r/{s.r0_A/10:.17g})^{s.power})')
            cv.setUsesPeriodicBoundaryConditions(True)
            for i in self.indices[name]:cv.addBond(registry.mg_index,i,[])
            self.cn_force.addCollectiveVariable('cv_'+name,cv)
        self.cn_force.setForceGroup(force_group);self.cn_force.setName('mg_v1_coordination_terms')
        self.wall=openmm.CustomBondForce(f'{PREFIX}on*{PREFIX}s_wall*{PREFIX}wall_k*x^2/(sqrt(1+(x/{PREFIX}wall_delta)^2)+1);x=max(0,{PREFIX}wall_r-r)')
        for name,value in [('on',1.),('s_wall',0.),('wall_k',self.wall_k),('wall_delta',self.wall_cap/self.wall_k),('wall_r',self.wall_A/10)]:
            self.wall.addGlobalParameter(PREFIX+name,value)
        self.wall.setUsesPeriodicBoundaryConditions(True);self.wall.addBond(registry.mg_index,registry.pi_p_index,[])
        self.wall.setForceGroup(force_group);self.wall.setName('mg_v1_temporary_Pi_wall')
        # Fixed-O3B is an explicitly named optional intervention, distinct from the identity-flexible beta CV.
        o3b=[i for i,a in enumerate(registry.atoms) if registry.groups[i]=='gdp_beta_terminal' and a['atom']=='O3B']
        if len(o3b)!=1:raise ValueError('Unique terminal O3B needed for explicitly fixed-O3B optional hills')
        self.pairs={'pi':(registry.mg_index,registry.pi_p_index),'fixed_O3B':(registry.mg_index,o3b[0])}
        self.hills={};self.used={};self.hill_records={};self.hill_targets={};self.hill_fractions={}
        for family,(i,j) in self.pairs.items():
            f=openmm.CustomBondForce(PREFIX+'on*A*exp(-0.5*((r-mu)/sigma)^2)')
            f.addGlobalParameter(PREFIX+'on',1.)
            for n in ['A','mu','sigma']:f.addPerBondParameter(n)
            f.setUsesPeriodicBoundaryConditions(True);f.setForceGroup(force_group);f.setName('mg_v1_hills_'+family)
            for _ in range(hill_slots):f.addBond(i,j,[0.,.5,.1])
            self.hills[family]=f;self.used[family]=0;self.hill_records[family]=[];self.hill_targets[family]=[];self.hill_fractions[family]=[]
        # Mutate the System only after every input/selection is checked.
        for f in [self.cn_force,self.wall,*self.hills.values()]:system.addForce(f)

    def validate_context(self,context):
        b=np.asarray(context.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
        validate_force_box(b)
        if not np.allclose(b,self.box,rtol=0,atol=1e-12):raise ValueError('Fixed box changed; revalidation required')

    def set_scales(self,context,**scales):
        self.validate_context(context)
        for name,value in scales.items():
            if name not in (*TERMS,'wall') or not np.isfinite(value) or not 0<=value<=1:raise ValueError('Unknown term or scale outside [0,1]')
        for name,value in scales.items():context.setParameter(PREFIX+'s_'+name,float(value))

    def add_hill(self,context,family,*,amplitude_kcal_mol,center_A,sigma_A,activation_fraction=0.):
        self.validate_context(context)
        if family not in self.hills:raise ValueError('Unknown hill family')
        amp=finite_nonnegative(amplitude_kcal_mol,'amplitude')
        if not np.isfinite([center_A,sigma_A]).all() or center_A<=0 or sigma_A<=0:raise ValueError('Positive finite center and width required')
        if center_A/10>=min(np.diag(self.box))/2:raise ValueError('Hill center outside validated half-box')
        if not np.isfinite(activation_fraction) or not 0<=activation_fraction<=1:raise ValueError('Activation fraction must be in [0,1]')
        if amp*4.184/(sigma_A/10)*math.exp(-.5)>self.hill_cap:raise ValueError('Requested hill exceeds its radial-force bound')
        if amp==0:return None  # real zero action, no slot consumed
        slot=self.used[family]
        if slot>=self.hill_slots:raise RuntimeError('Hill capacity exhausted; no slot overwritten')
        i,j=self.pairs[family];self.hills[family].setBondParameters(slot,i,j,[activation_fraction*amp*4.184,center_A/10,sigma_A/10])
        self.hills[family].updateParametersInContext(context);self.used[family]+=1
        self.hill_records[family].append((activation_fraction*amp*4.184,center_A/10,sigma_A/10))
        self.hill_targets[family].append((amp*4.184,center_A/10,sigma_A/10));self.hill_fractions[family].append(float(activation_fraction))
        return slot

    def set_hill_fraction(self,context,family,slot,fraction):
        self.validate_context(context)
        if family not in self.hills or type(slot) is not int or not 0<=slot<self.used[family]:raise ValueError('Unknown deposited hill')
        if not np.isfinite(fraction) or not 0<=fraction<=1:raise ValueError('Activation fraction must be in [0,1]')
        amp,center,sigma=self.hill_targets[family][slot];i,j=self.pairs[family]
        self.hills[family].setBondParameters(slot,i,j,[fraction*amp,center,sigma])
        self.hills[family].updateParametersInContext(context)
        self.hill_records[family][slot]=(fraction*amp,center,sigma);self.hill_fractions[family][slot]=float(fraction)

    def remove_all(self,context):
        """Zero every installed added term and erase deposited hills. Background untouched."""
        self.validate_context(context);context.setParameter(PREFIX+'on',0.)
        self.set_scales(context,**{n:0. for n in (*TERMS,'wall')})
        for family,f in self.hills.items():
            i,j=self.pairs[family]
            for k in range(self.hill_slots):f.setBondParameters(k,i,j,[0.,.5,.1])
            f.updateParametersInContext(context);self.used[family]=0;self.hill_records[family]=[];self.hill_targets[family]=[];self.hill_fractions[family]=[]

    def resume_empty(self,context):
        self.validate_context(context)
        if any(self.used.values()) or any(context.getParameter(PREFIX+'s_'+n)!=0 for n in (*TERMS,'wall')):
            raise RuntimeError('Only an empty, zero-scale bundle may be re-enabled')
        context.setParameter(PREFIX+'on',1.)

    def bias_state(self,context):
        self.validate_context(context)
        return context.getState(getEnergy=True,getForces=True,groups=1<<self.group)

    def metadata(self):
        return {'schema_version':'mg_bias_v1','registry_fingerprint':self.registry.fingerprint,'box_nm':self.box.tolist(),
            'force_group':self.group,'hill_slots_per_family':self.hill_slots,'hill_used':dict(self.used),
            'background_group_mask':self.background_group_mask,
            'hill_fractions':{k:list(v) for k,v in self.hill_fractions.items()},'per_hill_radial_force_cap_kJ_mol_nm':self.hill_cap,
            'CN_specs':{n:vars(s) for n,s in self.specs.items()},'wall_A':self.wall_A,
            'wall_k_kJ_mol_nm2':self.wall_k,'wall_cap_kJ_mol_nm':self.wall_cap,
            'limitations':['not a calibrated shell-rescue protocol','fixed orthorhombic box only','CN slope caps are not total atom-force caps',
                           'no prototype deployment in legacy environment','full removal covers this bundle, not arbitrary external added forces']}
