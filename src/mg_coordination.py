"""Version 1, observation-only Mg-shell analysis. No legacy environment or force changes.

Public array units: Angstrom, with periodic cell vectors in matrix ROWS.
The same measure_frame function is used for offline and OpenMM-state readouts.
No physical success gate is enabled without independent reference calibration.
"""
from dataclasses import dataclass
from itertools import product
import hashlib
import json
from pathlib import Path
import numpy as np

SCHEMA_VERSION='mg_coordination_observation_v1'
GROUPS=('water','gdp_beta_terminal','gdp_alpha_terminal','gdp_alpha_beta_bridge',
        'gdp_alpha_ester_bridge','gdp_other','ser17','thr35','pi','unexpected')


def validate_cell(cell):
    b=np.asarray(cell,dtype=float)
    if b.shape!=(3,3) or not np.isfinite(b).all():raise ValueError('Cell must be a finite 3x3 row-vector matrix in Angstrom')
    s=np.linalg.svd(b,compute_uv=False)
    if np.linalg.det(b)<=0 or s[-1]<=1e-8 or s[0]/s[-1]>1e6:
        raise ValueError('Cell must be right-handed, nonsingular and well-conditioned')
    return b,s


def minimum_image(displacements_A,cell_A,max_candidates=15625):
    """Exact closest periodic image, including skew cells, within an explicit search cap.

    Fractional rounding alone is exact only for orthogonal cell vectors. For a skew
    cell, a singular-value bound encloses every lattice translation that could beat
    the initial candidate. Exceeding the bound's work cap raises rather than returning
    an unchecked approximation. Image ties are nondifferentiable and resolved by order.
    """
    b,s=validate_cell(cell_A);d=np.asarray(displacements_A,float)
    if d.ndim<1 or d.shape[-1]!=3 or not np.isfinite(d).all():raise ValueError('Displacements must be finite (...,3)')
    shape=d.shape;flat=d.reshape(-1,3)
    if not len(flat):return d.copy()
    f=flat@np.linalg.inv(b);f-=np.rint(f);base=f@b
    gram=b@b.T
    if np.allclose(gram,np.diag(np.diag(gram)),rtol=0,atol=1e-12*np.max(np.diag(gram))):
        return base.reshape(shape)
    best=base.copy();best2=np.einsum('ij,ij->i',best,best)
    # If ||(f-m) B|| <= R, then |m_i| <= |f_i|+R/s_min <= 0.5+R/s_min.
    radius=int(np.ceil(.5+np.sqrt(best2.max())/s[-1]))
    if (2*radius+1)**3>max_candidates:raise ValueError('Cell requires too many exact image candidates; reduce the lattice basis first')
    for m in product(range(-radius,radius+1),repeat=3):
        if m==(0,0,0):continue
        candidate=base-np.asarray(m)@b
        r2=np.einsum('ij,ij->i',candidate,candidate);take=r2<best2
        best[take]=candidate[take];best2[take]=r2[take]
    return best.reshape(shape)


def radial_switch(distance_A,r0_A=2.6,power=16):
    """Return s(r) and ds/dr [1/Angstrom], stable at zero and large distances.

    s=1/(1+(r/r0)^n). This is a measurement, not a bias force.
    """
    r=np.asarray(distance_A,float)
    if not np.isfinite(r).all() or (r<0).any():raise ValueError('Distances must be finite and nonnegative')
    if not np.isfinite(r0_A) or r0_A<=0 or not isinstance(power,int) or power<2:raise ValueError('Invalid switch parameters')
    z=np.full(r.shape,-np.inf);positive=r>0
    z[positive]=power*np.log(r[positive]/r0_A)
    s=np.exp(-np.logaddexp(0,z));derivative=np.zeros_like(r)
    derivative[positive]=-power*s[positive]*(1-s[positive])/r[positive]
    return s,derivative


def key(a):return (str(a['segment']),str(a['resid']),str(a['residue']),str(a['atom']))


@dataclass(frozen=True)
class Registry:
    atoms: tuple
    groups: tuple
    keys: tuple
    mg_index: int
    pi_p_index: int
    fingerprint: str

    def permutation(self,coordinate_keys):
        supplied=[tuple(str(v) for v in k) for k in coordinate_keys]
        if len(supplied)!=len(self.keys) or len(set(supplied))!=len(supplied) or set(supplied)!=set(self.keys):
            raise ValueError('Coordinate keys must match the complete unique topology registry')
        where={k:i for i,k in enumerate(supplied)}
        return np.array([where[k] for k in self.keys],int)


def make_registry(atoms,adjacent,selection):
    """Build groups from element, residue identity, and explicit bond connectivity.

    Atom order can change if atom records and adjacency change together. Phosphate
    selections are residue keys [segment,resid,residue]; atom selections have 4 fields.
    Unknown O/N/S atoms are retained as unexpected candidates, never silently dropped.
    """
    atoms=tuple(dict(a) for a in atoms);keys=tuple(key(a) for a in atoms)
    if len(keys)!=len(set(keys)) or len(adjacent)!=len(atoms):raise ValueError('Duplicate identities or invalid adjacency size')
    for i,js in enumerate(adjacent):
        for j in js:
            if j==i or j<0 or j>=len(atoms) or i not in adjacent[j]:raise ValueError('Connectivity must be symmetric and in bounds')
    def find(label):
        wanted=tuple(selection[label]);matches=[i for i,k in enumerate(keys) if k==wanted]
        if len(matches)!=1:raise ValueError(f'Expected unique {label}: {wanted}')
        return matches[0]
    mg,pi_p,ser,thr=[find(n) for n in ['mg','pi_p','ser17','thr35']]
    if atoms[mg]['element'].upper()!='MG' or atoms[pi_p]['element'].upper()!='P':raise ValueError('Incorrect Mg or Pi phosphorus selection')
    if atoms[ser]['element'].upper()!='O' or atoms[thr]['element'].upper()!='O':raise ValueError('Ser/Thr selection must be oxygen')
    gdp=tuple(selection['gdp_residue']);pi=tuple(selection['pi_residue'])
    if keys[pi_p][:3]!=pi:raise ValueError('Pi P does not belong to Pi residue')
    def phosphorus(name):
        found=[i for i,k in enumerate(keys) if k[:3]==gdp and k[3]==name and atoms[i]['element'].upper()=='P']
        if len(found)!=1:raise ValueError('GDP phosphorus mapping missing or ambiguous: '+name)
        return found[0]
    pa,pb=phosphorus('PA'),phosphorus('PB');groups=[]
    for i,a in enumerate(atoms):
        element=a['element'].upper();res=keys[i][:3]
        if element not in {'O','N','S'}:group=None
        elif res==gdp:
            heavy={j for j in adjacent[i] if atoms[j]['element'].upper()!='H'}
            has_h=any(atoms[j]['element'].upper()=='H' for j in adjacent[i])
            if element=='O' and heavy=={pb} and not has_h:group='gdp_beta_terminal'
            elif element=='O' and heavy=={pa} and not has_h:group='gdp_alpha_terminal'
            elif element=='O' and pa in heavy and pb in heavy:group='gdp_alpha_beta_bridge'
            elif element=='O' and pa in heavy:group='gdp_alpha_ester_bridge'
            else:group='gdp_other'
        elif res==pi:group='pi'
        elif i==ser:group='ser17'
        elif i==thr:group='thr35'
        elif a['residue'] in selection['water_residues'] and element=='O':group='water'
        else:group='unexpected'
        groups.append(group)
    if groups.count('water')==0 or groups.count('gdp_beta_terminal')==0:raise ValueError('No water or eligible beta donors found')
    # Order-independent identity/connectivity digest binds topology, charges and roles.
    canonical=sorted((keys[i],groups[i],a.get('atom_type'),a.get('charge_e'),a['element'],
                      sorted(keys[j] for j in adjacent[i])) for i,a in enumerate(atoms))
    fingerprint=hashlib.sha256(json.dumps(canonical,separators=(',',':')).encode()).hexdigest()
    return Registry(atoms,tuple(groups),keys,mg,pi_p,fingerprint)


def registry_from_psf(path,selection):
    """Load raw CHARMM names/bonds; use OpenMM's topology for explicit element assignment."""
    from openmm import app
    lines=Path(path).read_text().splitlines();p=next(i for i,l in enumerate(lines) if '!NATOM' in l)
    n=int(lines[p].split()[0]);atoms=[]
    for i,line in enumerate(lines[p+1:p+1+n]):
        v=line.split()
        if int(v[0])!=i+1:raise ValueError('Nonsequential PSF')
        atoms.append(dict(segment=v[1],resid=v[2],residue=v[3],atom=v[4],atom_type=v[5],charge_e=float(v[6]),mass_Da=float(v[7])))
    p=next(i for i,l in enumerate(lines) if '!NBOND' in l);nb=int(lines[p].split()[0]);values=[]
    for line in lines[p+1:]:
        if len(values)>=2*nb:break
        values.extend(int(x)-1 for x in line.split())
    if len(values)!=2*nb:raise ValueError('Invalid PSF NBOND section')
    adjacent=[set() for _ in atoms]
    for i,j in zip(values[::2],values[1::2]):
        if min(i,j)<0 or max(i,j)>=n:raise ValueError('PSF bond index out of range')
        adjacent[i].add(j);adjacent[j].add(i)
    parsed=list(app.CharmmPsfFile(str(path)).topology.atoms())
    if len(parsed)!=n:raise ValueError('PSF parser count mismatch')
    for a,b in zip(atoms,parsed):
        if b.element is None:raise ValueError('Missing element assignment')
        a.update(element=b.element.symbol.upper(),normalized_atom=b.name,normalized_residue=b.residue.name)
    return make_registry(atoms,adjacent,selection)


def octahedral_angles(vectors):
    """Best disjoint 3-trans/12-cis angle RMS deviation [degrees] for exactly six donors.

    No ligand assignment is prescribed; this metric alone is not a product validator.
    """
    v=np.asarray(vectors,float)
    if v.shape!=(6,3):return {'available':False,'reason':'requires_exactly_six_donors'}
    lengths=np.linalg.norm(v,axis=1)
    if (lengths<1e-8).any():raise ValueError('Donor overlaps Mg')
    u=v/lengths[:,None];angle=np.degrees(np.arccos(np.clip(u@u.T,-1,1)))
    pairs=list(zip(*np.triu_indices(6,1)))
    def matchings(indices):
        if not indices:yield [];return
        a=indices[0]
        for b in indices[1:]:
            for tail in matchings([x for x in indices if x not in (a,b)]):yield [(a,b)]+tail
    best=None
    for trans in matchings(list(range(6))):
        errors=[angle[i,j]-(180 if (i,j) in trans else 90) for i,j in pairs]
        rms=float(np.sqrt(np.mean(np.square(errors))))
        if best is None or rms<best['rms_angle_deviation_deg']:
            best={'available':True,'rms_angle_deviation_deg':rms,
                  'max_angle_deviation_deg':float(np.max(np.abs(errors))),
                  'trans_pairs_donor_ordinals':trans,'angles_deg':[float(angle[i,j]) for i,j in pairs]}
    return best


def measure_frame(positions_A,cell_A,registry,config,coordinate_keys):
    """Score one frame using explicit registry identities. No trajectory-time inference."""
    if config.get('schema_version')!=SCHEMA_VERSION:raise ValueError('Unknown observation schema')
    if config.get('calibration_status')!='uncalibrated_diagnostic':
        raise ValueError('This version has no validated reference gate; do not enable one by changing a label')
    p=np.asarray(positions_A,float)
    if p.shape!=(len(registry.atoms),3) or not np.isfinite(p).all():raise ValueError('Positions must be finite N x 3 Angstrom')
    p=p[registry.permutation(coordinate_keys)];b,_=validate_cell(cell_A)
    cut=float(config['donor_cutoff_A']);r0=float(config['switch_r0_A']);power=config['switch_power']
    tol=float(config['boundary_tolerance_A']);export=float(config['donor_export_radius_A'])
    pi_threshold=float(config['Pi_separation_A'])
    if not np.isfinite([tol,export,pi_threshold]).all() or not 0<=tol<=1e-6 or export<cut or pi_threshold<=0:
        raise ValueError('Invalid numerical boundary tolerance, export radius or Pi criterion')
    face_heights=1/np.linalg.norm(np.linalg.inv(b),axis=0)
    if not np.isfinite(cut) or cut<=0 or 2*cut>=min(face_heights):raise ValueError('Donor cutoff must be below half the minimum cell face spacing')
    donor_indices=np.array([i for i,g in enumerate(registry.groups) if g is not None],int)
    requested=np.r_[donor_indices,registry.pi_p_index]
    displacement=minimum_image(p[requested]-p[registry.mg_index],b)
    distances=np.linalg.norm(displacement,axis=1);s,ds=radial_switch(distances[:-1],r0,power)
    members=distances[:-1]<=cut+tol
    if (distances[:-1]<1e-8).any():raise ValueError('Candidate donor overlaps Mg')
    counts={g:0 for g in GROUPS};smooth={g:0. for g in GROUPS};near=[];all_close=[]
    for k,i in enumerate(donor_indices):
        g=registry.groups[i];counts[g]+=int(members[k]);smooth[g]+=float(s[k])
        if distances[k]<=export+tol:
            near.append({'atom_key':registry.keys[i],'index0_in_registry':int(i),'group':g,'distance_A':float(distances[k]),
                         'inside_hard_cutoff':bool(members[k]),'switch_weight':float(s[k]),'switch_radial_derivative_per_A':float(ds[k])})
        if members[k]:all_close.append(registry.keys[i])
    conditions={'Pi_separated':bool(distances[-1]>=pi_threshold-tol),
        'no_Pi_donors':counts['pi']==0,'one_terminal_beta':counts['gdp_beta_terminal']==1,
        'no_other_GDP_donors':sum(counts[g] for g in GROUPS if g.startswith('gdp_') and g!='gdp_beta_terminal')==0,
        'Ser17_present':counts['ser17']==1,'Thr35_absent':counts['thr35']==0,
        'four_water_oxygens':counts['water']==4,'no_unexpected_donors':counts['unexpected']==0}
    return {'schema_version':SCHEMA_VERSION,'registry_fingerprint':registry.fingerprint,
        'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        'hard_cutoff_A':cut,'boundary_tolerance_A':tol,'hard_donor_counts':counts,'total_hard_donors':sum(counts.values()),
        'smooth_coordination':smooth,'smooth_scope':'one minimum-image contribution per candidate atom, not a sum over periodic replicas',
        'MgP_A':float(distances[-1]),'donors_within_export_radius':near,'hard_donor_keys':all_close,
        'octahedral_angle_diagnostic':octahedral_angles(displacement[:-1][members]),
        'composition_conditions':conditions,'candidate_composition_match':all(conditions.values()),
        'canonical_product_gate':None,'canonical_product_gate_status':'unavailable_reference_calibration_required',
        'missing_reference_checks':['Mg_position_in_aligned_reference','GDP_pose','protein_structure','calibrated_geometry_tolerances'],
        'persistence_assessed':False,'historical_gate_recomputed':False}


def measure_openmm_state(state,registry,config,coordinate_keys):
    """Read-only unit adapter. Caller supplies verified topology keys in State atom order."""
    from openmm import unit
    p=np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom))
    b=np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom))
    return measure_frame(p,b,registry,config,coordinate_keys)
