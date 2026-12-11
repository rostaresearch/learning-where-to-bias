"""All O/N/S endpoint screen using recovered PDB boxes. No molecular dynamics."""
from pathlib import Path
import numpy as np
from common import ROOT, SCRATCH, sha, write_csv, write_json, minimum_image

EXPECTED = {'endpoint_0.pdb': '425632203ffa429e2cf0bbd2eec549f7dd92351615a1a08f2ea1ea5a3b45c5c8',
            'endpoint_0_100ns.pdb': '957289401d533be7c965140bede6953c83a16306503a969e63058686a1be60cf'}

def parse_pdb(path):
    atoms, xyz, box = [], [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith('CRYST1'):
            box = np.array([float(line[6:15]), float(line[15:24]), float(line[24:33])])
            angles = [float(line[33:40]), float(line[40:47]), float(line[47:54])]
            if not np.allclose(angles, 90): raise ValueError('Triclinic PDB requires triclinic MIC')
        if line.startswith(('ATOM  ', 'HETATM')):
            name = line[12:16].strip(); element = line[76:78].strip().upper()
            if not element: raise ValueError('Missing element; do not guess donor element')
            atoms.append({'index0': len(atoms), 'serial': line[6:11].strip(), 'atom': name,
                          'residue': line[17:20].strip(), 'chain': line[21:22],
                          'resid': line[22:26].strip(), 'element': element})
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if box is None: raise ValueError('Missing PDB periodic box')
    return atoms, np.array(xyz), box

def atom_group(a):
    if a['residue'] in ('HOH', 'TIP3', 'WAT'): return 'water'
    if a['residue'] == 'GDP': return 'GDP'
    if a['residue'] in ('H2P', 'H2PO4', 'PI', 'PO4'): return 'Pi'
    return 'protein_or_other'

def run(out):
    import matplotlib.pyplot as plt
    directory = SCRATCH / 'codex_ras_figures_20260826'
    summaries, donor_rows = [], []
    fig = plt.figure(figsize=(11, 5))
    for k, name in enumerate(EXPECTED):
        path = directory / name
        if sha(path) != EXPECTED[name]: raise ValueError('Endpoint hash differs from Edina report: ' + name)
        atoms, xyz, box = parse_pdb(path)
        mg = [a['index0'] for a in atoms if a['element'] == 'MG']
        if len(mg) != 1: raise ValueError('Expected a unique Mg atom')
        mg = mg[0]; disp = minimum_image(xyz - xyz[mg], box)
        dist = np.linalg.norm(disp, axis=1)
        donors = [a for a in atoms if a['element'] in ('O','N','S')]
        selected = [a for a in donors if dist[a['index0']] <= 2.6]
        for cutoff in (2.4, 2.5, 2.6, 2.8, 3.0):
            ds = [a for a in donors if dist[a['index0']] <= cutoff]
            summaries.append({'structure': name, 'sha256': sha(path), 'cutoff_A': cutoff,
                'total_close_donors': len(ds), 'water_oxygens': sum(atom_group(a)=='water' for a in ds),
                'GDP_donors': [a['atom'] for a in ds if atom_group(a)=='GDP'],
                'other_donors': [f"{a['residue']}{a['resid']}:{a['atom']}" for a in ds if atom_group(a) not in ('GDP','water')],
                'box_A': box.tolist(), 'scope': 'one snapshot; not trajectory occupancy'})
        for a in donors:
            if dist[a['index0']] <= 5:
                donor_rows.append({'structure': name, **a, 'group': atom_group(a),
                    'distance_A': float(dist[a['index0']]), 'direct_distance_A': float(np.linalg.norm(xyz[a['index0']]-xyz[mg]))})
        ax = fig.add_subplot(1, 2, k+1, projection='3d')
        ax.scatter(0,0,0,s=95,c='green',label='Mg')
        for a in selected:
            x,y,z=disp[a['index0']]; color={'water':'#0072B2','GDP':'#D55E00'}.get(atom_group(a),'#8856a7')
            ax.plot([0,x],[0,y],[0,z],color='gray',lw=1)
            ax.scatter(x,y,z,s=45,c=color)
            label=f"water {a['serial']}" if atom_group(a)=='water' else f"{a['residue']}{a['resid']} {a['atom']}"
            ax.text(x*1.12,y*1.12,z*1.12,label,fontsize=7)
        ax.set(title=('Selected endpoint' if k==0 else '100-ns endpoint')+'\nAll donors within 2.6 Å',
               xlabel='Δx (Å)',ylabel='Δy (Å)',zlabel='Δz (Å)',xlim=(-3,3),ylim=(-3,3),zlim=(-3,3))
        ax.set_box_aspect((1,1,1))
    fig.suptitle('Snapshot audit: six donors does not imply the intended GDP motif',fontsize=11)
    fig.tight_layout();fig.savefig(out/'corrected/Figure_4_donor_audit.png',dpi=220);plt.close(fig)
    write_csv(out/'tables/endpoint_donor_sensitivity.csv',summaries)
    write_csv(out/'tables/endpoint_all_donors_within_5A.csv',donor_rows)
    # PSF is the authoritative local topology candidate, not proof of historical run binding.
    lines=(ROOT/'src/step3_input.psf').read_text().splitlines()
    ix=next(i for i,x in enumerate(lines) if '!NATOM' in x);n=int(lines[ix].split()[0])
    rows=[]
    for i,line in enumerate(lines[ix+1:ix+1+n]):
        a=line.split()
        if a[3] in ('GDP','H2PO4','MG') or (a[1]=='PROA' and a[2] in ('17','35')):
            rows.append({'index0':i,'segment':a[1],'resid':a[2],'residue':a[3],'atom':a[4],
                         'atom_type':a[5],'charge_e':float(a[6]),'mass_Da':float(a[7])})
    write_csv(out/'tables/model_atom_registry.csv',rows)
    pi=[r for r in rows if r['residue']=='H2PO4']
    result={'endpoint_hashes_verified':True,'summaries':summaries,'local_Pi_residue':'H2PO4',
            'local_Pi_charge_e':sum(x['charge_e'] for x in pi),
            'local_Pi_explicit_H_atoms':[x['atom'] for x in pi if x['mass_Da']<2],
            'topology_sha256':sha(ROOT/'src/step3_input.psf'),
            'T03_status':'endpoint audit reproduced; full DCD and dense-trajectory counts still unavailable',
            'T02_limit':'Current topology verified; historical preparation, force-field validation, and runtime binding remain open.'}
    write_json(out/'reports/structure_audit.json',result)
    return result
