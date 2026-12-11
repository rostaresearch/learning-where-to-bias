"""Document-only revision builder (6 Oct 2026 copy: reuses existing figures, adds Table S5 from the shell-repair pilot). Reads existing analyses; performs no MD/training.

Run with the bundled Python and task-local temporary plotting/PDF dependencies.
All outputs stay beside this file. Original manuscripts and research scripts are read-only.
"""
from pathlib import Path
import csv, json, re, shutil, hashlib, sys, types
from copy import deepcopy
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION, WD_ORIENT
LANDSCAPE={'figures_ms/Figure_4.png'}
WIDTHS={}   # 28 Oct: filled by build_20261028.py   # figures placed on their own landscape page (6 Oct 2026)
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/'reproducibility/runs/recovery_20260924_03'
BUNDLE=ROOT/'Paper A/Draft/Draft_by_Edina'
FIG=HERE/'figures';FIG.mkdir(exist_ok=True)
INPUTS={}
def track(p):
    p=Path(p);INPUTS[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def rows(p):
    with track(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(track(p).read_text(encoding='utf-8'))
def arr(data,key):return np.array([float(r[key]) for r in data])
def module(p):
    m=types.ModuleType(p.stem);m.__file__=str(p);exec(compile(track(p).read_text(),str(p),'exec'),m.__dict__);return m

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
 'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220,'pdf.fonttype':42})
BLUE='#176b96';ORANGE='#c45c12';PURPLE='#80549f'
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',facecolor='white');plt.close(fig)

def figures():
    fig,ax=plt.subplots(figsize=(8.0,3.3));ax.set_xlim(0,10);ax.set_ylim(0,4);ax.axis('off')
    def box(x,y,w,h,label):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06',facecolor='#f3f6f8',edgecolor=BLUE,lw=1))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=9)
    def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':BLUE,'lw':1.3})
    box(.1,2.85,2.4,.72,'Expert demonstrations\nBC / specified DAgger')
    box(3.65,2.85,2.7,.72,'Frozen policy\nMLP or Transformer')
    arrow((2.6,3.2),(3.55,3.2))
    box(.1,1.15,2.4,.75,'Observation:\nCVs + history')
    box(3.65,1.15,2.7,.75,'Gaussian action:\ncenter, width, height')
    box(7.45,1.15,2.4,.75,'MD segment under\naccumulated bias')
    arrow((2.6,1.53),(3.55,1.53));arrow((5,2.75),(5,2.0));arrow((6.45,1.53),(7.35,1.53))
    ax.plot([8.65,8.65,1.3,1.3],[1.05,.65,.65,1.03],color=BLUE,lw=1)
    arrow((1.3,.8),(1.3,1.08))
    ax.text(5,.12,'Evaluated separately: attainment, cost, static current, donor composition',ha='center',fontsize=9)
    save(fig,'Figure_1')

    s1=module(ROOT/'shared_and_support/scratch/transformer_1d_benchmark/code/surface_1d.py')
    s2=module(ROOT/'shared_and_support/scratch/transformer_2d_benchmark/code/surface.py')
    residence=rows(BUNDLE/'data/analytical_1d_residence_matched.csv');paths=rows(BUNDLE/'data/analytical_2d_representative_paths.csv')
    fig,axs=plt.subplots(2,2,figsize=(8,6),layout='constrained')
    xx=np.linspace(0,2*np.pi,500);axs[0,0].plot(xx,[s1.background_U(x) for x in xx],color=BLUE)
    axs[0,0].axvline(2,color='0.4',ls=':');axs[0,0].axvspan(5.,5.4,color=ORANGE,alpha=.2)
    axs[0,0].set(title='a  One-dimensional potential',xlabel='x (nm)',ylabel='Potential (kJ mol⁻¹)')
    centers=arr(residence,'x_center');width=(arr(residence,'x_right')-arr(residence,'x_left'))[0]
    for key,c,l in [('unbiased_time_fraction','0.65','Unforced control'),('rl_time_fraction',BLUE,'Learned policy')]:
        axs[0,1].bar(centers,arr(residence,key),width=width,alpha=.65,color=c,label=l)
    axs[0,1].set(title='b  Where the trajectories spend time',xlabel='x (nm)',ylabel='Fraction of MD steps');axs[0,1].legend()
    xs=np.linspace(0,9,150);X,Y=np.meshgrid(xs,xs);U=np.array([[s2.background_U(x,y) for x in xs] for y in xs])
    for j in (0,1):
        ax=axs[1,j];im=ax.contourf(X,Y,U,levels=25,cmap='viridis');ax.scatter(*s2.START,marker='s',c='white',edgecolor='black',s=28,zorder=5)
        ax.scatter(*s2.TARGET,marker='*',c='#ffde55',edgecolor='black',s=80,zorder=5)
        ax.set(xlabel='x (nm)',ylabel='y (nm)',xlim=(0,9),ylim=(0,9))
    axs[1,0].set_title('c  Two-dimensional potential');fig.colorbar(im,ax=axs[1,0],label='Potential (kJ mol⁻¹)',shrink=.85)
    for k,seed in enumerate(sorted({r['seed'] for r in paths},key=int)):
        r=[x for x in paths if x['seed']==seed];axs[1,1].plot(arr(r,'x_nm'),arr(r,'y_nm'),'-o',ms=1.8,lw=1,label=str(k+1))
    axs[1,1].set_title('d  Five learned-policy paths');axs[1,1].legend(title='Path',fontsize=7,loc='upper right')
    save(fig,'Figure_2')

    route=rows(RUN/'tables/route_model_TF_gentle_per_episode.csv');r40=[r for r in route if r['grid_n']=='40']
    fig,ax=plt.subplots(1,2,figsize=(8,3.1),layout='constrained');vals=arr(r40,'omega_static_final_bias')
    ax[0].scatter(arr(r40,'seed'),vals,color=BLUE);ax[0].axhline(vals.mean(),ls='--',color='0.3',label=f'Mean {vals.mean():.3f}')
    ax[0].set(title='a  Static overlap at N = 40',xlabel='Evaluation seed',ylabel='Current overlap ΩJ',ylim=(0,1));ax[0].legend()
    for seed in sorted({r['seed'] for r in route},key=int):
        rr=[r for r in route if r['seed']==seed];ax[1].plot(arr(rr,'grid_n'),arr(rr,'omega_static_final_bias'),color=BLUE,alpha=.22,lw=.8)
    means=[np.mean([float(r['omega_static_final_bias']) for r in route if r['grid_n']==str(n)]) for n in [30,40,50]]
    ax[1].plot([30,40,50],means,'o-',lw=2,color=ORANGE,label='Mean of same 20 biases');ax[1].legend()
    ax[1].set(title='b  Grid and boundary sensitivity',xlabel='Nodes per dimension N',ylabel='Current overlap ΩJ',ylim=(0,1),xticks=[30,40,50]);save(fig,'Figure_3')

    donors=rows(RUN/'tables/endpoint_all_donors_within_5A.csv')
    fig,axs=plt.subplots(1,2,figsize=(8,3.8),layout='constrained')
    for ax,structure,title in zip(axs,['endpoint_0.pdb','endpoint_0_100ns.pdb'],['a  Selected learned endpoint','b  100-ns endpoint']):
        rr=[r for r in donors if r['structure']==structure and float(r['distance_A'])<=2.6]
        labels=[];colors=[]
        for r in rr:
            water=r['group']=='water' or r['residue'] in ['HOH','TIP3','WAT']
            labels.append(('Water '+r['index0']) if water else (('GDP ' if r['residue']=='GDP' else r['residue']+r['resid']+' ')+r['atom']))
            colors.append(BLUE if water else ORANGE if r['residue']=='GDP' else PURPLE)
        vals=arr(rr,'distance_A');yy=np.arange(len(vals));ax.hlines(yy,0,vals,color='0.8',lw=1);ax.scatter(vals,yy,c=colors,s=35,zorder=3)
        for v,y in zip(vals,yy):ax.text(v+.05,y,f'{v:.3f}',va='center',fontsize=8)
        ax.axvline(2.6,color='0.4',ls='--',lw=1);ax.set(yticks=yy,yticklabels=labels,xlim=(0,3.05),xlabel='Mg–donor distance (Å)',title=title);ax.invert_yaxis()
    save(fig,'Figure_4')

    for source,target in [('Figure_5_all_paths.png','Figure_5.png'),('Figure_6_expert_paths.png','Figure_6.png'),
      ('Figure_S2_v1_architecture.png','Figure_S2.png'),('Figure_S5_individual_paths.png','Figure_S5.png'),
      ('Figure_S6_continuations.png','Figure_S6.png'),('Figure_S7_continuations.png','Figure_S7.png'),
      ('Figure_S8_precheck.png','Figure_S8.png'),('Figure_S12_legacy_protocols.png','Figure_S12.png')]:
        shutil.copy2(track(RUN/'corrected'/source),FIG/target)

    training=rows(RUN/'tables/n20_training_seed_endpoints.csv');rng=np.random.default_rng(20260925)
    fig,ax=plt.subplots(figsize=(7,3.2),layout='constrained')
    for i,(m,label) in enumerate([('mlp','MLP'),('tf_v1','Transformer v1'),('tf_v2','Transformer v2')]):
        vals=arr([r for r in training if r['method']==m],'final_success');boot=rng.choice(vals,(10000,len(vals)),replace=True).mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975]);ax.scatter(i+np.linspace(-.15,.15,len(vals)),vals,s=16,alpha=.7,color=BLUE)
        ax.errorbar(i,vals.mean(),yerr=[[vals.mean()-lo],[hi-vals.mean()]],fmt='D',color='black',capsize=5)
    ax.axhline(.82,color=ORANGE,ls='--',label='Expert reference 0.820 (n = 200)');ax.legend(loc='lower left')
    ax.set(xticks=range(3),xticklabels=['MLP','Transformer v1','Transformer v2'],ylabel='Final evaluation success fraction',ylim=(.5,1.0));save(fig,'Figure_S1')
    contrasts=rows(RUN/'tables/n20_architecture_contrasts.csv');fig,ax=plt.subplots(figsize=(7,2.8),layout='constrained')
    labels=['MLP − Transformer v1','MLP − Transformer v2','Transformer v1 − Transformer v2']
    for i,r in enumerate(contrasts):
        m=float(r['mean_difference']);lo=float(r['bootstrap95_low']);hi=float(r['bootstrap95_high']);ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='o',capsize=4,color=BLUE)
    ax.axvline(0,color='0.5',ls='--');ax.set(yticks=range(3),yticklabels=labels,xlabel='Difference in mean success fraction');ax.invert_yaxis();save(fig,'Figure_S3')
    ev=rows(RUN/'tables/Table_1_checkpoint_component.csv');fig,ax=plt.subplots(figsize=(7,2.9),layout='constrained')
    for i,r in enumerate(ev):
        m=float(r['rate']);lo=float(r['wilson95_low']);hi=float(r['wilson95_high']);ax.errorbar(i,m,yerr=[[m-lo],[hi-m]],fmt='o',capsize=5,color=BLUE)
        ax.text(i,m+.04,f"{r['successes']}/{r['n']}",ha='center')
    ax.set(xticks=range(3),xticklabels=['Primary BC','BC + one DAgger round','BC with revised expert'],ylabel='Joint-gate fraction',ylim=(0,1));save(fig,'Figure_S4')

    coarse=rows(BUNDLE/'data/ras_100ns_rep00.csv');t=arr(coarse,'time_ns')
    fig,axs=plt.subplots(2,2,figsize=(8,5.5),layout='constrained')
    axs[0,0].plot(t,arr(coarse,'MgP'),color=BLUE,lw=.75);axs[0,0].axhline(7.4,color='0.5',ls='--');axs[0,0].set(title='a  Phosphate separation',ylabel='Mg–P (Å)')
    for key,label,c in [('MgO2B','GDP O2B',BLUE),('MgO3B','GDP O3B',ORANGE)]:axs[0,1].plot(t,arr(coarse,key),label=label,lw=.75,color=c)
    axs[0,1].axhline(3,color='0.4',ls='--');axs[0,1].legend();axs[0,1].set(title='b  Logged GDP donors',ylabel='Distance (Å)')
    for key,label,c in [('MgSer17','Ser17',BLUE),('MgThr35','Thr35',PURPLE)]:axs[1,0].plot(t,arr(coarse,key),label=label,lw=.75,color=c)
    for cut in [3,4]:axs[1,0].axhline(cut,color='0.5',ls='--',lw=.8)
    axs[1,0].legend();axs[1,0].set(title='c  Protein contacts',ylabel='Distance (Å)')
    axs[1,1].step(t,arr(coarse,'water_CN'),where='mid',color=BLUE,lw=.9);axs[1,1].set(title='d  Integer water count from log',ylabel='Waters within 3 Å',ylim=(0,4.5),yticks=range(5))
    for ax in axs.flat:ax.set_xlabel('Time (ns)')
    save(fig,'Figure_S9')
    rmsd=rows(BUNDLE/'data/ras_100ns_rmsd.csv');rmsf=rows(BUNDLE/'data/ras_100ns_rmsf.csv')
    fig,axs=plt.subplots(2,2,figsize=(8,5.5),layout='constrained');t=arr(rmsd,'time_ns')
    axs[0,0].plot(t,arr(rmsd,'core_ca_rmsd_A'),lw=.6,color=BLUE);axs[0,0].set(title='a  Restrained core',ylabel='Cα RMSD (Å)')
    for key,label in [('ploop_ca_rmsd_A','P-loop'),('switchI_ca_rmsd_A','Switch I'),('switchII_ca_rmsd_A','Switch II')]:axs[0,1].plot(t,arr(rmsd,key),lw=.6,label=label)
    axs[0,1].legend();axs[0,1].set(title='b  Local groups after core alignment',ylabel='Cα RMSD (Å)')
    axs[1,0].plot(t,arr(rmsd,'gdp_heavy_rmsd_A'),lw=.6,color=ORANGE);axs[1,0].set(title='c  GDP after core alignment',ylabel='Heavy-atom RMSD (Å)')
    axs[1,1].plot(arr(rmsf,'residue'),arr(rmsf,'rmsf_A'),lw=.8,color=PURPLE)
    for lo,hi in [(12,20),(30,40),(60,76)]:axs[1,1].axvspan(lo,hi,color='0.75',alpha=.25)
    axs[1,1].set(title='d  Per-residue fluctuations',xlabel='Ras residue',ylabel='Cα RMSF (Å)')
    for ax in [axs[0,0],axs[0,1],axs[1,0]]:ax.set_xlabel('Time (ns)')
    save(fig,'Figure_S10')
    events=rows(RUN/'tables/expert_directional_events.csv');fig,axs=plt.subplots(1,3,figsize=(8,3.1),layout='constrained')
    for ax,ev in zip(axs,['Pi displacement','O3B exclusion','Water CN increase']):
        mat=np.full((5,3),np.nan)
        for r in events:
            if r['event']==ev and r['status']=='observed':mat[int(r['seed'])-30000,int(r['persistence_saved_points'])-1]=float(r['index'])
        im=ax.imshow(np.ma.masked_invalid(mat),cmap='Blues',vmin=0,vmax=45,aspect='auto')
        for i in range(5):
            for j in range(3):ax.text(j,i,'—' if np.isnan(mat[i,j]) else str(int(mat[i,j])),ha='center',va='center',color='black' if np.isnan(mat[i,j]) or mat[i,j]<26 else 'white')
        ax.set(xticks=range(3),xticklabels=[1,2,3],yticks=range(5),yticklabels=range(30000,30005),title=ev,xlabel='Consecutive saved observations')
    axs[0].set_ylabel('Expert seed');save(fig,'Figure_S11')

def table_data():
    T={}
    T['TABLE_1']=[['Condition','n','Pi ≥7.4 Å','O3B ≥4.5 Å','Cw ≥2.8','Joint gate (95% CI)'],
     ['A  Checkpoint evaluation — final-record criteria','','','','',''],
     ['Primary BC','40','40/40','40/40','31/40','0.775 (0.625–0.877)'],
     ['BC + one DAgger round','40','40/40','40/40','27/40','0.675 (0.520–0.799)'],
     ['BC with revised expert','40','40/40','40/40','29/40','0.725 (0.572–0.839)'],
     ['B  Separate actuator ablation — any-time criteria','','','','',''],
     ['Two coordinates; primary BC','15','15/15','15/15','14/15','0.933 (0.702–0.988)'],
     ['One coordinate; same BC, second amplitude zero','5','5/5','0/5','1/5','0.200 (0.036–0.624)']]
    T['TABLE_2']=[['Structure or reference','GDP donors','Protein donors','Pi donor','Waters','Total'],
     ['Supplied reactant','O2B (β)','Ser17, Thr35','O2','2','6'],
     ['Selected learned endpoint','O1A (α)','Ser17, Thr35','None','3','6'],
     ['100-ns endpoint','O1A (α), O1B/O2B (β)','Ser17','None','2','6'],
     ['GDP reference motif','One eligible β oxygen','Ser17','None','4','6']]
    T['TABLE_S1']=[['Hill setting','Method','Reached','Cost (steps)','Median peak bias (kJ/mol)'],
     ['8','Model-based MFPT optimizer','20/20','4,503','62'],['8','Imitation policy','20/20','5,680','79'],['8','At-particle deposition','40/40','6,720','109'],
     ['20','Model-based MFPT optimizer','20/20','2,327','75'],['20','Imitation policy','18/20','7,644','40'],['20','At-particle deposition','39/40','10,407','147']]
    s2=module(ROOT/'shared_and_support/scratch/transformer_2d_benchmark/code/surface.py')
    T['TABLE_S3']=[['i','A/41.84','μx','μy','σx','σy']]+[[str(i+1)]+[f'{v:.3g}' for v in [s2._A_I[i]/41.84,s2._X0_I[i],s2._Y0_I[i],s2._SX_I[i],s2._SY_I[i]]] for i in range(9)]
    co=rows(BUNDLE/'data/ras_100ns_rep00.csv');last=co[-1]
    specs=[('Mg–P','MgP','≥7.4',lambda x:x>=7.4),('Mg–O2B','MgO2B','<3.0',lambda x:x<3),('Mg–O3B','MgO3B','≥3.0',lambda x:x>=3),('Mg–O3B','MgO3B','≥4.5',lambda x:x>=4.5),('Mg–Ser17','MgSer17','<3.0',lambda x:x<3),('Mg–Thr35','MgThr35','≥3.0',lambda x:x>=3),('Mg–Thr35','MgThr35','≥4.0',lambda x:x>=4),('Water count','water_CN','≥4 waters',lambda x:x>=4)]
    T['TABLE_S2']=[['Observable','Final','Unit','Criterion','Records','Fraction (%)']]
    for label,key,criterion,fn in specs:
        n=int(sum(fn(float(r[key])) for r in co));T['TABLE_S2'].append([label,f'{float(last[key]):.3f}' if key!='water_CN' else str(int(float(last[key]))),'Å' if key!='water_CN' else 'count',criterion,f'{n}/{len(co)}',f'{100*n/len(co):.2f}'])
    ev=rows(RUN/'tables/expert_directional_events.csv');eventnames=['Pi displacement','O3B exclusion','Water CN increase','O2B contact departure','Water CN decrease to <=1.5']
    T['TABLE_S4']=[['Expert seed','Pi displacement','O3B exclusion','Cw increase','O2B departure','Cw decrease ≤1.5']]
    for seed in range(30000,30005):
        row=[str(seed)]
        for event in eventnames:
            r=next(r for r in ev if r['seed']==str(seed) and r['event']==event and r['persistence_saved_points']=='1')
            row.append(r['index'] if r['status']=='observed' else '—')
        T['TABLE_S4'].append(row)
    T['TABLE_S6']=[['CV','Height','Width','Offset','Expert action'],
     ['CV1 Mg–P','1–8','0.3–1.0','−1.5 to 1.5','5 kcal, 0.6 Å, −0.6 Å until Mg–P ≥ 13.5 Å; then minimum height, offset 0'],
     ['CV2 donor term','1–12','0.10–0.50','−1.0 to 1.0','12 kcal, 0.30, +0.30 when CV2 > 0.3; else 6 kcal, 0.25, +0.40'],
     ['CV3 Mg–Thr35','1–6','0.3–1.0','−1.5 to 1.0','4 kcal, 0.6 Å, −0.6 Å until 4.5 Å; then 1 kcal, 0.5 Å, +1.0 Å']]
    pol=json.loads((HERE/'policy_summary.json').read_text())
    T['TABLE_3']=[['Policy','Seed','Reached','Actions','First shell','Local','Full','Mg–P (Å)']]
    for name in ('BC','DAgger'):
        for e in pol.get(name,[]):
            f=lambda v:'—' if v is None else f'{v:.2f}'
            T['TABLE_3'].append([name,str(e['seed']),'yes' if e['reached'] else 'no',str(e['T']),f(e['off_first_shell']),f(e['off_local']),f(e['off_full']),'—' if e['off_MgP_median'] is None else f"{e['off_MgP_median']:.1f}"])
    pilot=ROOT/'reproducibility/runs/shell_repair_pilot_20261005_01'
    ev={r['run']:r for r in js(pilot/'final_evaluation.json')}
    names={'B0':'B0 (wall only)','P':'P (protein-only)','PG':'PG (P + GDP)','EW':'EW (direct shell)'}
    order=sorted(ev,key=lambda n:(['B0','P','PG','EW'].index(ev[n]['arm']),['learned_0','learned_1','endpoint_100ns'].index(ev[n]['start']),ev[n]['seed']))
    T['TABLE_S5']=[['Arm','Start','Seed','Formed','Bias-off (ps)','Local','Full','Final donors']]
    for n in order:
        r=ev[n];parts=r['late_signature'].split(',');nw=parts.count('W')
        lig=[x.replace('GDP167:','').replace('SER17:OG','Ser17').replace('THR35:OG1','Thr35') for x in parts if x!='W']
        T['TABLE_S5'].append([names[r['arm']],r['start'],str(r['seed']),'yes' if r['formation_local'] else 'no',str(r['off_ps']),f"{r['off_local_fraction']:.2f}",f"{r['off_full_fraction']:.2f}",', '.join(lig)+f', {nw} W'])
    return T

def references():
    original=js(HERE/'source_extraction.json');refs=[r['text'] for r in original if r['type']=='p' and 114<=int(r['id'][1:])<=156]
    # Retain only cited sources; corrected author lists use primary publisher/author records.
    corrections={
      'Badaoui,':'Badaoui, M.; Buigues, P. J.; Berta, D.; Mandana, G. M.; Gu, H.; Földes, T.; Dickson, C. J.; Hornak, V.; Kato, M.; Molteni, C.; Parsons, S.; Rosta, E. Combined Free-Energy Calculation and Machine Learning Methods for Understanding Ligand Unbinding Kinetics. Journal of Chemical Theory and Computation 2022, 18, 2543–2555. https://doi.org/10.1021/acs.jctc.1c00924.',
      'Lee,':'Lee, H.; Turilli, M.; Jha, S.; Bhowmik, D.; Ma, H.; Ramanathan, A. DeepDriveMD: Deep-Learning Driven Adaptive Molecular Simulations for Protein Folding. In 2019 IEEE/ACM Third Workshop on Deep Learning on Supercomputers; IEEE, 2019; pp 12–19. https://doi.org/10.1109/DLS49591.2019.00007.',
      'Srinivasu,':'Srinivasu, B. Y.; Damerla, T. S.; Stec, A.; Zhou, Z.; Engen, J. R.; Westover, K. D.; Wales, T. E. Magnesium as a Conformational Gatekeeper of KRAS: Structural Dynamics and Therapeutic Implications. Protein Science 2026, 35, e70681. https://doi.org/10.1002/pro.70681.'}
    extra=[
     'Metzner, P.; Schütte, C.; Vanden-Eijnden, E. Transition Path Theory for Markov Jump Processes. Multiscale Modeling & Simulation 2009, 7, 1192–1219. https://doi.org/10.1137/070699500.',
     'Falkner, S.; Schwierz, N. Kinetic Pathways of Water Exchange in the First Hydration Shell of Magnesium: Influence of Water Model and Ionic Force Field. Journal of Chemical Physics 2021, 155, 084503. https://doi.org/10.1063/5.0060896.',
     'Grotz, K. K.; Cruz-León, S.; Schwierz, N. Optimized Magnesium Force Field Parameters for Biomolecular Simulations with Accurate Solvation, Ion-Binding, and Water-Exchange Properties. Journal of Chemical Theory and Computation 2021, 17, 2530–2540. https://doi.org/10.1021/acs.jctc.0c01281.',
     'Rohrer, M.; Prisner, T. F.; Brügmann, O.; Käss, H.; Spoerner, M.; Wittinghofer, A.; Kalbitzer, H. R. Structure of the Metal–Water Complex in Ras·GDP Studied by High-Field EPR Spectroscopy and ³¹P NMR Spectroscopy. Biochemistry 2001, 40, 1884–1889. https://doi.org/10.1021/bi002164y.',
     'Schwierz, N. Kinetic Pathways of Water Exchange in the First Hydration Shell of Magnesium. Journal of Chemical Physics 2020, 152, 224106. https://doi.org/10.1063/1.5144258.',
     'Scheffzek, K.; Ahmadian, M. R.; Kabsch, W.; Wiesmüller, L.; Lautwein, A.; Schmitz, F.; Wittinghofer, A. The Ras-RasGAP Complex: Structural Basis for GTPase Activation and Its Loss in Oncogenic Ras Mutants. Science 1997, 277, 333–338. https://doi.org/10.1126/science.277.5324.333.',
     'Vetter, I. R.; Wittinghofer, A. The Guanine Nucleotide-Binding Switch in Three Dimensions. Science 2001, 294, 1299–1304. https://doi.org/10.1126/science.1062023.']
    text=(HERE/'manuscript_revised.md').read_text(encoding='utf-8');out=[]
    for ref in refs+extra:
        for key,value in corrections.items():
            if ref.startswith(key):ref=value;break
        author=ref.split(',')[0];year=re.search(r'\b(19|20)\d{2}\b',ref)
        mentions=re.findall(re.escape(author) + r'(?: et al\.)?(?: and [\wÀ-ÿ-]+)?(?:, |\s*\()(\d{4}(?:,\s*\d{4})*)',text)
        if year and any(year.group() in mention for mention in mentions):out.append(ref)
    return sorted(out,key=lambda s:s.casefold())

def setfont(run,size=11,bold=None):
    run.font.name='Times New Roman';run.font.size=Pt(size);run.font.color.rgb=RGBColor(0,0,0)
    if bold is not None:run.bold=bold
def setup(doc):
    sec=doc.sections[0];sec.page_width=Inches(8.27);sec.page_height=Inches(11.69)
    sec.top_margin=sec.bottom_margin=Inches(.72);sec.left_margin=sec.right_margin=Inches(.78)
    for name,size in [('Normal',11),('Title',17),('Heading 1',13),('Heading 2',11.5),('Caption',9.5)]:
        st=doc.styles[name];st.font.name='Times New Roman';st.font.size=Pt(size);st.font.color.rgb=RGBColor(0,0,0)
        st.paragraph_format.space_after=Pt(7);st.paragraph_format.line_spacing=1.1
    doc.styles['Normal'].paragraph_format.widow_control=True
    doc.styles['Title'].font.bold=True
    doc.styles['Caption'].font.bold=False
    doc.styles['Caption'].font.italic=False
    for st in doc.styles:
        for border in st._element.xpath('.//w:pBdr'):border.getparent().remove(border)
    for name in ['Heading 1','Heading 2']:
        doc.styles[name].font.bold=True;doc.styles[name].paragraph_format.space_before=Pt(11);doc.styles[name].paragraph_format.keep_with_next=True
    fp=sec.footer.paragraphs[0];fp.alignment=WD_ALIGN_PARAGRAPH.CENTER
    run=fp.add_run();setfont(run,9);fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');run._r.addnext(fld)
    doc.core_properties.title='A Learned Bias Policy Couples Phosphate Release with Reorganization of the Mg Coordination Shell in Ras'
    doc.core_properties.author='Arash Ghahraman; Qingying Wang; Edina Rosta'

def add_table(doc,data,key):
    table=doc.add_table(rows=1,cols=len(data[0]));table.alignment=WD_TABLE_ALIGNMENT.CENTER;table.autofit=False
    widths={
      'TABLE_1':[1.9,.36,.68,.77,.64,1.36], 'TABLE_2':[1.5,1.56,1.3,.58,.52,.45],
      'TABLE_S1':[.55,2.3,.65,1.0,1.21], 'TABLE_S2':[1.04,.60,.49,1.01,.88,1.05],
      'TABLE_S3':[.45,.9,1,1,1,1], 'TABLE_S4':[.65,1.04,1.04,1.03,1.03,1.12],
      'TABLE_S5':[1.25,1.05,.42,.58,.68,.5,.5,1.62], 'TABLE_3':[.8,.6,.7,.7,.9,.7,.7,.9], 'TABLE_S6':[1.15,.6,.75,.95,3.2]}
    widths=WIDTHS.get(key) or widths[key]   # 28 Oct: per-table widths set by build_20261028.py
    for col,w in zip(table.columns,widths):col.width=Inches(w)
    for cell,w in zip(table.rows[0].cells,widths):cell.width=Inches(w)
    for j,h in enumerate(data[0]):table.rows[0].cells[j].text=h
    for values in data[1:]:
        cells=table.add_row().cells
        for cell,w in zip(cells,widths):cell.width=Inches(w)
        if key=='TABLE_1' and values[0].startswith(('A  ','B  ')):
            merged=cells[0].merge(cells[-1]);merged.text=values[0]
        else:
            for c,v in zip(cells,values):c.text=str(v)
    for ri,row in enumerate(table.rows):
        trpr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trpr.append(cant)
        if ri==0:trpr.append(OxmlElement('w:tblHeader'))
        group=key=='TABLE_1' and ri in [1,5]
        for ci,cell in enumerate(row.cells):
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pr=cell._tc.get_or_add_tcPr();marg=OxmlElement('w:tcMar')
            for edge in ['top','bottom','left','right']:
                e=OxmlElement('w:'+edge);e.set(qn('w:w'),'80');e.set(qn('w:type'),'dxa');marg.append(e)
            pr.append(marg);sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E6EDF2' if ri==0 else 'F1F1F1' if group else 'FFFFFF');pr.append(sh)
            borders=OxmlElement('w:tcBorders')
            for edge in ['top','left','bottom','right']:
                e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
            pr.append(borders)
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(1);p.paragraph_format.line_spacing=1.05
                p.paragraph_format.keep_with_next=ri<len(table.rows)-1
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if ci==0 or group else WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:setfont(run,9,bold=ri==0 or group)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)

def mathpara(doc,text):
    p=doc.add_paragraph();p.paragraph_format.keep_together=True;p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    om=OxmlElement('m:oMathPara');eq=OxmlElement('m:oMath')
    def mr(value):
        r=OxmlElement('m:r');t=OxmlElement('m:t');t.text=value;r.append(t);return r
    for i,part in enumerate(text.split('Ω_J')):
        if i:
            sub=OxmlElement('m:sSub');base=OxmlElement('m:e');base.append(mr('Ω'));low=OxmlElement('m:sub');low.append(mr('J'));sub.append(base);sub.append(low);eq.append(sub)
        if part:eq.append(mr(part))
    om.append(eq);p._p.append(om)

def build_doc(mdname,outname,tables,refs):
    doc=Document();setup(doc);raw=(HERE/mdname).read_text(encoding='utf-8');blocks=raw.strip().split('\n\n');expanded=[]
    restore=False
    def orient(landscape):
        prev=doc.sections[-1];sec=doc.add_section(WD_SECTION.NEW_PAGE)
        w,h=prev.page_width,prev.page_height
        sec.orientation=WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
        sec.page_width,sec.page_height=(max(w,h),min(w,h)) if landscape else (min(w,h),max(w,h))
        for a in ('left_margin','right_margin','top_margin','bottom_margin'):setattr(sec,a,getattr(prev,a))
    for block in blocks:
        block=block.strip()
        if block.startswith('# '):p=doc.add_paragraph(block[2:],style='Title')
        elif block.startswith('### '):p=doc.add_paragraph(block[4:],style='Heading 2')
        elif block.startswith('## '):p=doc.add_paragraph(block[3:],style='Heading 1')
        elif block.startswith('!['):
            path=HERE/re.search(r'\]\((.*?)\)',block).group(1);p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next=True
            from PIL import Image
            rel=re.search(r'\]\((.*?)\)',block).group(1)
            if rel in LANDSCAPE and 'manuscript' in mdname:
                p._p.getparent().remove(p._p);orient(True);restore=True
                p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
            with Image.open(path) as im:w,h=im.size
            width=min(9.35 if restore else 6.65,w/300)   # native printed size: figures are drawn at 300 dpi
            p.add_run().add_picture(str(path),width=Inches(width))
        elif block.startswith('[[TABLE_'):
            key=block[2:-2];add_table(doc,tables[key],key)
            mdrows=['| '+' | '.join(r)+' |' for r in tables[key]];mdrows.insert(1,'| '+' | '.join(['---']*len(tables[key][0]))+' |');expanded.append('\n'.join(mdrows));continue
        elif block=='[[REFERENCES]]':
            for ref in refs:
                p=doc.add_paragraph(ref);p.paragraph_format.space_after=Pt(5)
                for r in p.runs:setfont(r,10)
            expanded.extend(refs);continue
        elif block.startswith('$$'):mathpara(doc,block[2:-2])
        else:
            caption=bool(re.match(r'^(?:Figure S?\d+|Table S?\d+)(?:\.| notes\.)',block))
            p=doc.add_paragraph(block,style='Caption' if caption else 'Normal')
            if caption:
                p.paragraph_format.keep_together=True
                p.paragraph_format.keep_with_next=block.startswith('Table') and 'notes.' not in block[:20]
            for r in p.runs:setfont(r,9.5 if caption else 11)
            if caption and restore and block.startswith('Figure'):
                orient(False);restore=False
        expanded.append(block)
    out=HERE/outname;doc.save(out)
    (HERE/(Path(mdname).stem+'_complete.md')).write_text('\n\n'.join(expanded)+'\n',encoding='utf-8')
    return {'file':out.name,'paragraphs':len(doc.paragraphs),'tables':len(doc.tables),'images':len(doc.inline_shapes),'words':len(' '.join(p.text for p in doc.paragraphs).split())}

def main():
    for n in ['manuscript_JCIM.docx','supporting_information_JCIM.docx']:track(ROOT/'Paper A'/n)
    for n in ['FINAL_SCIENTIFIC_REVIEW_manuscript_JCIM_2026-09-24.md','ISSUE_RESOLUTION_PLAN_SCRIPTS_AND_MANUSCRIPT_2026-09-24.md']:track(ROOT/'Paper A'/n)
    for p in (ROOT/'Paper A/Draft/Revise_by_Edina').glob('*.md'):track(p)
    track(ROOT/'reproducibility/issue_resolution_register.csv')
    tables=table_data();refs=references()   # figures reused from figures/ (copied from 25 Sep + pilot figures)
    (HERE/'tables_and_references.json').write_text(json.dumps({'tables':tables,'references':refs},ensure_ascii=False,indent=2),encoding='utf-8')
    results=[build_doc('manuscript_revised.md','manuscript_JCIM_20261018.docx',tables,refs),build_doc('supporting_information_revised.md','supporting_information_JCIM_20261018.docx',tables,refs)]
    changed=[p for p,h in INPUTS.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    if changed:raise RuntimeError('Source input changed: '+str(changed))
    (HERE/'revision_provenance.json').write_text(json.dumps({'inputs_sha256':INPUTS,'unchanged_input_count':len(INPUTS),'outputs':results,'new_MD':True,'new_training':True,'new_results_source':['reproducibility/runs/shell_repair_pilot_20261005_01','reproducibility/runs/memory_ablation_20261005_01'],'figure_scope':'25 Sep figures unchanged; Figures 7-9 and S13-S19 from the pilot and memory-ablation analyses; no forced water-count changes.'},indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
