"""Additional manuscript/SI replacements from recoverable source evidence."""
import re
import numpy as np
from common import ROOT,BUNDLE,SCRATCH,load_npz,read_json,write_csv,write_json

def boxes(ax,labels):
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    ys=np.linspace(.86,.14,len(labels))
    for i,(y,label) in enumerate(zip(ys,labels)):
        ax.text(.5,y,label,ha='center',va='center',fontsize=10,
                bbox={'boxstyle':'round,pad=.65','facecolor':'#edf4fa','edgecolor':'#3278a8'})
        if i<len(ys)-1:ax.annotate('',(.5,ys[i+1]+.045),(.5,y-.045),arrowprops={'arrowstyle':'->','color':'#3278a8'})

def run(out):
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,5))
    boxes(axs[0],['Collect expert state/action examples','Fit policy by BC; DAgger where configured','Evaluate explicit Gaussian-bias actions','Record every trajectory and operational outcome'])
    boxes(axs[1],['Analytical: target attainment and static-model current','Ras: Pi displacement and all-donor chemistry','Separate forcing from bias-off persistence','Retain failures; qualify incomplete evidence'])
    fig.suptitle('Study workflow and evidence checks');fig.tight_layout();fig.savefig(out/'corrected/Figure_1_workflow.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    boxes(ax,['At step t: state s(t), previous action a(t−1), previous reward r(t−1)',
      'Separate linear projections, summed per timestep + positional embedding',
      'Causal Transformer encoder: d_model=64, 4 heads, 2 layers (v1 defaults)',
      'Read last valid timestep representation',
      'tanh action-mean head → normalized action → physical Gaussian parameters'])
    fig.text(.5,.015,'v1 source: src/agents.py. A value head and learned log-std also exist; their presence does not establish PPO training.\nRas collector uses greedy action means. Historical checkpoint architecture binding still requires verification.',ha='center',fontsize=8)
    fig.suptitle('Transformer v1 computational path (current source defaults)');fig.savefig(out/'corrected/Figure_S2_v1_architecture.png',dpi=220);plt.close(fig)
    d=load_npz(SCRATCH/'ras_pathway_conservation/data/pathways.npz')
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for seed,tr in zip(d['seeds'],d['trajs']):
        t=np.asarray(tr,float);special=int(seed)==40013
        for j,ax in enumerate(axs):ax.plot(np.arange(len(t)),t[:,j],color='#D55E00' if special else '#0072B2',alpha=1 if special else .25,lw=1.8 if special else .8)
    for j,(ax,y,thr) in enumerate(zip(axs,['Mg–P (Å)','Mg–O3B (Å)','Continuous water CN'],[7.4,4.5,2.8])):
        ax.axhline(thr,color='gray',ls='--',lw=.8);ax.set(xlabel='Action index (0 = initial)',ylabel=y)
    axs[2].plot([],[],color='#D55E00',label='seed 40013');axs[2].plot([],[],color='#0072B2',label='other 14 saved paths');axs[2].legend(fontsize=8)
    fig.suptitle('All 15 learned two-CV paths; unequal stopping times retained')
    fig.tight_layout();fig.savefig(out/'corrected/Figure_S5_individual_paths.png',dpi=220);plt.close(fig)
    # Recover observed coordinates without executing the historical causal interpretation.
    fig,axs=plt.subplots(1,2,figsize=(11,4));rows=[]
    for name,filename,total,color in [('A','long_run.log',40,'#555555'),('C','long_run_matched.log',60,'#D55E00')]:
        text=(ROOT/'figures'/filename).read_text()
        hits=re.findall(rf'\[\s*(\d+)/{total}\] CV1=\s*([\d.]+)\s+CV2=\s*([\d.]+)\s+t=\s*([\d.]+) ps',text)
        if not hits:raise ValueError('No expected deposition log records: '+filename)
        z=np.array(hits,float)
        axs[0].plot(z[:,0],z[:,1],color=color,label=f'{name}: {filename}');axs[1].plot(z[:,3],z[:,1],color=color)
        for a,cv1,cv2,time in z:rows.append({'protocol':name,'source':filename,'deposit_index':int(a),'time_ps':time,'MgP_A':cv1,'quantity':'logged post-action value'})
    d=load_npz(ROOT/'protein_trajs_clipped.npz')
    for j,t in enumerate([x for x in d['trajs'] if x['policy']=='hand']):
        cv=np.asarray(t['cv'],float);fpa=20;n=len(cv)//fpa
        a=np.arange(1,n+1);v=np.array([cv[k*fpa:(k+1)*fpa].mean() for k in range(n)])
        axs[0].plot(a,v,color='#0072B2',alpha=.6,label='B: collector block means' if j==0 else None)
        axs[1].plot(a*2,v,color='#0072B2',alpha=.6)
        for aa,vv in zip(a,v):rows.append({'protocol':f'B{j}','source':'protein_trajs_clipped.npz','deposit_index':int(aa),'time_ps':float(aa*2),'MgP_A':vv,'quantity':'20-frame mean; 2 ps/deposit from archived plot assumption, not independently bound runtime config'})
    axs[0].set(xlabel='Deposit index',ylabel='Mg–P (Å)');axs[1].set(xlabel='Time (ps; protocol B inferred)',ylabel='Mg–P (Å)');axs[0].legend(fontsize=7)
    fig.suptitle('Legacy protocol illustration: mixed measurements, no isolated rate effect')
    fig.tight_layout();fig.savefig(out/'corrected/Figure_S12_legacy_protocols.png',dpi=220);plt.close(fig)
    write_csv(out/'tables/Figure_S12_legacy_values.csv',rows)
    # Baseline aggregate evidence: deliberately not invented per-replicate uncertainty.
    folder=ROOT/'shared_and_support/transformer_1d_benchmark/data';rows=[]
    for method,filename in [('metadynamics','metad_iterative_1d.json'),('MFPT model optimizer','mfptopt_iterative_1d.json')]:
        for r in read_json(folder/filename):rows.append({'method':method,'source':str((folder/filename).relative_to(ROOT)),
          'amplitude_kJ_mol':r['amp'],'deposition_interval_steps':r['freq'],'reach_rate':r['reach_rate'],
          'reported_restart_estimator_steps':r['honest_mfpt'],'reported_peak_bias_kJ_mol':r['peak_bias_kJ'],
          'uncertainty':'not recoverable from these aggregate records alone'})
    write_csv(out/'tables/Table_S1_baseline_aggregate_evidence.csv',rows)
    import pandas as pd
    df=pd.read_csv(BUNDLE/'data/ras_100ns_rep00.csv');rows=[]
    tests={'Pi_ge_7p4_A':df.MgP>=7.4,'O2B_lt_3_A':df.MgO2B<3,'O3B_ge_3_A':df.MgO3B>=3,
           'Ser17_lt_3_A':df.MgSer17<3,'Thr35_ge_3_A':df.MgThr35>=3,'Thr35_ge_4_A':df.MgThr35>=4,
           'reported_integer_waters_ge_4':df.water_CN>=4}
    for name,v in tests.items():rows.append({'criterion':name,'n_satisfying':int(v.sum()),'n_observations':len(v),'fraction':float(v.mean()),
        'source':'ras_100ns_rep00.csv','sampling':'100-ps coarse export, including time zero','scope':'selected contacts only; O1A/O1B unavailable in this time series'})
    write_csv(out/'tables/Table_S2_coarse_contact_diagnostics.csv',rows)
    write_json(out/'reports/coarse_log_limitations.json',{'n':len(df),'MgP_min_sampled_A':float(df.MgP.min()),
      'n_shell_equals_water_CN_all_rows':bool(np.array_equal(df.n_shell,df.water_CN)),
      'missing':'Full 50-ps DCD and donor audit; cannot compute O1A/O1B/motif occupancy from these columns.',
      'no_confidence_intervals_from_correlated_frames':True})
