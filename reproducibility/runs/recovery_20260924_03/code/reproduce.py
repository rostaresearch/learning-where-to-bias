"""One-command evidence recovery and figure rebuilding. Sources are never overwritten."""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import html
import importlib.metadata
import os
from pathlib import Path
import shutil
import sys
import types
sys.dont_write_bytecode=True
os.environ.setdefault('MPLBACKEND','Agg')
from common import ROOT,BUNDLE,SCRATCH,read_json,write_json,write_csv,sha,load_npz

def module(path):
    m=types.ModuleType('historical_plot');m.__file__=str(path)
    exec(compile(path.read_text(encoding='utf-8-sig'),str(path),'exec'),m.__dict__)
    return m

def inventory():
    paths=[]
    for folder,dirs,files in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in ('.git','.idea','.venv_reproduce','__pycache__','provenance','runs')
                 or (d=='runs' and Path(folder)!=ROOT/'reproducibility')]
        for name in files:
            p=Path(folder)/name
            if name.startswith('~$') or p.is_symlink():continue
            paths.append(p)
    return [{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(paths)]

def snapshot_docs(out,files):
    # This reviewed helper extracts image bytes and tables without Word or image editing.
    m=module(ROOT/'analysis/build_run_manifest.py')
    pics,tables=m.docx_inventory(ROOT,out,[{**r,'suffix':Path(r['path']).suffix.lower()} for r in files])
    write_json(out/'reports/document_images.json',pics);write_json(out/'tables/original_document_tables.json',tables)
    return pics,tables

def legacy_plots(out):
    # Stage original scripts and data so their path-relative writes remain inside this run.
    work=out/'historical/source_bundle';work.mkdir(parents=True)
    shutil.copytree(BUNDLE/'data',work/'data')
    (work/'figures').mkdir()
    for name in ['make_additional_figures.py','make_landscape_figure.py']:
        shutil.copy2(BUNDLE/name,work/name)
    for name in ['ras_overview.png','ras_reactant_active.png','ras_learned_active.png','ras_stable_active.png']:
        shutil.copy2(BUNDLE/'figures'/name,work/'figures'/name)
    m=module(work/'make_additional_figures.py');m.style()
    # Restrict archived object deserialization to numeric NumPy reconstruction.
    class NumpyProxy:
        def __getattr__(self,name):
            if name=='load': return lambda path,**kwargs:load_npz(path)
            import numpy as np
            return getattr(np,name)
    m.np=NumpyProxy()
    jobs=[('Figure 3','benchmark_tradeoff','benchmark_2d_tradeoff_clean.png','hard-coded summary redraw; selected MLP/raw regression remain missing'),
          ('Figure 4','ras_structure_story','ras_structural_story.png','composition from existing rendered panels; separate full-donor audit supplied'),
          ('Figure 5','cv_ablation','ras_cv_ablation.png','historical biased cohort; corrected all-path version supplied'),
          ('Figure 6','contact_order','ras_contact_order_clean.png','historical midpoint statistic; superseded by directional-event analysis'),
          ('Figure S1','analytical_n20','analytical_n20_clean.png','current archival summary redraw'),
          ('Figure S4','powered_evaluation','ras_powered_eval.png','archival partial-product checkpoint evaluation'),
          ('Figure S9','long_unbiased','ras_100ns_stability.png','derived coarse CSV only; full DCD absent'),
          ('Figure S10','structural_stability','ras_100ns_structural_stability.png','derived RMSD/RMSF/coarse contacts only; full DCD absent')]
    records=[]
    for label,fn,name,status in jobs:
        getattr(m,fn)();dest=out/'historical'/name;shutil.copy2(work/'figures'/name,dest)
        records.append({'artifact':label,'file':dest.relative_to(out).as_posix(),'status':status})
    landscape=module(work/'make_landscape_figure.py')
    landscape.make_figure()
    target=out/'historical/analytical_landscapes_and_paths.png';shutil.copy2(work/'figures'/target.name,target)
    records.append({'artifact':'Figure 2','file':target.relative_to(out).as_posix(),'status':'archived 1D numerical noise/bias replay and stored 2D trajectories; not new atomistic MD'})
    import numpy as np
    checks={}
    for name in ['analytical_1d_residence_matched.csv','analytical_2d_representative_paths.csv']:
        # 2D includes booleans; compare text for byte identity, report numeric residence separately.
        checks[name]={'byte_match':sha(work/'data'/name)==sha(BUNDLE/'data'/name)}
        if 'residence' in name:
            a=np.loadtxt(work/'data'/name,delimiter=',',skiprows=1);b=np.loadtxt(BUNDLE/'data'/name,delimiter=',',skiprows=1)
            checks[name]['max_abs_numeric_difference']=float(np.max(abs(a-b)))
    checks['replay_summary']=read_json(work/'data/analytical_landscape_figure_summary.json')
    write_json(out/'reports/figure2_replay_checks.json',checks)
    return records

def additional_corrected(out):
    import numpy as np
    import matplotlib.pyplot as plt
    from analyze_paths import wilson
    outputs=[]
    # All n20 training-seed endpoints, with no tests of equivalence or memory claims.
    data=read_json(ROOT/'results_analytical_2d_n20/aggregate.json')['runs']
    vals={name:np.array([r['final_success'] for r in data if r['method']==name]) for name in ['mlp','tf_v1','tf_v2']}
    rng=np.random.default_rng(20260924);fig,ax=plt.subplots(figsize=(7,4))
    for j,(name,v) in enumerate(vals.items()):
        boot=rng.choice(v,(10000,len(v)),replace=True).mean(1);lo,hi=np.quantile(boot,[.025,.975])
        ax.scatter(j+np.linspace(-.1,.1,len(v)),v,s=20,alpha=.65)
        ax.errorbar(j,v.mean(),yerr=[[v.mean()-lo],[hi-v.mean()]],fmt='ks',capsize=6)
    ax.set(xticks=range(3),xticklabels=list(vals),ylabel='Final evaluation success fraction',ylim=(0,1.04),title='20 training seeds per architecture\nPoints: seed outcomes; bars: bootstrap 95% CI for the mean')
    fig.tight_layout();fig.savefig(out/'corrected/Figure_S1_n20.png',dpi=220);plt.close(fig)
    write_csv(out/'tables/n20_training_seed_endpoints.csv',[{k:r[k] for k in ['method','seed','final_success','final_d','n_params']} for r in data])
    fig,ax=plt.subplots(figsize=(8,4));contrasts=[]
    import itertools
    for j,(a,b) in enumerate(itertools.combinations(vals,2)):
        x,y=vals[a],vals[b];boot=rng.choice(x,(10000,len(x))).mean(1)-rng.choice(y,(10000,len(y))).mean(1)
        lo,hi=np.quantile(boot,[.025,.975]);delta=x.mean()-y.mean()
        ax.errorbar(delta,j,xerr=[[delta-lo],[hi-delta]],fmt='o',capsize=5)
        contrasts.append({'comparison':a+' minus '+b,'mean_difference':delta,'bootstrap95_low':lo,'bootstrap95_high':hi,
            'resampling_unit':'training seed; independent resampling across architectures','multiplicity':'unadjusted exploratory intervals; not equivalence tests'})
    ax.axvline(0,color='gray',ls='--');ax.set(yticks=range(3),yticklabels=[r['comparison'] for r in contrasts],xlabel='Difference in final success fraction',title='Exploratory architecture contrasts: n=20 per arm')
    fig.tight_layout();fig.savefig(out/'corrected/Figure_S3_n20_contrasts.png',dpi=220);plt.close(fig)
    write_csv(out/'tables/n20_architecture_contrasts.csv',contrasts)
    # Preserve distinction between checkpoint evaluations and ablation events.
    rows=[];fig,ax=plt.subplots(figsize=(7,4))
    for i,label in enumerate(['bc','dagger','bc_v2']):
        d=read_json(ROOT/f'results_protein_mcv/eval_{label}.json');n=len(d['episodes']);k=sum(bool(x['reached']) for x in d['episodes']);lo,hi=wilson(k,n)
        assert k==d['success'] and n==d['n']
        rows.append({'checkpoint_label':label,'successes':k,'n':n,'rate':k/n,'wilson95_low':lo,'wilson95_high':hi,'criterion':'stored reached flag; Pi separation plus continuous CN gate, not canonical shell'})
        ax.errorbar(i,k/n,yerr=[[k/n-lo],[hi-k/n]],fmt='o',capsize=5);ax.text(i,k/n+.06,f'{k}/{n}',ha='center')
    ax.set(xticks=range(3),xticklabels=['BC','DAgger','BC v2'],ylim=(0,1),ylabel='Partial-product attainment fraction',title='Learned checkpoint evaluations; 95% Wilson intervals')
    fig.tight_layout();fig.savefig(out/'corrected/Figure_S4_checkpoint_evaluations.png',dpi=220);plt.close(fig)
    write_csv(out/'tables/Table_1_checkpoint_component.csv',rows)
    # Short continuations, full individual curves with actual switch times, no stability inference.
    for label,prefix in [('S6','legacy'),('S7','r125')]:
        fig,axs=plt.subplots(1,2,figsize=(11,4));rows=[]
        for arm,color in [('cv1only','#D55E00'),('2cv','#0072B2')]:
            pattern=f'extend_{arm}*.json' if prefix=='legacy' else f'extend_r125_{arm}_*.json'
            for p in sorted((ROOT/'results_protein_mcv').glob(pattern)):
                d=read_json(p);b=np.asarray(d['biased']);u=np.asarray(d['unbiased']);switch=b[-1,0]
                for j,ax in enumerate(axs):
                    col=1 if j==0 else 3
                    ax.plot(b[:,0]-switch,b[:,col],c=color,alpha=.5);ax.plot(u[:,0],u[:,col],c=color,alpha=.7,ls='--')
                rows.append({'source':p.relative_to(ROOT).as_posix(),'arm':arm,'seed':d.get('seed'),
                  'release_time_ps':switch,'release_MgP_A':b[-1,1],'final_MgP_A':u[-1,1],'final_continuous_CN':u[-1,3]})
        for ax in axs:ax.axvline(0,color='gray',ls=':');ax.set_xlabel('Time relative to steering-bias removal (ps)')
        axs[0].set_ylabel('Mg–P (Å)');axs[1].set_ylabel('Continuous water coordination')
        axs[0].plot([],[],c='#D55E00',label='Mg–P only');axs[0].plot([],[],c='#0072B2',label='Two CVs');axs[0].legend()
        fig.suptitle('Historical unmatched-depth control (superseded)' if prefix=='legacy' else 'Expert matched-depth continuations; background restraints retained')
        fig.tight_layout();fig.savefig(out/f'corrected/Figure_{label}_continuations.png',dpi=220);plt.close(fig)
        write_csv(out/f'tables/Figure_{label}_continuations.csv',rows)
    fig,axs=plt.subplots(1,2,figsize=(10,4));rows=[]
    for p in sorted((ROOT/'results_protein_mcv').glob('extend_thr35pre_s*.json')):
        d=read_json(p);u=np.asarray(d['unbiased']);seed=d.get('seed')
        axs[0].plot(u[:,0],u[:,1],label=str(seed));axs[1].plot(u[:,0],u[:,4],label=str(seed))
        rows.append({'source':p.relative_to(ROOT).as_posix(),'seed':seed,'final_MgP_A':u[-1,1],'final_MgThr35_A':u[-1,4]})
    axs[0].set(xlabel='Bias-off continuation (ps)',ylabel='Mg–P (Å)');axs[1].set(xlabel='Bias-off continuation (ps)',ylabel='Mg–Thr35 (Å)');axs[0].legend(title='Seed')
    fig.suptitle('Four exploratory short continuations; no universal Thr35 inference')
    fig.tight_layout();fig.savefig(out/'corrected/Figure_S8_precheck.png',dpi=220);plt.close(fig)
    write_csv(out/'tables/Figure_S8_precheck.csv',rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run-id',required=True)
    args=ap.parse_args()
    if not args.run_id or any(x not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for x in args.run_id):raise SystemExit('Use a simple alphanumeric run-id')
    out=ROOT/'reproducibility/runs'/args.run_id
    if out.exists():raise SystemExit('Refusing to overwrite run: '+str(out))
    before=inventory();out.mkdir(parents=True)
    for name in ['historical','corrected','tables','reports','code']: (out/name).mkdir()
    for p in (ROOT/'reproducibility').iterdir():
        if p.is_file() and p.suffix in {'.py','.md','.csv','.txt'}:shutil.copy2(p,out/'code'/p.name)
    write_csv(out/'reports/input_hashes.csv',before)
    write_json(out/'reports/environment.json',{'python':sys.version,'packages':{k:importlib.metadata.version(k) for k in ['numpy','scipy','pandas','matplotlib','pillow']}})
    stages=[]
    def stage(name,fn):
        print('RUN '+name,flush=True)
        try:
            result=fn();stages.append({'stage':name,'status':'completed'})
            print('PASS '+name,flush=True);return result
        except Exception as e:
            import traceback
            stages.append({'stage':name,'status':'failed','error':str(e),'traceback':traceback.format_exc()})
            print('FAIL '+name+': '+str(e),flush=True);return None
    docs=stage('extract_all_DOCX_figures_tables',lambda:snapshot_docs(out,before))
    historical=stage('rebuild_historical_figure_recipes',lambda:legacy_plots(out)) or []
    from analyze_paths import run_ablation,run_expert_events
    from audit_structures import run as structures
    from route_model import run as route
    stage('verify_ablation_and_correct_Figure5',lambda:run_ablation(out))
    stage('correct_expert_contact_events_Figure6',lambda:run_expert_events(out))
    stage('verify_endpoint_structures_and_atom_registry',lambda:structures(out))
    stage('reconstruct_static_route_overlap',lambda:route(out))
    stage('rebuild_training_checkpoint_and_short_continuation_diagnostics',lambda:additional_corrected(out))
    from supplement import run as supplements
    stage('rebuild_schematics_individual_paths_and_remaining_table_evidence',lambda:supplements(out))
    changed=[r['path'] for r in before if not (ROOT/r['path']).is_file() or sha(ROOT/r['path'])!=r['sha256']]
    write_json(out/'reports/validation.json',{'stages':stages,'input_files_rehashed':len(before),'changed_sources':changed,
       'new_atomistic_MD_or_training':False,'Figure2_numerical_replay':True,
       'overall':'partial scientific resolution; see artifact/task status; not submission-ready'})
    if changed:raise RuntimeError('Input source changed during run: '+repr(changed))
    # Exhaustive map: archive extraction is deliberately not counted as numerical reproduction.
    spec=read_json(ROOT/'analysis/t01_provenance_spec.json');mapping=[]
    images=docs[0] if docs else []
    evidence_tables={
        'Table 1':['Table_1_checkpoint_component.csv','ablation_counts_and_intervals.csv'],
        'Table S1':['Table_S1_baseline_aggregate_evidence.csv'],
        'Table S2':['Table_S2_coarse_contact_diagnostics.csv'],
        'Figure S11':['expert_directional_events.csv','expert_observed_pairwise_order.csv']}
    for a in spec['artifacts']:
        image=next((x for x in images if x['artifact']==a['artifact']),None)
        rec=next((x for x in historical if x['artifact']==a['artifact']),None)
        prefix=a['artifact'].replace(' ','_')+'_'
        corrected=[p.relative_to(out).as_posix() for p in (out/'corrected').glob(prefix+'*.png')]
        status=rec['status'] if rec else 'Original DOCX artifact preserved; exact generating recipe/complete lineage not yet verified'
        if corrected:status+='; corrected diagnostic candidate available'
        analysis_tables=['tables/'+p for p in evidence_tables.get(a['artifact'],[]) if (out/'tables'/p).is_file()]
        if a['artifact']=='Figure S11':status='Same five expert paths as Figure 6; recommend removing redundant figure or replacing with the directional event table; not independent confirmation'
        if a['artifact'].startswith('Table '):status='Original table preserved; available component evidence exported; complete table-level scientific validation remains open'
        mapping.append({'artifact':a['artifact'],'archive':image['snapshot_file'] if image else 'tables/original_document_tables.json',
            'historical_rebuild':rec['file'] if rec else None,'corrected':corrected,'analysis_tables':analysis_tables,'status':status})
    write_json(out/'reports/figure_table_registry.json',mapping)
    write_json(out/'reports/historical_rebuilds.json',historical)
    cards=[]
    for a in mapping:
        imgs=[a['archive']] if a['archive'].endswith('.png') else []
        imgs+=([a['historical_rebuild']] if a['historical_rebuild'] else [])+a['corrected']
        links='<p>Numerical evidence: '+', '.join('<a href="'+p+'">'+html.escape(Path(p).name)+'</a>' for p in a['analysis_tables'])+'</p>' if a['analysis_tables'] else ''
        if a['artifact'].startswith('Table '):links+='<p><a href="tables/original_document_tables.json">Original manuscript table contents</a></p>'
        cards.append('<section><h2>'+html.escape(a['artifact'])+'</h2><p>'+html.escape(a['status'])+'</p>'+links+''.join('<figure><figcaption>'+html.escape(p)+'</figcaption><a href="'+p+'"><img loading="lazy" src="'+p+'"></a></figure>' for p in imgs)+'</section>')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Manuscript figure evidence</title><style>body{font:16px system-ui;margin:30px;background:#f4f6f8;color:#183040}section{background:white;padding:22px;margin:24px 0}img{max-width:100%;max-height:700px}figure{border-top:1px solid #ddd;padding-top:12px}figcaption{font-size:13px}</style><h1>Manuscript figure evidence</h1><p>Archive = original embedded image. Historical rebuild = original recipe, including known defects. Corrected = revised diagnostic candidate. None implies all scientific claims are validated.</p>'+''.join(cards),encoding='utf-8')
    sums=[sha(p)+'  '+p.relative_to(out).as_posix() for p in sorted(out.rglob('*')) if p.is_file()]
    (out/'SHA256SUMS').write_text('\n'.join(sums)+'\n',encoding='utf-8')
    print('OUTPUT '+str(out),flush=True)
    if any(s['status']=='failed' for s in stages):raise SystemExit(2)

if __name__=='__main__':main()
