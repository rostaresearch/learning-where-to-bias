"""Reproduce historical CSVs, then apply explicitly different corrected analyses."""
import io
import numpy as np
from common import ROOT, BUNDLE, SCRATCH, load_npz, read_json, write_json, write_csv, sha, functions_from_source, first_event

COLS=['cv1_MgP','cv2_MgO3B','cn_water','d_MgThr35','d_MgO2B','d_MgSer17']
COLORS={'2cv':'#0072B2','1cv':'#D55E00'}

def envelope(trajs, selected=None):
    grid=np.linspace(0,1,25)
    arr=np.stack([np.stack([np.interp(grid,np.linspace(0,1,len(t)),t[:,j]) for j in range(t.shape[1])],axis=1) for t in trajs])
    take=arr if selected is None else arr[selected]
    return grid,np.mean(take,axis=0),np.std(take,axis=0),arr

def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half

def loss_after_hydration(x, entry=2.8, loss=2.6):
    armed=False
    for i,v in enumerate(x):
        if not np.isfinite(v): continue
        if v>=entry: armed=True
        elif armed and v<=loss: return {'status':'observed','index':i}
    return {'status':'not_observed_before_end','index':None}

def run_ablation(out):
    import matplotlib.pyplot as plt
    from scipy.stats import fisher_exact
    source=SCRATCH/'ras_pathway_conservation'
    funcs=functions_from_source(source/'analyze_pathway.py',['resample','first_cross'])
    audit=[];event_rows=[];fig,axes=plt.subplots(2,2,figsize=(11,8));arms={};countrows=[]
    legacy_events=[('Pi_out',0,6.0),('O3B_release',1,4.5),('water_in',2,2.6),('Thr35_off',3,4.0)]
    for arm,folder in [('2cv',source/'data'),('1cv',source/'data/cv1only')]:
        dat=load_npz(folder/'pathways.npz');tr=[np.asarray(x,float) for x in dat['trajs']]
        reached=np.asarray(dat['reached'],bool);seeds=np.asarray(dat['seeds'],int)
        assert len(set(seeds))==len(tr)
        g,mu,sd,R=envelope(tr);old=R[reached] if reached.sum()>=2 else R
        old_mu=np.nanmean(old,axis=0);old_sd=np.nanstd(old,axis=0)
        oldcsv=np.column_stack([g]+[v for j in range(6) for v in (old_mu[:,j],old_sd[:,j])])
        eventcsv=np.array([[i,int(reached[i])]+[funcs['first_cross'](t,j,1,c) for _,j,c in legacy_events]+[t[:,0].max(),t[:,2].max()] for i,t in enumerate(tr)])
        matches={}
        for kind,values in [('envelopes',oldcsv),('events',eventcsv)]:
            target=BUNDLE/f'data/ras_{arm}_pathway_{kind}.csv'
            expected=np.loadtxt(target,delimiter=',',skiprows=1)
            exact=np.array_equal(values,expected,equal_nan=True)
            matches[kind]={'numerically_exact':exact,'max_abs_error':float(np.nanmax(abs(values-expected))),
                          'byte_identical_export':sha(target)==sha(folder/f'pathway_{kind}.csv')}
            if not exact: raise AssertionError(f'Historical {arm}/{kind} reproduction mismatch')
        records=[]
        for k in range(25):
            row={'s':g[k],'n_paths':len(tr)}
            for j,c in enumerate(COLS):row.update({f'mean_{c}':mu[k,j],f'population_sd_{c}':sd[k,j]})
            records.append(row)
        write_csv(out/f'tables/ras_{arm}_all_paths_envelopes.csv',records)
        for i,t in enumerate(tr):
            for event,j,c,direction in [('Pi_ge_7p4',0,7.4,1),('O3B_ge_4p5',1,4.5,1),('water_CN_ge_2p8',2,2.8,1),('Thr35_ge_4',3,4,1)]:
                for persist in (1,2,3):
                    ev=first_event(t[:,j],c,direction,persist);ix=ev['index']
                    event_rows.append({'arm':arm,'seed':int(seeds[i]),'event':event,'threshold':c,
                       'persistence_saved_points':persist,**ev,'action_index':ix,
                       'normalized_progress':None if ix is None else ix/(len(t)-1),
                       'MgP_at_event_A':None if ix is None else t[ix,0], 'last_action_index':len(t)-1,
                       'observed_window':'active driven trajectory; no post-bias persistence inferred'})
        sets={'Pi_ge_7p4': [bool(np.any(t[:,0]>=7.4)) for t in tr],
              'O3B_ge_4p5':[bool(np.any(t[:,1]>=4.5)) for t in tr],
              'water_CN_ge_2p8':[bool(np.any(t[:,2]>=2.8)) for t in tr],
              'joint_Pi_and_water_anytime':[bool(np.any((t[:,0]>=7.4)&(t[:,2]>=2.8))) for t in tr],
              'joint_Pi_and_water_final':[bool(t[-1,0]>=7.4 and t[-1,2]>=2.8) for t in tr]}
        arms[arm]={'trajs':tr,'seeds':seeds,'sets':sets,'reached':reached}
        for name,v in sets.items():
            k=sum(v);lo,hi=wilson(k,len(v))
            countrows.append({'arm':arm,'criterion':name,'successes':k,'n_all_saved_paths':len(v),'fraction':k/len(v),'wilson95_low':lo,'wilson95_high':hi})
        for j,ax in enumerate(axes.flat[:3]):
            for t in tr:ax.plot(np.linspace(0,1,len(t)),t[:,j],color=COLORS[arm],lw=.5,alpha=.16)
            ax.plot(g,mu[:,j],color=COLORS[arm],lw=2,label=f'{arm}: all {len(tr)} saved paths')
            ax.fill_between(g,mu[:,j]-sd[:,j],mu[:,j]+sd[:,j],color=COLORS[arm],alpha=.12)
        summary=read_json(folder/'pathways_summary.json')
        audit.append({'arm':arm,'raw_sha256':sha(folder/'pathways.npz'),'seeds':seeds,'n':len(tr),
          'requested_n':summary['n'],'stored_reached':int(reached.sum()),'historical_mean_n':len(old),
          'historical_final_CN':old_mu[-1,2],'corrected_all_path_final_CN':mu[-1,2],
          'verification':matches,'checkpoint_path_declared':summary['checkpoint'],
          'checkpoint_content_hash_at_runtime':'not recorded',
          'near_four_CN_paths':[{'seed':int(seeds[i]),'max_CN':float(t[:,2].max()),'n_saved_CN_ge_3p8':int((t[:,2]>=3.8).sum()),'Thr35_final_A':t[-1,3]} for i,t in enumerate(tr) if t[:,2].max()>=3.8]})
    for j,(name,thr) in enumerate(zip(['Mg–P distance (Å)','Mg–O3B distance (Å)','Continuous water coordination'],[7.4,4.5,2.8])):
        ax=axes.flat[j];ax.axhline(thr,color='gray',ls='--',lw=1);ax.set(xlabel='Normalized action progress',ylabel=name,title=f'{"abc"[j]}  All-path mean ± population SD')
    axes[0,0].legend(fontsize=8)
    for arm,offset in [('2cv',-.12),('1cv',.12)]:
        for j,name in enumerate(['Pi_ge_7p4','O3B_ge_4p5','water_CN_ge_2p8']):
            v=arms[arm]['sets'][name];k=sum(v);n=len(v);lo,hi=wilson(k,n)
            axes[1,1].errorbar(j+offset,k/n,yerr=[[k/n-lo],[hi-k/n]],fmt='o',color=COLORS[arm],capsize=4)
            axes[1,1].text(j+offset,min(1.04,hi+.045),f'{k}/{n}',ha='center',fontsize=8)
    axes[1,1].set(xticks=range(3),xticklabels=['Pi ≥7.4 Å','O3B ≥4.5 Å','CN ≥2.8'],ylim=(-.03,1.13),ylabel='Fraction of all saved paths',title='d  Any-time criterion attainment; 95% Wilson CI')
    fig.suptitle('CV-bias ablation: operational diagnostics, not complete product formation')
    fig.tight_layout();fig.savefig(out/'corrected/Figure_5_all_paths.png',dpi=230);plt.close(fig)
    contrasts=[]
    for criterion in arms['2cv']['sets']:
        a=arms['2cv']['sets'][criterion];b=arms['1cv']['sets'][criterion]
        stat=fisher_exact([[sum(a),len(a)-sum(a)],[sum(b),len(b)-sum(b)]])
        contrasts.append({'criterion':criterion,'fisher_two_sided_p':stat.pvalue,
          'interpretation':'exploratory unadjusted independent-sample calculation; five nominal seed labels overlap, actual RNG coupling unverified'})
    paired=[]
    for seed in sorted(set(arms['2cv']['seeds']) & set(arms['1cv']['seeds'])):
        x=arms['2cv']['trajs'][list(arms['2cv']['seeds']).index(seed)]
        y=arms['1cv']['trajs'][list(arms['1cv']['seeds']).index(seed)]
        paired.append({'seed':int(seed),'final_CN_2cv':x[-1,2],'final_CN_1cv':y[-1,2],
                       'difference_2cv_minus_1cv':x[-1,2]-y[-1,2],
                       'paired_velocity_or_thermostat_stream_verified':False})
    write_csv(out/'tables/ablation_per_path_events.csv',event_rows)
    write_csv(out/'tables/ablation_counts_and_intervals.csv',countrows)
    write_csv(out/'tables/ablation_nominal_shared_seed_sensitivity.csv',paired)
    write_json(out/'reports/ablation_verification.json',{'arms':audit,'contrasts':contrasts,
       'correction':'All saved paths used in both means; thresholds explicitly aligned; sample-SD uncertainty not substituted for population spread.',
       'remaining':'Unequal n, incomplete six-request one-CV collection, unknown runtime hashes, no full atomic trajectories or post-bias shell persistence.'})
    return audit

def run_expert_events(out):
    import matplotlib.pyplot as plt
    data=load_npz(ROOT/'results_protein_mcv/release_features.npz')
    names=[str(x) for x in data['feature_names']]
    paths=[x for x in data['trajs'] if x['policy']=='rl_release']
    defs=[('Pi displacement','Mg_P',7.4,1),('O3B exclusion','Mg_O3B',4.5,1),
          ('Water CN increase','CN_water',2.8,1),
          ('Water CN decrease to <=1.5','CN_water',1.5,-1),
          ('Thr35 departure','Mg_Thr35',3.0,1),
          ('O2B contact departure','Mg_O2B',2.6,1),('O1A contact formation','Mg_O1A',2.6,-1)]
    rows=[];fig,axs=plt.subplots(2,2,figsize=(11,8))
    for k,t in enumerate(paths):
        v=np.asarray(t['feats'],float);seed=int(t['seed']);ixp=names.index('Mg_P')
        for event,name,thr,direction in defs:
            for persist in (1,2,3):
                ev=first_event(v[:,names.index(name)],thr,direction,persist);ix=ev['index']
                rows.append({'seed':seed,'controller':'hand expert','event':event,'coordinate':name,
                   'threshold':thr,'direction':direction,'persistence_saved_points':persist,**ev,
                   'MgP_at_event_A':None if ix is None else v[ix,ixp],
                   'initial_value':v[0,names.index(name)],'final_value':v[-1,names.index(name)],
                   'last_action_index':len(v)-1})
        loss=loss_after_hydration(v[:,names.index('CN_water')]);ix=loss['index']
        rows.append({'seed':seed,'controller':'hand expert','event':'Water CN loss after hydration','coordinate':'CN_water',
            'threshold':2.6,'direction':-1,'persistence_saved_points':1,**loss,
            'MgP_at_event_A':None if ix is None else v[ix,ixp],'initial_value':v[0,names.index('CN_water')],
            'final_value':v[-1,names.index('CN_water')],'last_action_index':len(v)-1})
        for ax,name in zip(axs.flat,['Mg_P','CN_water','Mg_Thr35','Mg_O1A']):
            ax.plot(np.arange(len(v)),v[:,names.index(name)],lw=1.4,label=str(seed))
            ax.set(xlabel='Saved action index (0 = initial)',ylabel='Dimensionless CN' if name=='CN_water' else 'Distance (Å)',title=name)
    for ax,thr in zip(axs.flat,[7.4,2.8,3.0,2.6]):ax.axhline(thr,color='gray',ls='--',lw=.8)
    axs[0,0].legend(title='Expert seed',fontsize=7,ncol=2)
    fig.suptitle('Five expert paths: individual diagnostics; no inferred universal contact order')
    fig.tight_layout();fig.savefig(out/'corrected/Figure_6_expert_paths.png',dpi=230);plt.close(fig)
    write_csv(out/'tables/expert_directional_events.csv',rows)
    # Different event times, simultaneous events and missing observations remain explicit.
    pairs=[]
    for seed in sorted({r['seed'] for r in rows}):
        events=[r for r in rows if r['seed']==seed and r['persistence_saved_points']==1 and r['status']=='observed']
        for i,a in enumerate(events):
            for b in events[i+1:]:pairs.append({'seed':seed,'event_a':a['event'],'event_b':b['event'],
                'saved_index_a':a['index'],'saved_index_b':b['index'],
                'order':'same saved observation; unresolved within interval' if a['index']==b['index'] else ('a before b' if a['index']<b['index'] else 'b before a')})
    write_csv(out/'tables/expert_observed_pairwise_order.csv',pairs)
    write_json(out/'reports/expert_events.json',{'n':len(paths),'raw_sha256':sha(ROOT/'results_protein_mcv/release_features.npz'),
       'event_definitions':defs,'persistence_sensitivity_saved_points':[1,2,3],
       'water_loss_is_not_entry':True,'initial_membership_is_not_a_new_event':True,
       'time_limit':'Per-action observations; no continuous event time or post-removal persistence.',
       'threshold_limit':'Operational sensitivity analysis; contact threshold is not proof of ligand-exchange chemistry.',
       'water_loss_definition':'CN <=1.5 records decreases from an initial near-two state without requiring prior hydration to >=2.8; separate >=2.8 then <=2.6 event records loss after hydration. Neither substitutes for integer water identities.',
       'S11_decision':'Same five-path dataset; recommend remove duplicate or use per-path event table, not independent confirmation.'})
    return rows
