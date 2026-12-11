"""Reconstruct the archived static-bias rate-model overlap, not dynamic path fidelity."""
import types
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve
from common import SCRATCH, read_json, write_json, write_csv, sha

def model_current(U, n, start, target, kbt):
    U=np.asarray(U,float).reshape(-1);states=np.arange(n*n).reshape(n,n)
    a=np.concatenate([states[:,:-1].ravel(),states[:-1,:].ravel()])
    b=np.concatenate([states[:,1:].ravel(),states[1:,:].ravel()])
    i=np.concatenate([a,b]);j=np.concatenate([b,a])
    rates=np.exp((U[i]-U[j])/(2*kbt))
    off=csr_matrix((rates,(i,j)),shape=(n*n,n*n));L=off-diags(np.asarray(off.sum(axis=1)).ravel())
    pi=np.exp(-(U-U.min())/kbt);pi/=pi.sum()
    interior=np.setdiff1d(np.arange(n*n),[start,target]);q=np.zeros(n*n);q[target]=1
    rhs=-np.asarray(L[interior,target].toarray()).ravel()
    q[interior]=spsolve(L[interior][:,interior],rhs)
    residual=float(np.max(np.abs((L@q)[interior]))/max(1,float(abs(L).sum(axis=1).max())))
    if not np.all(np.isfinite(q)) or q.min() < -1e-7 or q.max()>1+1e-7 or residual>1e-8:
        raise ValueError(f'Invalid committor: residual={residual}, range={q.min(),q.max()}')
    q=np.clip(q,0,1)
    # Reversibility permits qminus = 1-qplus. Store oriented edges on one common support.
    raw=pi[i]*(1-q[i])*rates*q[j]
    reverse=np.concatenate([raw[len(a):],raw[:len(a)]])
    positive=np.maximum(raw-reverse,0)
    total=positive.sum()
    if not np.isfinite(total) or total<=0: raise ValueError('No resolvable positive reactive current')
    balance=float(np.max(np.abs(pi[i]*rates-pi[j]*np.exp((U[j]-U[i])/(2*kbt)))))
    return positive/total,{'committor_residual_scaled':residual,'detailed_balance_max_absolute':balance,
                         'sum_positive_current':float(total),'sum_normalized_positive_current':float((positive/total).sum())}

def run(out):
    folder=SCRATCH/'transformer_2d_benchmark';source=folder/'code/surface.py'
    m=types.ModuleType('archived_surface');exec(compile(source.read_text(),str(source),'exec'),m.__dict__)
    ev=read_json(folder/'data/eval_gentle_h120.json')
    archived=read_json(folder/'data/pareto_gentle_h120_summary.json')
    byseed={int(x['seed']):x for x in archived['per_episode']}
    rows=[];grids=[]
    for n in (30,40,50):
        xs=np.linspace(m.BOX_LOW,m.BOX_HIGH,n);X,Y=np.meshgrid(xs,xs)
        U=np.array([[m.background_U(x,y) for x in xs] for y in xs])
        idx=lambda p:int(np.argmin(abs(xs-p[1])))*n+int(np.argmin(abs(xs-p[0])))
        A=idx(m.START);B=idx(m.TARGET);kbt=8.31446261815324e-3*300
        ref,diag=model_current(U,n,A,B,kbt)
        for ep in ev['episodes']:
            V=np.zeros_like(U)
            for x,y,amp,sigma in ep['biases']:V+=amp*np.exp(-((X-x)**2+(Y-y)**2)/(2*sigma*sigma))
            f,check=model_current(U+V,n,A,B,kbt);omega=float(np.minimum(ref,f).sum())
            old=byseed.get(int(ep['seed']),{}).get('omega_J')
            rows.append({'grid_n':n,'seed':ep['seed'],'reached':ep['reached'],'reaching_md_steps':ep['reaching_md_steps'],
              'sum_deposited_amplitudes_kJ_mol':sum(b[2] for b in ep['biases']),
              'omega_static_final_bias':omega,'archived_omega_N40':old,
              'delta_from_archived_N40':None if old is None or n!=40 else omega-old,**check})
        vals=[r['omega_static_final_bias'] for r in rows if r['grid_n']==n]
        grids.append({'n':n,'mean':float(np.mean(vals)),'population_sd':float(np.std(vals)),
                      'reference_start_grid_index':A,'reference_target_grid_index':B,**diag})
    write_csv(out/'tables/route_model_TF_gentle_per_episode.csv',rows)
    result={'definition':'Overlap of normalized positive stationary reactive currents under the final accumulated static bias.',
      'not_measured':'Driven trajectory overlap, physical release kinetics, causal memory advantage.',
      'source_sha256':sha(source),'reference':'Four-neighbour reversible rate model on [0,9]^2; nearest single-grid-node A/B; missing neighbours give reflecting boundary.',
      'grid_sensitivity':grids,'max_abs_N40_difference_from_archive':max(abs(r['delta_from_archived_N40']) for r in rows if r['delta_from_archived_N40'] is not None),
      'n_episodes':len(ev['episodes']),'all_input_episodes_included':True,
      'Figure3_limit':'Selected twenty-run MLP cohort and 99-row adjusted regression are not recovered; scratch paths_M has eight trajectories and is not substituted.',
      'old_source_limit':'Archived transformer_pareto_2d.py excludes non-reaching paths and nonpositive/nonfinite MFPTs. Here overlap includes all input episodes, and no static-MFPT speedup is interpreted.'}
    write_json(out/'reports/route_model_reconstruction.json',result)
    return result
