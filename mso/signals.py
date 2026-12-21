"""Use the existing fitted generator and isolate new-season field information.
No generator refits. Compare cumulative and last-ball evidence at fixed history density.
"""
from protocol import *
from aligned import decode,eval_mat,boot,evaluate_cache
from density import two_draws
from posterior import structural_prior,one_fold,ids
from prefix import fit_anonymous,anonymous_update
from experiments import offset
from scipy.special import softmax
import sys

def no_field(data,year):
    d,t,p,v,_=load(data)
    tr,x=year_split(d,t,year)
    dest=C/f'no_field_{year}.npz'
    if dest.exists(): return read(dest,x)['prefix']
    m=json.loads(Path(f'fitfiles/shape_{year}.json').read_text())
    pri=structural_prior(tr,p,v,m)
    clf=fit_anonymous(tr,p)
    ss=offset(tr,x,year)
    zz=np.zeros_like(ss)
    for f in range(3):
        j=folds(x)==f
        s,h=two_draws(x,f)
        a=x.loc[j].drop(columns=['label','match_id'])
        b,w,sp=ids(a,p)
        out,(B,W,bc,wc,ev)=one_fold(s,a,p,v,m,pri,fix=True,use_field=False,prior_history=h)
        adj=anonymous_update(h,s,p,m,clf,W,wc)
        zz[j]=out['posterior']+.6*adj[w]+.6*ss[j]
    q=softmax(zz,axis=1)
    save(dest,x,prefix=q)
    return q

def assess(x,ref,methods):
    y=codes(x); f=folds(x); w=wgt(x);w=w/w.mean()
    result={}
    for name,g in methods.items():
        mat=.25*ref+.75*g if ref is not None else g
        z=decode(mat,f,w,'soft')
        result[name]=eval_mat(mat,z,y,f,w)
        print(name, np.round([result[name]['f1'],result[name]['ll']]+result[name]['folds'],6),flush=True)
    return result
def run(path,source):
    data,test,p,v,_=load(path)
    results={}
    for y in (2025,2024):
        tr,x=year_split(data,test,y)
        Q=read(C/f'dense_{y}.npz',x)
        masks={'fixed_field_profile':no_field(path,y),**Q}
        results[y]={'generator':assess(x,None,masks)}
        if y==2025:
            cache,raw,ref,_=evaluate_cache(source,x)
            results[y]['blend_75']=assess(x,ref,masks)
            rich=read(C/f'extra_rich_{y}.npz',x)['all_moderate']
            grid={str(a):a*rich+(1-a)*ref for a in [0.,.1,.25,.5,.75,1.]}
            results[y]['single_per_over']=assess(x,None,grid)
            g=Q['all_moderate']
            w=cache.test_sampling_weight.values
            f=folds(x)
            zref=decode(ref,f,w,'official')
            zp=decode(.25*ref+.75*g,f,w,'soft')
            zm=decode(.25*ref+.75*g,f,w,'official')
            results[y]['vs_baseline']=boot(x,zref,zp,codes(x),w)
            results[y]['vs_multipliers']=boot(x,zm,zp,codes(x),w)
            known=(x.batter_id.isin(tr.batter_id)&x.bowler_id.isin(tr.bowler_id)).values
            results[y]['role_cohort']={}
            for group,j in [('known',known),('new',~known)]:
                obs={}
                for name,q,z in [('reference',ref,zref),('blend_75',.25*ref+.75*g,zp)]:
                    obs[name]=eval_mat(q[j],z[j],codes(x)[j],f[j],w[j])
                results[y]['role_cohort'][group]={'n':int(j.sum()),'stats':obs}
            results[y]['new_role_test_fraction']=float((~(test.batter_id.isin(data.batter_id)&test.bowler_id.isin(data.bowler_id))).mean())
        (R/'signals.json').write_text(json.dumps(results,indent=1))
if __name__=='__main__': run(*sys.argv[1:])
