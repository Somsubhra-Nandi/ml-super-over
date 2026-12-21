"""Rebuild the cached 2024/2025 'generator' validation arrays per fold (the density.py 'all_moderate' path)
and store every additive component, so variants can be scored without re-running the posterior.

  python exp_validate.py ..\\ml-super-over-dataset [--years 2025 2024]

Per fold f (match folds of protocol.folds; 2025 equals holdout_design.npz):
  support s = two seeded draws of one snapshot per (match, innings, over) from the OTHER folds (density.two_draws)
  generator logits = posterior + .6*anonymous_wicket[w] + .5*(previous_ball[b] + bat_totals[b] + bowl_totals[w])
  probabilities = softmax(logits + .6*selection_offset)
Writes exp_cache/base_<year>.npz (components) and prints max/mean abs difference vs probabilities/<year>.npz.
"""
import os,sys,time,argparse
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from protocol import *
from posterior import structural_prior,one_fold,ids
from totals import fit_totals,update_totals
from prefix import fit_anonymous,anonymous_update
from additional import end_update,end_fit
from experiments import offset
from density import two_draws
from history import backtrack
from scipy.special import softmax
E=Path('exp_cache');E.mkdir(exist_ok=True)
COMP=['posterior','anon','prev','ba','bo']

def setup(d,t,p,v,yr):
    tr,x=year_split(d,t,yr)
    m=json.loads(Path(f'fitfiles/shape_{yr}.json').read_text())
    return tr,x,m

def fold_parts(x,f,p,v,m,pri,clf,coef,ef):
    """Everything one fold needs; returned objects let variants reuse the posterior."""
    s,h=two_draws(x,f)
    j=np.flatnonzero(folds(x)==f)
    a=x.iloc[j].drop(columns=['label','match_id'])
    b,w,sp=ids(a,p)
    model,(B,W,bc,wc,ev)=one_fold(s,a,p,v,m,pri,fix=True,prior_history=h)
    adj=anonymous_update(h,s,p,m,clf,W,wc)
    one=s.drop_duplicates(['match_id','innings','over']).reset_index(drop=True)
    ba,bo=update_totals(one,backtrack(one),p,coef,B,W,bc,wc)
    other=end_update(s,p,v,ef,B,bc)
    comp=dict(posterior=model['posterior'],anon=.6*adj[w],prev=other[b],ba=ba[b],bo=bo[w])
    return j,comp,dict(s=s,h=h,one=one,B=B,W=W,bc=bc,wc=wc,b=b,w=w,a=a)

def base(data,yr,force=False):
    out=E/f'base_{yr}.npz'
    d,t,p,v,_=load(data)
    tr,x,m=setup(d,t,p,v,yr)
    if out.exists() and not force:
        return x,dict(np.load(out))
    t0=time.time()
    pri=structural_prior(tr,p,v,m);clf=fit_anonymous(tr,p);coef=fit_totals(tr,p,m);ef=end_fit(tr,p,v,m)
    ss=offset(tr,x,yr)
    res={k:np.zeros((len(x),7)) for k in COMP}
    for f in range(3):
        j,comp,_=fold_parts(x,f,p,v,m,pri,clf,coef,ef)
        for k in COMP:res[k][j]=comp[k]
        print(yr,'fold',f,'done',round(time.time()-t0),'s',flush=True)
    res['ss']=ss;res['fold']=folds(x)
    np.savez_compressed(out,**res)
    return x,res

def logits(r,totals=True):
    z=r['posterior']+r['anon']+.5*r['prev']
    if totals:z=z+.5*(r['ba']+r['bo'])
    return z+.6*r['ss']

def evaluate(x,P,ff):
    """Pooled weighted confusion matrix, macro_rule per fold; weights 1/innings length scaled to mean 1."""
    y=codes(x);w=wgt(x);w=w/w.mean()
    pred=np.zeros(len(x),dtype=int)
    for f in range(3):
        ix=ff==f;pred[ix]=macro_rule(P[ix],w[ix])
    ll=-np.log(P[np.arange(len(y)),y].clip(1e-12))
    return dict(ll=float(np.average(ll,weights=w)),f1=float(f1(cm(y,pred,w)).mean()),
                folds=[float(f1(cm(y[ff==f],pred[ff==f],w[ff==f])).mean()) for f in range(3)])

def fmt(s):return 'll %.5f  F1 %.5f  folds %s'%(s['ll'],s['f1'],' / '.join('%.5f'%a for a in s['folds']))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('data');ap.add_argument('--years',nargs='+',type=int,default=[2025,2024])
    ap.add_argument('--force',action='store_true');o=ap.parse_args()
    d,t,*_=load(o.data)
    for yr in o.years:
        x,r=base(o.data,yr,o.force)
        G=softmax(logits(r),1)
        cached=read(Path(f'probabilities/{yr}.npz'),x)
        diff=abs(G-cached['generator'])
        print(yr,'max abs diff vs cached generator %.3g  mean %.3g'%(diff.max(),diff.mean()))
        ff=r['fold']
        print(yr,'rebuilt generator ',fmt(evaluate(x,G,ff)))
        print(yr,'cached generator  ',fmt(evaluate(x,cached['generator'],ff)))
        if yr==2025:
            assert np.array_equal(ff,np.load('probabilities/holdout_design.npz')['fold'])
            print(yr,'cached candidate  ',fmt(evaluate(x,cached['candidate'],ff)))
            print(yr,'rebuilt blend     ',fmt(evaluate(x,.75*G+.25*cached['reference_adjusted'],ff)))
