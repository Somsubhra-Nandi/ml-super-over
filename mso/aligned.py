"""Match the supplied 2025 evaluator's decoder, weights and match folds exactly."""
import gzip,io,zipfile,json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from protocol import *
from correction import get_factors,apply
from benchmark import normalize,corrected
from scipy.special import softmax
WEIGHTS=[0.,.10,.25,.50,.75,1.]

def evaluate_cache(path,x):
    with zipfile.ZipFile(path) as z:
        cache=pd.read_csv(io.BytesIO(z.read('oof_2025.csv.gz')),compression='gzip')
        factors=pd.read_csv(io.BytesIO(z.read('sampling_factors_2022_24.csv')),index_col=0)
    assert cache.id.is_unique and len(cache)==len(x)
    same_order=cache.id.equals(x.id)
    cache=cache.set_index('id').loc[x.id].reset_index()
    for k in ['id','label','innings','match_id','over','delivery']:assert cache[k].equals(x[k]),k
    assert np.array_equal(folds(x),cache.fold.values)
    assert cache.groupby('match_id').fold.nunique().max()==1
    w=wgt(x);w=w/w.mean()
    assert np.allclose(w,cache.test_sampling_weight,rtol=1.e-12)
    assert list(factors.index)==LABELS
    f=factors.factor.values
    assert np.allclose(f,get_factors(2025),rtol=1.e-12)
    def extract(name):return cache[[name+'__'+c for c in LABELS]].values
    raw=extract('blend')
    ref=extract('blend_sampling_corrected')
    mix=.1*extract('plain_nets')+.6*extract('skill_nets')+.2*extract('lightgbm')+.1*extract('catboost')
    err=float(abs(mix-raw).max())
    factor_err=float(abs(apply(raw,f)-ref).max())
    assert err<2e-6 and factor_err<3e-6
    return cache,raw,ref,dict(id_order=same_order,rows=len(x),matches=x.match_id.nunique(),
       fold_sizes=np.bincount(folds(x)).tolist(),max_blend_error=err,max_factor_error=factor_err,
       max_weight_error=float(np.max(abs(w-cache.test_sampling_weight.values))),
       max_ratio_error=float(np.max(abs(f-get_factors(2025)))),cache_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())

def tune(P,ww,it=5):
    # Identical grid and initialization to the supplied eval_2025.py. Reuse S and
    # compute all weighted class counts in one bincount per trial vector.
    S=(P*ww[:,None]).sum(0)
    idx=np.arange(len(P))
    def fx(z):
        n=np.bincount(z,weights=ww,minlength=7)
        tp=np.bincount(z,weights=ww*P[idx,z],minlength=7)
        return (2*tp/(n+S)).mean()
    m=1./np.sqrt(P.mean(0))
    best=fx((P*m).argmax(1))
    for _ in range(it):
        for k in range(7):
            for f in [.8,.9,.95,.98,1.02,1.05,1.1,1.25]:
                m2=m.copy();m2[k]*=f
                score=fx((P*m2).argmax(1))
                if score>best:best,m=score,m2
    return m

def decode(q,ff,w,method):
    pred=np.zeros(len(q),dtype=np.int64)
    for f in range(3):
        ix=ff==f
        p=q[ix];ww=w[ix]
        if method=='official':z=(p*tune(p,ww)).argmax(1)
        elif method=='soft':z=macro_rule(p,ww)
        elif method=='original':z=(p*tune(p,np.ones(len(p)))).argmax(1)
        else:raise ValueError(method)
        pred[ix]=z
    return pred

def eval_mat(q,pred,y,ff,w):
    by=f1(cm(y,pred,w))
    l=-np.log(q[np.arange(len(y)),y].clip(1e-12))
    return dict(f1=float(by.mean()),ll=float(np.average(l,weights=w)),per_class=by.tolist(),
                folds=[float(f1(cm(y[ff==f],pred[ff==f],w[ff==f])).mean()) for f in range(3)],
                ll_folds=[float(np.average(l[ff==f],weights=w[ff==f])) for f in range(3)])
def boot(x,base,new,y,w):
    idx,mids=pd.factorize(x.match_id)
    mats=[np.bincount(49*idx+7*y+z,weights=w,minlength=49*len(mids)).reshape(-1,49) for z in [base,new]]
    rng=np.random.default_rng(49);t=[]
    for i in range(40):
        b=rng.multinomial(len(mids),np.full(len(mids),1/len(mids)),size=100)
        old,fresh=[f1((b@m).reshape(-1,7,7)).mean(-1) for m in mats]
        t.extend((fresh-old).tolist())
    a,b=[f1(m.sum(0).reshape(7,7)).mean() for m in mats]
    return dict(gain=float(b-a),interval=np.quantile(t,[.025,.975]).tolist(),win_fraction=float((np.array(t)>0).mean()))
def grid(x,ref,g,ff,w,y,method):
    table={}
    prev=None
    cache={}
    for pct in WEIGHTS:
        p=ref*(1-pct)+g*pct
        pred=decode(p,ff,w,method)
        cache[pct]=pred
        s=eval_mat(p,pred,y,ff,w)
        if prev is None:prev=pred
        else:s['vs_reference']=boot(x,prev,pred,y,w)
        table[str(pct)]=s
        print(method,pct,round(s['f1'],6),np.round(s['folds'],6),round(s['ll'],6),flush=True)
    best_by_fold=[max(WEIGHTS,key=lambda a:table[str(a)]['folds'][f]) for f in range(3)]
    lfo=[]
    for f in range(3):
        j=ff!=f
        top=max(WEIGHTS,key=lambda a:f1(cm(y[j],cache[a][j],w[j])).mean())
        lfo.append(top)
    oof=np.select([ff==i for i in range(3)],[cache[a] for a in lfo])
    return dict(results=table,fold_optima=best_by_fold,selected_from_other_two=lfo,
      leave_one_fold_out=float(f1(cm(y,oof,w)).mean()),vs_50=boot(x,cache[.5],cache[.75],y,w))
def run(data,source):
    d,t,p,v,_=load(data);tr,x=year_split(d,t,2025)
    data,raw,ref,checks=evaluate_cache(source,x)
    w=data.test_sampling_weight.values
    ff=folds(x);y=codes(x)
    s={'checks':checks}
    g=read(C/'dense_2025.npz',x)['all_moderate']
    g0=read(C/'extra_2025.npz',x)['all_moderate']
    a=read(C/'reference_2025.npz',x)['reference']
    ac=apply(a,get_factors(2025))
    save(C/'claude_2025.npz',x,raw=normalize(raw),approved=normalize(ref))
    for met in ['official','soft']:
        s[met]=grid(x,ref,g,ff,w,y,met)
        (R/'aligned.json').write_text(json.dumps(s,indent=1))
    s['sparse_mixed']=grid(x,ref,g0,ff,w,y,'soft')
    s['decomposition']={}
    for name,q in [('claude_raw',raw),('claude_pp',ref),('mine_raw',a),('mine_pp',ac),('my_generator',g),('blend75',.75*g+.25*ref)]:
        s['decomposition'][name]={}
        for met in ['official','soft','original']:
            z=decode(q,ff,w,met)
            s['decomposition'][name][met]=eval_mat(q,z,y,ff,w)
            if met=='official':
                s['decomposition'][name]['unweighted_f1']=float(f1(cm(y,z,np.ones(len(x)))).mean())
        s['decomposition'][name]['pool']=score(x,q)
        print(name,[(k,round(v['f1'],6)) for k,v in s['decomposition'][name].items() if isinstance(v,dict)],flush=True)
    assert round(s['decomposition']['claude_raw']['official']['f1'],4)==.4485
    assert round(s['official']['results']['0.0']['f1'],4)==.4497
    (R/'aligned.json').write_text(json.dumps(s,indent=1))
if __name__=='__main__':
    import sys
    run(sys.argv[1],sys.argv[2])
