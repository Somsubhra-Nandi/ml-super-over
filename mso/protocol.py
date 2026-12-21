"""Evaluation and support protocol. Only the scorer uses realized innings lengths."""
from pathlib import Path
import numpy as np
import pandas as pd
from history import LABELS
from common import load
from model import macro_rule
import json
C=Path('cache')
R=Path('results')
for path in [C,R,Path('fitfiles')]: path.mkdir(exist_ok=True)
def codes(d):
    a=pd.Categorical(d.label, categories=LABELS).codes.astype(int)
    assert min(a)>=0
    return a
def folds(df,nf=3):
    mid=pd.factorize(df.match_id,sort=False)[0]
    return (np.random.RandomState(7).permutation(mid.max()+1)%nf)[mid]
def support_indices(df,seed=71):
    mid=pd.factorize(df.match_id,sort=False)[0]
    rng=np.random.default_rng(seed)
    pick=rng.integers(1,3,size=mid.max()+1)
    g=df[df.innings.values==pick[mid]]
    ix=g.sample(frac=1,random_state=seed).drop_duplicates('match_id').index.to_numpy()
    assert len(ix)==df.match_id.nunique() and len(set(df.match_id.iloc[ix]))==len(ix)
    return ix
def schedule(df,seed=71):
    if 'match_id' not in df:
        yield 0, df.copy(),df.index.to_numpy()
        return
    f=folds(df)
    ix=support_indices(df,seed)
    for fold in range(3):
        target=np.flatnonzero(f==fold)
        ref=df.iloc[ix[f[ix]!=fold]].drop(columns=['label'])
        assert not set(ref.match_id).intersection(df.iloc[target].match_id)
        yield fold,ref.reset_index(drop=True),target
def wgt(d):
    if 'match_id' not in d:return np.ones(len(d))
    return 1/d.groupby(['match_id','innings'],sort=False).id.transform('size').values
def cm(y,pred,w):
    return np.bincount(y*7+pred,weights=w,minlength=49).reshape(7,7)
def f1(m):
    return 2*m.diagonal(axis1=-2,axis2=-1)/(m.sum(-2)+m.sum(-1)).clip(1e-12)
def score(d,P,weighted=True,method='soft'):
    w=wgt(d) if weighted else np.ones(len(d))
    y=codes(d)
    if method=='soft': pred=macro_rule(P,w)
    elif method=='mult': pred=mult_rule(P,w)
    else:pred=P.argmax(1)
    by=f1(cm(y,pred,w))
    return dict(ll=float(np.average(-np.log(P[np.arange(len(y)),y]),weights=w)),f1=float(by.mean()),by=by.tolist())
def mult_rule(P,w):
    w=w/w.sum()
    total=w@P
    def f(m):
        z=(P*m).argmax(1)
        tot=np.bincount(z,weights=w,minlength=7)
        hit=np.bincount(z,weights=w*P[np.arange(len(w)),z],minlength=7)
        return np.mean(2*hit/(total+tot))
    m=total**-.5
    best=f(m)
    for _ in range(5):
        for k in range(7):
            for a in [.8,.9,.95,.98,1.02,1.05,1.1,1.25]:
                u=m.copy()
                u[k]*=a
                s=f(u)
                if s>best: m,best=u,s
    return (P*m).argmax(1)
def year_split(d,t,year):
    train=d[d.season<year].reset_index(drop=True)
    val=(t if year==2026 else d[d.season==year]).reset_index(drop=True)
    return train,val
def save(path,d,**arrays):
    for k,a in arrays.items():
        assert a.shape==(len(d),7) and np.isfinite(a).all() and a.min()>0 and np.allclose(a.sum(1),1,atol=1e-6),k
    np.savez_compressed(path,id=np.array(d.id,dtype=str),classes=np.array(LABELS),**arrays)
def read(path,d):
    with np.load(path,allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id) and np.array_equal(z['classes'],LABELS)
        return {k:z[k] for k in z if k not in ['id','classes']}
if __name__=='__main__':
    import sys
    d,t,p,v,_=load(sys.argv[1])
    def dist(x,w):
        code=(x.innings-1)*5+x.over-16
        vals=np.bincount(code,weights=w)/w.sum()
        return vals
    out={}
    obs=dist(t,wgt(t))
    for year in [2024,2025]:
        tr,x=year_split(d,t,year)
        counts={}
        for name,ww in [('row',np.ones(len(x))),('match',1/x.groupby('match_id').id.transform('size').to_numpy()),('innings',wgt(x))]:
            q=dist(x,ww)
            counts[name]=dict(tv=float(.5*abs(q-obs).sum()),wicket=np.average(x.label=='wicket',weights=ww),mass=q.tolist())
        counts['observed']=obs.tolist()
        for f,s,i in schedule(x):print(year,f,len(s),len(i),s.delivery.sum()-len(s))
        out[year]=counts
    Path('results/sampling.json').write_text(json.dumps(out,indent=2))
