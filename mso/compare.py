"""Identical weighted metrics, probability blending and paired match bootstrap."""
import numpy as np
import pandas as pd
import io,zipfile,argparse,json
from protocol import *
from scipy.special import softmax

def original_test(path,df,independent):
    if str(path).endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            buf=io.BytesIO(z.read('test_probabilities.npy'))
    else:buf=path
    q=np.load(buf,allow_pickle=False)
    assert q.shape==(len(df),7) and np.isfinite(q).all() and q.min()>0
    assert np.max(abs(q.sum(1)-1))<1e-5
    q=q/q.sum(1,keepdims=True)
    c=np.corrcoef(q.T,independent.T)[:7,7:]
    # This is a plausibility check only because the original file carries no IDs.
    assert np.array_equal(c.argmax(1),np.arange(7)) and c.diagonal().min()>.75
    return q,c

def paired(d,A,B,reps=2500):
    """Fixed decisions, resample complete matches. No model or support refitting."""
    idx,keys=pd.factorize(d.match_id,sort=False)
    y=codes(d)
    w=wgt(d)
    mats=[]
    for q in [A,B]:
        j=macro_rule(q,w)
        m=np.bincount(49*idx+y*7+j,weights=w,minlength=49*len(keys)).reshape(len(keys),49)
        mats.append(m)
    rng=np.random.default_rng(407)
    diffs=[]
    for _ in range(0,reps,100):
        counts=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=100)
        a,b=[f1((counts@mat).reshape(-1,7,7)).mean(1) for mat in mats]
        diffs.extend((b-a).tolist())
    return dict(delta=score(d,B)['f1']-score(d,A)['f1'],interval=np.quantile(diffs,[.025,.975]).tolist(),wins=np.mean(np.array(diffs)>0))

def trial(d,A,P,ss):
    res={}
    for weight in [0,.25,.5,.75,.9,1]:
        q=(1-weight)*A+weight*P
        res[str(weight)]=score(d,q)
        print(weight,round(res[str(weight)]['ll'],6),round(res[str(weight)]['f1'],6))
        if weight in (0,.5,1):
            res[str(weight)]['multipliers']=score(d,q,method='mult')['f1']
    for alpha in [.5,.75]:
        res['log_'+str(alpha)]=score(d,softmax(alpha*np.log(P)+(1-alpha)*np.log(A),1))
        res['adjusted_'+str(alpha)]=score(d,alpha*P+(1-alpha)*softmax(np.log(A)+.6*ss,1))
    return res
