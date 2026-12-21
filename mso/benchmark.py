"""Audit cached held-out probabilities with an identical scoring rule."""
import numpy as np
from protocol import *
from compare import paired,original_test
from resample import simulate_draws
from scipy.special import softmax
import io,zipfile,hashlib
from pathlib import Path

def normalize(q):
    assert q.ndim==2 and q.shape[1]==7 and np.isfinite(q).all() and q.min()>0
    return q/q.sum(1,keepdims=True)

def corrected(raw,delta):
    # Applies only to RAW predictions. Generator caches are already corrected.
    return softmax(np.log(raw)+.60*delta,axis=1)

def conditional_study(x,a,g,delta):
    ref=corrected(a,delta)
    grid={}
    for weight in (0.,.10,.25,.50,.75,1.):
        p=(1-weight)*ref+weight*g
        grid[str(weight)]=score(x,p)
    # Also compare raw components without applying a selection adjustment.
    raw_g=softmax(np.log(g)-.60*delta,1)
    unadj=score(x,.75*raw_g+.25*a)
    return {'grid':grid,'raw_75':unadj,'raw_reference':score(x,a),'prior_substitute_75':score(x,.75*g+.25*ref)}

def cohorts(x,q):
    held=folds(x)
    return [score(x[held==j],q[held==j]) for j in range(3)]
def report(x,raw,ref,g,delta):
    tab={'sensitivity':conditional_study(x,raw,g,delta)}
    matrices={}
    for w in (0.,.10,.25,.5,.75,1.):
        m=ref*(1-w)+w*g
        s=score(x,m)
        s['folds']=cohorts(x,m)
        if w in (0.,.75,1.):
            s['class_multiplier_f1']=score(x,m,method='mult')['f1']
            s['argmax_f1']=score(x,m,method='max')['f1']
            s['by_row_f1']=score(x,m,weighted=False)['f1']
            matrices[str(w)]=m
        if w>0:s['paired_vs_ref']=paired(x,ref,m)
        tab[str(w)]=s
    tab['sample_crosscheck']=simulate_draws(x,matrices,nsim=300)
    tab['paired_vs_generator']=paired(x,g,matrices['0.75'])
    tab['geometric_75']=score(x,softmax(.75*np.log(g)+.25*np.log(ref),axis=1))
    return tab
def fixed_decision_folds(x,q):
    z=macro_rule(q,wgt(x))
    f=folds(x)
    y=codes(x)
    w=wgt(x)
    return [float(f1(cm(y[f==j],z[f==j],w[f==j])).mean()) for j in range(3)]
def summary_matrix(x,r,g):
    m=.25*r+.75*g
    return {name:dict(f1=score(x,q)['f1'],ll=score(x,q)['ll'],folds=fixed_decision_folds(x,q)) for name,q in [('ref',r),('generator',g),('candidate',m)]}
def load_input(x,year,key='all_moderate'):
    with np.load(C/f'extra_{year}.npz') as c:
        assert np.array_equal(c['id'],x.id) and np.array_equal(c['classes'],LABELS)
        g=c[key]
    with np.load(C/f'sampling_{year}.npz') as c:
        assert np.array_equal(c['id'],x.id)
        delta=c['delta']
    return g,delta

def summary(d,t):
    # Unpaired comparisons would confound row weighting, split and decision policy.
    tr,x=year_split(d,t,2025)
    g,ss=load_input(x,2025)
    a=normalize(read(C/'reference_2025.npz',x)['reference'])
    ref=corrected(a,ss)
    result=report(x,a,ref,g,ss)
    (R/'conditional.json').write_text(json.dumps(result,indent=2))
    print(summary_matrix(x,ref,g),flush=True)
    for k in ('prefix','half_previous','quarter_totals','all_moderate'):
        mat=load_input(x,2025,k)[0]
        print(k,summary_matrix(x,ref,mat)['candidate'],flush=True)
if __name__=='__main__':
    import sys
    summary(*load(sys.argv[1])[:2])
