"""
Reproduces the 2025 validation numbers from the cache alone (pip install numpy pandas scikit-learn).

  python eval_2025.py                       -> current 0.4485, sampling-corrected 0.4497 (test-weighted macro-F1)
  python eval_2025.py other_probs.csv       -> also scores your own 2025 probabilities against the same rows/decoder

oof_2025.csv.gz : every 2025 ball. Probabilities are out-of-fold: models trained on 2022-24 only; rebuilt balls and
                  season form came from the other two folds of 2025 (fold column, split by match).
  <model>__<class>          probabilities. blend = .1 plain_nets + .6 skill_nets + .2 lightgbm + .1 catboost
  blend_sampling_corrected  blend x sampling_factors_2022_24.csv, renormalised
  test_sampling_weight      1 / balls recorded in that match-innings (mimics the test file: equal innings, uniform ball),
                            scaled to mean 1. Never use it as a feature.
Decoder: per fold, per-class multipliers chosen to maximise the macro-F1 the probabilities themselves expect on that
fold's rows (weighted), then argmax. Score: macro-F1 with the sampling weights.
Your file: columns id + 7 probability columns named dot,single,double,four,six,wicket,extra (rows matched by id).
"""
import sys,numpy as np,pandas as pd
from sklearn.metrics import f1_score
LAB=['dot','single','double','four','six','wicket','extra'];K=7
C=pd.read_csv('oof_2025.csv.gz');y=C.label.map({l:i for i,l in enumerate(LAB)}).values;w=C.test_sampling_weight.values;fold=C.fold.values
def expf1(P,z,ww):
    S=(P*ww[:,None]).sum(0);n=np.bincount(z,weights=ww,minlength=K);TP=np.array([(P[z==k,k]*ww[z==k]).sum() for k in range(K)]);return (2*TP/(n+S)).mean()
def tune(P,ww,it=5):
    m=np.ones(K)/P.mean(0)**.5;best=expf1(P,(P*m).argmax(1),ww)
    for _ in range(it):
        for k in range(K):
            for f in[.8,.9,.95,.98,1.02,1.05,1.1,1.25]:
                m2=m.copy();m2[k]*=f;s=expf1(P,(P*m2).argmax(1),ww)
                if s>best:best,m=s,m2
    return m
def decode(P):
    q=np.zeros(len(P),int)
    for f in np.unique(fold): i=fold==f;q[i]=(P[i]*tune(P[i],w[i])).argmax(1)
    return q
def report(name,P):
    q=decode(P);ll=-(w*np.log(np.clip(P[np.arange(len(P)),y],1e-12,1))).sum()/w.sum()
    pf=[round(f1_score(y[fold==f],q[fold==f],average='macro',sample_weight=w[fold==f]),4) for f in np.unique(fold)]
    print(f'{name:28s} weighted macro-F1 {f1_score(y,q,average="macro",sample_weight=w):.4f}  weighted log loss {ll:.5f}  per fold {pf}');return q
get=lambda nm:C[[f'{nm}__{l}' for l in LAB]].values
for nm in['blend','blend_sampling_corrected','skill_nets','lightgbm','catboost','plain_nets','tabm']: report(nm,get(nm))
if len(sys.argv)>1:
    O=pd.read_csv(sys.argv[1]).set_index('id').reindex(C.id)
    assert O.notna().all().all(),'your file must cover every 2025 id'
    P=O[LAB].values;P=P/P.sum(1,keepdims=True);report('your file',P)
