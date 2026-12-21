"""Use only pre-2025 observations to calibrate V2 on the 2025 holdout.
The generator is already conditionally adjusted. Never apply factors to that cache."""
from benchmark import *
from correction import apply,get_factors

def cached_benchmark(data):
    d,t,p,v,_=load(data)
    tr,x=year_split(d,t,2025)
    raw=normalize(read(C/'reference_2025.npz',x)['reference'])
    factors=get_factors(2025)
    base=apply(raw,factors)
    g,ss=load_input(x,2025)
    r=report(x,raw,base,g,ss)
    r['matched_folds']=summary_matrix(x,base,g)
    # Alternative with a single postprocessor on a mixture of two RAW branches.
    raw_g=softmax(np.log(g)-.6*ss,1)
    r['postprocess_raw_mix']=score(x,apply(.25*raw+.75*raw_g,factors))
    r['features']={}
    for key in ['prefix','half_previous','without_frequency','quarter_totals','all_moderate']:
        q=load_input(x,2025,key)[0]
        r['features'][key]=score(x,.75*q+.25*base)
    # Thresholds at a particular row use either equal validation weights or
    # cross-fitted, disjoint unlabeled snapshots. Scoring still uses the design.
    pred={}
    for name,Q in [('reference',base),('candidate',.25*base+.75*g)]:
        y=codes(x)
        pred[name]={}
        z=macro_rule(Q,np.ones(len(x)))
        pred[name]['unweighted_decision']=float(f1(cm(y,z,wgt(x))).mean())
        pred[name]['multiplier']=score(x,Q,method='mult')['f1']
    r['rule_checks']=pred
    (R/'matched.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    print('point comparisons',r['matched_folds'])
    print('CI',r['0.75']['paired_vs_ref'])
    print('sensitivity',r['rule_checks'])
    return r
if __name__=='__main__':
    import sys
    cached_benchmark(sys.argv[1])
