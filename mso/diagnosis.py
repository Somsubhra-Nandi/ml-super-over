"""Compare protocols, fixed versus fold-local decision rules and source history volume."""
from benchmark import *
from correction import apply,get_factors
from reproduce import trusted_decoder
from compare import paired
def by_fold(x,Q,rule):
    flag=folds(x)
    vals=[]
    pred=np.empty(len(x),dtype=int)
    cw=trusted_decoder()
    y=codes(x)
    w=wgt(x)
    for f in range(3):
        ix=flag==f
        p=Q[ix]
        if rule=='original':z=(p*cw(p)).argmax(1)
        elif rule=='weighted_mult':z=mult_rule(p,w[ix])
        else:z=macro_rule(p,w[ix])
        pred[ix]=z
        vals.append(float(f1(cm(y[ix],z,w[ix])).mean()))
    return {'fold':vals,'weighted':float(f1(cm(y,pred,w)).mean()),'unweighted':float(f1(cm(y,pred,np.ones(len(x)))).mean())}
def densities(x):
    # The original solution uses maxima over ALL other 2025 matches, including later frames.
    # Here this function only counts exposures, never feeding those totals to the fair model.
    output={}
    for f,s,ix in schedule(x):
        z=x.loc[folds(x)!=f]
        keys=['match_id','innings','over']
        draw=pd.concat([z.groupby(keys).sample(1,random_state=seed) for seed in (1,2)])
        count=lambda h:int((h.groupby(keys).delivery.max()-1).sum())
        output[f]=dict(n_score=len(ix),n_support_matches=s.match_id.nunique(),
            historical_v2_rows=len(x),single_support_rows=len(s),
            v2_draws=len(draw),unique_draws=draw.id.nunique(),
            v2_history=count(draw),sparse_history=count(s),ratio=count(draw)/count(s))
    return output
def compare_grid(x,ref,g):
    grid={}
    fixed={}
    for alpha in [0,.1,.25,.5,.75,1]:
        q=alpha*g+(1-alpha)*ref
        fixed[str(alpha)]=fixed_decision_folds(x,q)
        grid[str(alpha)]={**score(x,q),'folds_local':by_fold(x,q,'soft')['fold'],'folds_global':fixed[str(alpha)]}
    return grid
def diagnose(data):
    d,t,p,v,_=load(data)
    tr,x=year_split(d,t,2025)
    raw=normalize(read(C/'reference_2025.npz',x)['reference'])
    ref=apply(raw,get_factors(2025))
    g,ss=load_input(x,2025)
    out={'density':densities(x),'v2':{},'weights':compare_grid(x,ref,g)}
    for name,mat in [('raw',raw),('old_conditionally_corrected',corrected(raw,ss)),('approved_correction',ref),
           ('generator',g),('blend',.25*ref+.75*g)]:
        out['v2'][name]={'original_fold_rule':by_fold(x,mat,'original'),
            'pooled_weighted':score(x,mat),'pooled_unweighted':score(x,mat,weighted=False),
            'weighted_mult_fold_rule':by_fold(x,mat,'weighted_mult'),
            'soft_fold_rule':by_fold(x,mat,'soft')}
        print(name,[(k,round(q.get('weighted',q.get('f1')),6)) for k,q in out['v2'][name].items()],flush=True)
    for yr in [2024,2025]:
        _,va=year_split(d,t,yr)
        out[f'support_{yr}']={}
        for method in ['extra','extra_rich','dense']:
            q=read(C/f'{method}_{yr}.npz',va)['all_moderate']
            out[f'support_{yr}'][method]=score(va,q)
    (R/'protocol_comparison.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    import sys
    diagnose(sys.argv[1])
