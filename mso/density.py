"""Isolate support density, holding trained generator, players and fold identities fixed.
Program reproduces the two seeded group draws in the V2 validation branch.
No evaluation match can supply history to itself or any other member of that fold.
"""
from protocol import *
from posterior import *
from totals import *
from prefix import *
from additional import end_update,end_fit
from experiments import offset
from scipy.special import softmax

def two_draws(x,fold):
    z=x.loc[folds(x)!=fold].drop(columns='label')
    keys=['match_id','innings','over']
    s=pd.concat([z.groupby(keys).sample(1,random_state=seed) for seed in [1,2]],ignore_index=True)
    s=s.drop_duplicates('id').reset_index(drop=True)
    # Max observed delivery gives the union of earlier tokens. Prefer the more
    # recent snapshot only for prefix coverage. Identity before a later wicket
    # can sometimes be recovered from the earlier sampled snapshot.
    r=backtrack(s)
    for c in keys:r[c]=s[c].values[r.source_index]
    r['u']=r.batter_id.isna()
    h=r.sort_values('u',kind='stable').drop_duplicates(keys+['delivery']).reset_index(drop=True)
    assert set(h.match_id).isdisjoint(x.loc[folds(x)==fold,'match_id'])
    assert len(h)==(s.groupby(keys).delivery.max()-1).sum()
    return s,h

def support_stats(h):
    return {'tokens':len(h),'bat_tokens':int(h.batter_id.notna().sum()),'bat_ids':int(h.batter_id.nunique()),'bowl_ids':int(h.bowler_id.nunique())}
def get_density(data,yr):
    d,t,p,v,_=load(data)
    tr,x=year_split(d,t,yr)
    m=json.loads(Path(f'fitfiles/shape_{yr}.json').read_text())
    pri=structural_prior(tr,p,v,m)
    clf=fit_anonymous(tr,p)
    coef=fit_totals(tr,p,m)
    ef=end_fit(tr,p,v,m)
    ss=offset(tr,x,yr)
    out={}
    info={}
    for f,sparse,j in schedule(x):
        s,h=two_draws(x,f)
        a=x.iloc[j].drop(columns=['label','match_id'])
        b,w,sp=ids(a,p)
        model,(B,W,bc,wc,ev)=one_fold(s,a,p,v,m,pri,fix=True,prior_history=h)
        adj=anonymous_update(h,s,p,m,clf,W,wc)
        # The aggregate branch receives at most one opening for each over.
        one=s.drop_duplicates(['match_id','innings','over']).reset_index(drop=True)
        ba,bo=update_totals(one,backtrack(one),p,coef,B,W,bc,wc)
        other=end_update(s,p,v,ef,B,bc)
        z=model['posterior']+.6*adj[w]
        for k,z0 in [('prefix',z),('half_previous',z+.5*other[b]),('all_moderate',z+.5*(other[b]+ba[b]+bo[w]))]:
            out.setdefault(k,np.zeros_like(ss))[j]=z0+.6*ss[j]
        info[f]={'targets':len(j),'single_snapshot':support_stats(backtrack(sparse)),
                   'v2_support':support_stats(h),'sparse_inputs':len(sparse),
                   'distinct_snapshots':len(s),'overs':len(one)}
        print(yr,f,info[f],flush=True)
    saved={k:softmax(z,1) for k,z in out.items()}
    save(C/f'dense_{yr}.npz',x,**saved)
    info['test_support']=support_stats(backtrack(t))
    info['metrics']={k:score(x,q) for k,q in saved.items()}
    info['paired_increase']=paired_delta(x,saved['all_moderate'],yr)
    print(yr,info['metrics'],flush=True)
    (R/f'density_{yr}.json').write_text(json.dumps(info,indent=2))
def paired_delta(x,q,yr):
    from compare import paired
    base=read(C/f'extra_{yr}.npz',x)['all_moderate']
    return paired(x,base,q)
if __name__=='__main__':
    import sys
    for yr in [2025,2024]:get_density(sys.argv[1],yr)
