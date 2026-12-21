"""Re-run the two exact weight sweeps and auxiliary checks with the released caches.
Accepts a competition ZIP or folder. No training or uploads.
"""
from protocol import *
from aligned import grid,eval_mat,decode,evaluate_cache
from resample import simulate_draws
import argparse
D=Path('probabilities')

def restore(d,t):
    # Keep the research caches separate from the exported arrays. Never overwrite a full cache.
    for year in (2024,2025,2026):
        _,x=year_split(d,t,year)
        p=read(D/f'{year}.npz',x)
        def put(kind,**arrays):
            dest=C/f'{kind}_{year}.npz'
            if dest.exists():
                existing=read(dest,x)
                for key,a in arrays.items():
                    assert np.array_equal(existing[key],a),(dest,key)
            else:
                save(dest,x,**arrays)
        if year==2026:
            put('extra',all_moderate=p['generator'])
        else:
            put('dense',all_moderate=p['generator'],prefix=p['prefix'],half_previous=p['half_previous'])
            put('extra',all_moderate=p['sparse_generator'])
            put('extra_rich',all_moderate=p['one_per_over'])
            put('no_field',prefix=p['fixed_field_profile'])
            if year==2025:
                put('reference',reference=p['sparse_reference_raw'])

def one_draw_per_match(x,q,w,ff):
    # A finite validation sample is intentionally much smaller than the real test.
    # Randomly choose one innings and a single recorded delivery per match.
    # The decisions use only probabilities on the full pool and never its labels.
    keys=x.groupby(['match_id','innings'],sort=False).indices
    ids=x.match_id.unique()
    groups=[keys[m,i] for m in ids for i in (1,2)]
    assert all(g[-1]-g[0]==len(g)-1 for g in groups)
    start=np.array([g[0] for g in groups])
    size=np.array([len(g) for g in groups])
    rng=np.random.default_rng(77)
    indices=2*np.arange(len(ids))[None,:]+rng.integers(2,size=(1000,len(ids)))
    positions=start[indices]+rng.integers(size[indices])
    y=codes(x)
    scores=[]
    for k,method in [('reference_adjusted','official'),('candidate','soft')]:
        z=decode(q[k],ff,w,method)
        scores.append(np.array([f1(cm(y[ix],z[ix],np.ones(len(ix)))).mean() for ix in positions]))
    delta=scores[1]-scores[0]
    return dict(rows_each=len(ids),draws=len(delta),baseline_mean=float(scores[0].mean()),
        candidate_mean=float(scores[1].mean()),gain_mean=float(delta.mean()),
        gain_sd=float(delta.std()),wins=float((delta>0).mean()),gain_quantiles=np.quantile(delta,[.025,.975]).tolist())

def main(data,oof=None,full=False,restore_cache=False):
    d,t,*_=load(data)
    if restore_cache:restore(d,t)
    _,x=year_split(d,t,2025)
    q=read(D/'2025.npz',x)
    if oof:
        frame,a,r,checks=evaluate_cache(oof,x)
        assert np.array_equal(a,q['reference_raw']) and np.array_equal(r,q['reference_adjusted'])
    with np.load(D/'holdout_design.npz') as z:
        assert np.array_equal(z['id'],x.id)
        ff=z['fold']; w=z['evaluation_weight']
        assert np.array_equal(ff,folds(x)) and np.allclose(w,wgt(x)/wgt(x).mean(),rtol=1e-12)
    if full:
        existing=json.loads((R/'aligned.json').read_text())
        for name in ('official','soft'):
            table=grid(x,q['reference_adjusted'],q['generator'],ff,w,codes(x),name)
            for a,res in table['results'].items():
                for k in ['f1','ll','folds','ll_folds']:
                    np.testing.assert_allclose(res[k],existing[name]['results'][a][k],atol=1e-10,rtol=0)
            print(name,'matches the recorded grid')
    meta={'samples':one_draw_per_match(x,q,w,ff),'means':{}}
    for year in [2024,2025,2026]:
        _,v=year_split(d,t,year)
        pp=read(D/f'{year}.npz',v)
        s=wgt(v);s=s/s.sum()
        m={k:(s@pp[k]).tolist() for k in ['reference_raw','reference_adjusted','generator','candidate'] if k in pp}
        if year!=2026:m['observed']=(s@np.eye(7)[codes(v)]).tolist()
        meta['means'][year]=m
    print(meta['samples'])
    (R/'sampling_check.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data');p.add_argument('--oof');p.add_argument('--grid',action='store_true')
    p.add_argument('--restore',action='store_true',help='Recreate the research caches for the supplied comparison scripts.')
    args=p.parse_args()
    main(args.data,args.oof,args.grid,args.restore)
