"""Small invariants for leakage, over reversal, class order and sampling."""
from protocol import *
from posterior import power_likelihood,post_power
from history import backtrack
from prefix import correct_prefix
from totals import pre_over
from compare import original_test
import sys
def smoke(d):
    u=d.reset_index(drop=True)
    last=u.drop_duplicates(['match_id','innings','over'],keep='last')
    last=last[~last.index.isin([u.index[-1]])].reset_index(drop=True)
    h=backtrack(last)
    assert (h.offset>0).all() and (h.delivery+h.offset==last.delivery.values[h.source_index]).all()
    assert not h.duplicated(['source_id','offset']).any()
    assert h.loc[h.label.eq('wicket'),'batter_id'].isna().all()
    # Shuffling all held-out current labels has no effect on the support.
    sh=u.copy()
    sh['label']='wicket'
    for (_,s,j),(_,s2,j2) in zip(schedule(u),schedule(sh)):
        assert 'label' not in s and s.equals(s2) and np.array_equal(j,j2)
        assert set(s.match_id).isdisjoint(u.iloc[j].match_id)
    fw=pd.Series(wgt(u)).groupby(u.match_id).sum()
    assert np.allclose(fw,2)
    ix=u.set_index('id').index.get_indexer(h.source_id)-h.offset.values
    truth=u.iloc[ix].reset_index(drop=True)
    for col in ['label','score','batter_id','bowler_id','non_striker_id','batter_balls','batter_runs','bowler_runs','bowler_wickets','bowler_balls','balls_remaining','wickets']:
        mask=h[col].notna()
        assert (h[col][mask].values==truth[col][mask].values).all(),col
    assert ((h.bowler_balls%6!=5)|(h.label=='extra')).all()
    a,b=pre_over(last,h)
    assert a.over.min()>=17 and b.over.min()>=18
    prior=post_power(np.array([[1,10],[7,4],[10,1]]),np.zeros(3))[0]
    assert np.all(np.diff(prior)>0)
    print('Sampler, prior, scorecard and prefix tests passed on',len(h),'events.')
if __name__=='__main__':
    d,t,p,v,_=load(sys.argv[1])
    for yr in [2024,2025]:smoke(d[d.season==yr])
    if Path('probabilities/2026.npz').exists():
        for yr,x in [(2024,d[d.season==2024]),(2025,d[d.season==2025]),(2026,t)]:
            q=read(Path('probabilities')/f'{yr}.npz',x)
            for a in q.values():
                assert np.all(np.isfinite(a)) and np.all(a>0) and np.allclose(a.sum(1),1)
            print(yr,len(x),list(q))
