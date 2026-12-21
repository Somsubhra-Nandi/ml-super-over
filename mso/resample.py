"""Monte Carlo cross-check of the analytical scoring weights on literal snapshot draws."""
from protocol import *
def simulate_draws(d,matrices,nsim=200):
    # Draw an innings fairly and a position uniformly within it.
    g=d.groupby(['match_id','innings'],sort=False).indices
    mid=d.match_id.unique()
    arr=[g[(m,i)] for m in mid for i in [1,2]]
    assert all(len(r)>0 and r[-1]-r[0]==len(r)-1 for r in arr)
    first=np.array([r[0] for r in arr])
    lengths=np.array([len(r) for r in arr])
    rng=np.random.default_rng(774)
    selected=2*np.arange(len(mid))[None,:]+rng.integers(2,size=(nsim,len(mid)))
    ix=first[selected]+rng.integers(lengths[selected])
    y=codes(d)
    full=wgt(d)
    ans={}
    for name,p in matrices.items():
        pred=macro_rule(p,full)
        val=[];loss=-np.log(p[np.arange(len(d)),y])
        for j in ix:
            # Decisions made on the same probability pool. Sampled labels are only scored.
            m=cm(y[j],pred[j],np.ones(len(j)))
            val.append([float(f1(m).mean()),float(loss[j].mean())])
        ans[name]=dict(mean=np.mean(val,axis=0).tolist(),sd=np.std(val,axis=0).tolist(),analytic=score(d,p))
    return ans
