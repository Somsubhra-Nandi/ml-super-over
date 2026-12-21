"""Full candidate: 0.4620 generator blend + same-batter update + five-fielder trend. Run from mso/:

  python full_candidate.py ..\\ml-super-over-dataset [path\\to\\test_probabilities.npy]

Chosen in exp_variants.py (kept only changes that lowered weighted log loss in 2024 AND 2025 and did not
lower the 2025 blend macro-F1). Steps:
  1. Validation (exp_validate.base, 2024 and 2025 out-of-fold generator, trained on earlier seasons):
     fit the five-trend 7-vector, then the per-class same-batter strength, pooled over both seasons.
  2. Test: frozen generator logits exactly as rebuild_test.predict (fitfiles/shape_2026.json, 2022-25 fits),
     plus the five-trend term (batter's non-forced five-fielder share in the test rows vs 2022-25),
     plus the same-batter residual of the earlier balls of the row's own over (rebuilt from this_over and
     predicted with the same generator).
  3. 0.75 * generator + 0.25 * corrected V2 (probabilities/2026.npz reference_raw unless a path is given),
     decoded with model.macro_rule. Writes submission_full_candidate.csv in sample_submission.csv id order.
"""
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from exp_validate import *
from exp_variants import five_trend_feature,five_shares,same_batter_index,same_residual,fit_strength
from selection import selection_offsets
from correction import get_factors,apply
from history import backtrack
A0,K5=12.,40.   # same shrinkage as exp_variants.five_trend_feature

def learn(data):
    Z=[];F=[];Y=[];Wt=[];X=[];P=[];off=0
    for yr in [2024,2025]:
        x,r=base(data,yr);Z.append(logits(r));F.append(five_trend_feature(data,yr))
        Y.append(codes(x));w=wgt(x);Wt.append(w/w.mean());X.append(x)
        a,b=same_batter_index(x);P.append((a+off,b+off));off+=len(x)
    Z,F,Y,Wt=map(np.concatenate,(Z,F,Y,Wt))
    beta=fit_strength(Z,F,Y,Wt,'vec');Z1=Z+F[:,None]*beta[None]
    G=softmax(Z1,1);R=np.eye(7)[Y]-G;rr=np.zeros_like(G)
    for a,b in P:np.add.at(rr,a,R[b])
    lam=fit_strength(Z1,rr,Y,Wt,'diag')
    return beta,lam

def history_rows(t):
    """Earlier balls of each test row's over with a known striker, as prediction rows (as samebatter.py)."""
    h=backtrack(t);h=h[h.batter_id.notna()].reset_index(drop=True);src=t.loc[h.source_index].reset_index(drop=True)
    x=src.copy()
    for c in ['delivery','batter_id','non_striker_id','bowler_id','score','wickets','balls_remaining','batter_runs','batter_balls','non_striker_runs','non_striker_balls','bowler_balls','bowler_runs','bowler_wickets']:x[c]=h[c].values
    x['ball']=(h.bowler_balls%6+1).values
    pre=[s.split()[:j-1] for s,j in zip(src.this_over,h.delivery)]
    x['this_over']=[' '.join(e) if e else np.nan for e in pre]
    x['prev_ball']=['2' if e and e[-1]=='3' else (e[-1] if e else src.prev_ball.iloc[0]) for e in pre]
    x['id']=['H%07d'%i for i in range(len(x))]
    for c in ['batter_runs','batter_balls','non_striker_runs','non_striker_balls']:x[c]=x[c].astype(float)
    return h,x

def test_logits(d,t,p,v):
    """Frozen generator logits for the test rows and for the rebuilt earlier balls (same posterior)."""
    m=json.loads(Path('fitfiles/shape_2026.json').read_text());ss=offset(d,t,2026)
    pri=structural_prior(d,p,v,m);clf=fit_anonymous(d,p);cf=fit_totals(d,p,m);ef=end_fit(d,p,v,m)
    h,x=history_rows(t)
    ssx=selection_offsets(d,x.drop(columns=['match_id','label'],errors='ignore'))
    both=pd.concat([t,x],ignore_index=True)
    pred,(B,W,bc,wc,ev)=one_fold(t,both,p,v,m,pri,fix=True);hh=ev[-1]
    adj=anonymous_update(hh,t,p,m,clf,W,wc);ba,bo=update_totals(t,hh,p,cf,B,W,bc,wc);prev=end_update(t,p,v,ef,B,bc)
    b,w,_=ids(both,p)
    z=pred['posterior']+.6*adj[w]+.5*(prev[b]+ba[b]+bo[w])+.6*np.r_[ss,ssx]
    return z[:len(t)],z[len(t):],h,x

def main(data,raw_path=None):
    t0=time.time()
    beta,lam=learn(data)
    print('five-trend beta',dict(zip(LABELS,np.round(beta,3))),'\nsame-batter lambda',dict(zip(LABELS,np.round(lam,3))),flush=True)
    d,t,p,v,_=load(data);cached=read(Path('probabilities/2026.npz'),t)
    zt,zx,h,x=test_logits(d,t,p,v)
    print('test generator reproduces cached: max abs diff %.3g'%abs(softmax(zt,1)-cached['generator']).max(),round(time.time()-t0),'s',flush=True)
    # five-fielder trend: test rows are the current-season support, 2022-25 the earlier seasons
    n5p,np_=five_shares(d,p);prior=(n5p+.5)/(np_+1);n5c,nc=five_shares(t,p)
    dlt=(((n5c+A0*prior)/(nc+A0))-prior)*np_/(np_+K5)
    ft=dlt[p.index.get_indexer(t.batter_id)];fx=dlt[p.index.get_indexer(x.batter_id)]
    zt=zt+ft[:,None]*beta;zx=zx+fx[:,None]*beta
    # same-batter residual from the rebuilt earlier balls of the row's own over
    yx=h.label.map({l:i for i,l in enumerate(LABELS)}).values
    R=np.eye(7)[yx]-softmax(zx,1)
    same=h.batter_id.values==t.batter_id.values[h.source_index]
    r=np.zeros((len(t),7));np.add.at(r,h.source_index.values[same],R[same])
    G=softmax(zt+r*lam,1)
    raw=np.load(raw_path,allow_pickle=False) if raw_path else cached['reference_raw']
    assert raw.shape==(len(t),7) and np.isfinite(raw).all()
    Q=.75*G+.25*apply(raw,get_factors(2026))
    z=macro_rule(Q,np.ones(len(t)))
    out=pd.DataFrame({'id':t.id,'label':np.array(LABELS)[z]})
    order=pd.read_csv(Path(data)/'sample_submission.csv').id
    assert set(order)==set(out.id) and len(order)==len(out)
    out=out.set_index('id').loc[order].reset_index()
    out.to_csv('submission_full_candidate.csv',index=False,lineterminator='\n')
    print('wrote submission_full_candidate.csv',round(time.time()-t0),'s')
    print('class counts',out.label.value_counts().reindex(LABELS).to_dict())
    up=Path('submission_generator_blend.csv')
    if up.exists():
        u=pd.read_csv(up).set_index('id').loc[out.id]
        print('rows changed vs submission_generator_blend.csv (0.4620 upload):',int((u.label.values!=out.label.values).sum()),'of',len(out))
        print('0.4620 upload class counts',u.label.value_counts().reindex(LABELS).to_dict())
if __name__=='__main__':main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
