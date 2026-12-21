"""Fixed full candidate (audit of full_candidate.py). Run from mso/:

  python full_candidate_fixed.py ..\\ml-super-over-dataset [path\\to\\test_probabilities.npy] [--five]

Fixes relative to full_candidate.py (see audit/AUDIT.md):
 1. Rebuilt earlier balls (inputs to the same-batter residual) copied two values that are NOT known for them:
    - prev_ball of a delivery-1 earlier ball was set to the first test row's prev_ball ('2') for every row;
      the real value (last ball of the previous over) is unknown. Now: neutral value plus the prior mixture of
      previous wide / boundary / wicket, exactly as posterior.conditional_evidence treats unknown feedback.
    - fielders_out was copied from the later row, but it changes within the over in ~30% of earlier balls.
      Now: fielders_out=4 plus the expected five-fielder term (1 when the chase needs > 40, otherwise the
      batter's posterior five-fielder probability), as conditional_evidence does.
 2. The five-fielder trend is OFF by default. With strengths learned on the previous season (the protocol's
    rule) it lowers 2025 blend macro-F1 (0.45549 -> 0.45529) and 2024 macro-F1, so it fails the keep rule.
    Its +0.0014 gain came from strengths cross-fitted inside the validation season. --five turns it back on.
Same-batter strengths are learned on the 2024 and 2025 validation (both earlier seasons for 2026).
Writes submission_full_candidate_fixed.csv in sample_submission.csv id order.
"""
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from full_candidate import *
from exp_variants import same_residual
from posterior import post_power,power_likelihood
from scipy.special import ndtr

def learn_same(data,five):
    """Pooled 2024+2025 strengths. With five: the five-trend vector first, then lambda."""
    if five:return learn(data)
    Z=[];Y=[];Wt=[];P=[];off=0
    for yr in [2024,2025]:
        x,r=base(data,yr);Z.append(logits(r));Y.append(codes(x));w=wgt(x);Wt.append(w/w.mean())
        a,b=same_batter_index(x);P.append((a+off,b+off));off+=len(x)
    Z,Y,Wt=map(np.concatenate,(Z,Y,Wt))
    R=np.eye(7)[Y]-softmax(Z,1);rr=np.zeros_like(Z)
    for a,b in P:np.add.at(rr,a,R[b])
    return np.zeros(7),fit_strength(Z,rr,Y,Wt,'diag')

def test_logits_fixed(d,t,p,v):
    m=json.loads(Path('fitfiles/shape_2026.json').read_text());ss=offset(d,t,2026)
    pri=structural_prior(d,p,v,m);clf=fit_anonymous(d,p);cf=fit_totals(d,p,m);ef=end_fit(d,p,v,m)
    h,x=history_rows(t)
    d1=(h.delivery==1).values
    x.loc[d1,'prev_ball']='.'          # unknown: neutral, the prior mixture is added below
    x['fielders_out']=4                # unknown: the expected five-fielder term is added below
    ssx=selection_offsets(d,x.drop(columns=['match_id','label'],errors='ignore'))
    both=pd.concat([t,x],ignore_index=True)
    pred,(B,W,bc,wc,ev)=one_fold(t,both,p,v,m,pri,fix=True);hh=ev[-1]
    adj=anonymous_update(hh,t,p,m,clf,W,wc);ba,bo=update_totals(t,hh,p,cf,B,W,bc,wc);prev=end_update(t,p,v,ef,B,bc)
    b,w,_=ids(both,p)
    z=pred['posterior']+.6*adj[w]+.5*(prev[b]+ba[b]+bo[w])+.6*np.r_[ss,ssx]
    zt,zx=z[:len(t)],z[len(t):].copy()
    fpow,_=post_power(pri['power']+power_likelihood(t,p),pri['base'])
    need=(x.target-x.score).fillna(0).values
    zx+=np.where(need>40,1.,ndtr(fpow[p.index.get_indexer(x.batter_id)]))[:,None]*np.array(m['weights']['five'])
    for pr,typ in [(.043,'extra'),(.21,'boundary'),(.08,'wicket')]:zx[d1]+=pr*np.array(m['weights']['prev_'+typ])
    return zt,zx,h,x

def main(data,raw_path=None,five=False):
    t0=time.time()
    beta,lam=learn_same(data,five)
    print('five-trend', 'ON beta '+str(np.round(beta,3).tolist()) if five else 'OFF','| same-batter lambda',dict(zip(LABELS,np.round(lam,3))),flush=True)
    d,t,p,v,_=load(data);cached=read(Path('probabilities/2026.npz'),t)
    zt,zx,h,x=test_logits_fixed(d,t,p,v)
    print('test generator reproduces cached: max abs diff %.3g'%abs(softmax(zt,1)-cached['generator']).max(),flush=True)
    if five:
        n5p,np_=five_shares(d,p);prior=(n5p+.5)/(np_+1);n5c,nc=five_shares(t,p)
        dlt=(((n5c+A0*prior)/(nc+A0))-prior)*np_/(np_+K5)
        zt=zt+dlt[p.index.get_indexer(t.batter_id)][:,None]*beta;zx=zx+dlt[p.index.get_indexer(x.batter_id)][:,None]*beta
    yx=h.label.map({l:i for i,l in enumerate(LABELS)}).values
    same=h.batter_id.values==t.batter_id.values[h.source_index]
    assert (h.offset>0).all()
    R=np.eye(7)[yx]-softmax(zx,1);r=np.zeros((len(t),7));np.add.at(r,h.source_index.values[same],R[same])
    G=softmax(zt+r*lam,1)
    raw=np.load(raw_path,allow_pickle=False) if raw_path else cached['reference_raw']
    assert raw.shape==(len(t),7) and np.isfinite(raw).all()
    Q=.75*G+.25*apply(raw,get_factors(2026))
    z=macro_rule(Q,np.ones(len(t)))
    out=pd.DataFrame({'id':t.id,'label':np.array(LABELS)[z]})
    order=pd.read_csv(Path(data)/'sample_submission.csv').id
    assert (order.values==out.id.values).all()
    name='submission_full_candidate_fixed%s.csv'%('_five' if five else '')
    out.to_csv(name,index=False,lineterminator='\n')
    print('wrote',name,round(time.time()-t0),'s')
    print('class counts',out.label.value_counts().reindex(LABELS).to_dict())
    for f,desc in [('submission_generator_blend.csv','0.4620 upload'),('submission_full_candidate.csv','full candidate (0.462)'),('submission_samebatter.csv','samebatter.py')]:
        if Path(f).exists():
            u=pd.read_csv(f);assert (u.id.values==out.id.values).all()
            print('rows changed vs %-32s %d'%(f+' ('+desc+'):',int((u.label.values!=out.label.values).sum())))
if __name__=='__main__':
    a=[s for s in sys.argv[1:] if s!='--five']
    main(a[0],a[1] if len(a)>1 else None,'--five' in sys.argv)
