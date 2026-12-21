"""Leave-match-out test in a validation set-up that mimics the 2026 test. Run from mso/:

  python exp_lmo.py ..\\ml-super-over-dataset YEAR [draws]

In the test, each row is also a support snapshot, so its own over's visible history enters the player
posteriors used for that same row (and the same-batter update counts it again). The standard validation
never does this (current-season evidence only from other folds). Mimic per fold f and draw:
  T = one random delivery per (match, innings) of fold f (the test sampling law; scored unweighted)
  S = density.two_draws support from the other folds
  own : support S + T, predict T            (what rebuild_test.predict does on the test)
  lmo : T split into K=5 groups of matches; group g predicted from support S + (T without g)
The earlier balls of each T row's over are predicted under the same support (for the same-batter residual).
"""
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from exp_validate import *
from exp_variants import same_residual,five_shares
from history import backtrack
K=5
KEYS=['match_id','innings','over']

def merged_history(s):
    r=backtrack(s)
    for c in KEYS:r[c]=s[c].values[r.source_index]
    r['u']=r.batter_id.isna()
    return r.sort_values('u',kind='stable').drop_duplicates(KEYS+['delivery']).reset_index(drop=True)

def generator(s,a,ss_a,p,v,m,pri,clf,coef,ef):
    s=s.reset_index(drop=True);h=merged_history(s)
    b,w,_=ids(a,p)
    model,(B,W,bc,wc,ev)=one_fold(s,a,p,v,m,pri,fix=True,prior_history=h)
    adj=anonymous_update(h,s,p,m,clf,W,wc)
    one=s.drop_duplicates(KEYS).reset_index(drop=True)
    ba,bo=update_totals(one,backtrack(one),p,coef,B,W,bc,wc)
    other=end_update(s,p,v,ef,B,bc)
    return model['posterior']+.6*adj[w]+.5*(other[b]+ba[b]+bo[w])+.6*ss_a

def run(data,yr,draws=3):
    d,t,p,v,_=load(data);tr,x,m=setup(d,t,p,v,yr)
    pri=structural_prior(tr,p,v,m);clf=fit_anonymous(tr,p);coef=fit_totals(tr,p,m);ef=end_fit(tr,p,v,m)
    ss=np.load(E/f'base_{yr}.npz')['ss'];ff=folds(x)
    out={'own':[],'lmo':[]};meta=[];t0=time.time()
    for dr in range(draws):
        for f in range(3):
            s0,_=two_draws(x,f)
            T=x[ff==f].groupby(['match_id','innings'],sort=False).sample(1,random_state=1000+dr).index.to_numpy()
            # earlier rows of the same over (contiguous, delivery order) for the same-batter residual
            dl=x.delivery.values[T]
            E_=np.concatenate([np.arange(i-k+1,i) for i,k in zip(T,dl)]).astype(int)
            src=np.concatenate([np.full(k-1,q) for q,k in enumerate(dl)]).astype(int)
            assert (x.match_id.values[E_]==x.match_id.values[T[src]]).all() and (x.over.values[E_]==x.over.values[T[src]]).all()
            tgt=np.r_[T,E_]
            a=x.iloc[tgt].drop(columns=['label','match_id'])
            snapT=x.iloc[T].drop(columns='label')
            own=generator(pd.concat([s0,snapT],ignore_index=True),a,ss[tgt],p,v,m,pri,clf,coef,ef)
            grp=np.random.RandomState(dr).permutation(len(T))%K
            lmo=np.zeros_like(own)
            for g in range(K):
                keep=snapT.iloc[grp!=g]
                sel=np.r_[np.flatnonzero(grp==g),len(T)+np.flatnonzero(grp[src]==g)]
                lmo[sel]=generator(pd.concat([s0,keep],ignore_index=True),a.iloc[sel],ss[tgt[sel]],p,v,m,pri,clf,coef,ef)
            for k,z in [('own',own),('lmo',lmo)]:out[k].append(z)
            meta.append(dict(draw=dr,fold=f,T=T,E=E_,src=src))
            print(yr,'draw',dr,'fold',f,len(T),'rows',round(time.time()-t0),'s',flush=True)
    np.savez_compressed(E/f'lmo_{yr}.npz',**{f'{k}_{i}':z for k in out for i,z in enumerate(out[k])},
        **{f'T_{i}':mm['T'] for i,mm in enumerate(meta)},**{f'E_{i}':mm['E'] for i,mm in enumerate(meta)},
        **{f'src_{i}':mm['src'] for i,mm in enumerate(meta)})

def score_lmo(data,yr,lam):
    """Score own vs lmo on the mimic rows, with and without the same-batter update (strength lam)."""
    d,t,*_=load(data);_,x=year_split(d,t,yr);y=codes(x)
    z=np.load(E/f'lmo_{yr}.npz');n=len([k for k in z if k.startswith('T_')])
    ref=read(Path('probabilities/2025.npz'),x)['reference_adjusted'] if yr==2025 else None
    h=backtrack(x);bat_same={}
    res={}
    for kind in ['own','lmo']:
        for same in [False,True]:
            P=[];Y=[];R=[];F=[]
            for i in range(n):
                T,E_,src,Z=z[f'T_{i}'],z[f'E_{i}'],z[f'src_{i}'],z[f'{kind}_{i}']
                zt=Z[:len(T)]
                if same:
                    G=softmax(Z[len(T):],1)
                    # same batter? use rebuilt striker of the earlier ball (history.backtrack of the T rows)
                    hb=backtrack(x.iloc[T].reset_index(drop=True))
                    e=T[hb.source_index.values]-hb.offset.values
                    sm=hb.batter_id.values==x.batter_id.values[T[hb.source_index.values]]
                    pos={(int(q),int(ei)):k for k,(q,ei) in enumerate(zip(src,E_))}
                    rr=np.zeros_like(zt)
                    for q,ei,s_ in zip(hb.source_index.values,e,sm):
                        if s_:k=pos[(int(q),int(ei))];rr[q]+=np.eye(7)[y[ei]]-G[k]
                    zt=zt+rr*lam
                P.append(softmax(zt,1));Y.append(y[T]);F.append(np.full(len(T),i))
                if ref is not None:R.append(ref[T])
            P=np.concatenate(P);Y=np.concatenate(Y);F=np.concatenate(F);w=np.ones(len(Y))
            def ev(Q):
                pred=np.zeros(len(Y),dtype=int)
                for i in range(n):pred[F==i]=macro_rule(Q[F==i],w[F==i])
                return dict(ll=float(-np.log(Q[np.arange(len(Y)),Y]).mean()),f1=float(f1(cm(Y,pred,w)).mean()))
            r={'gen':ev(P)}
            if ref is not None:r['blend']=ev(.75*P+.25*np.concatenate(R))
            res[f'{kind}{"+samebatter" if same else ""}']=r
            print(yr,'%-16s'%(kind+('+same' if same else '')),r,flush=True)
    return res

if __name__=='__main__':
    data,yr=sys.argv[1],int(sys.argv[2])
    if len(sys.argv)<4 or sys.argv[3]!='score':run(data,yr,int(sys.argv[3]) if len(sys.argv)>3 else 3)
