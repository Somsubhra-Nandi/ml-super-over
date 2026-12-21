"""Stage 2 variants on the rebuilt generator validation (exp_validate.py). Run from mso/:

  python exp_variants.py ..\\ml-super-over-dataset

Variants (each on top of the same-batter update unless named 'raw'):
  samebatter   residual (outcome - generator) of earlier balls the SAME batter faced in the row's own over,
               rebuilt from this_over (history.backtrack), added to the logits with a per-class strength
  no_totals    drop the .5*(bat_totals[b] + bowl_totals[w]) term
  rel_totals   player-relative running totals (totals_rel.py) in place of totals.py
  five_trend   change in a batter's non-forced five-fielder share (current-season support vs earlier seasons),
               shrunk for short histories, times a learned 7-vector
Learned strengths (per-class lambda, five-trend vector) are cross-fitted: for fold f they are fitted on the
other two folds' rows of the same season (those rows' labels only), then applied to fold f.
Leave-match-out is tested separately in exp_lmo.py.
"""
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from exp_validate import *
from posterior import power_likelihood
from history import backtrack
from scipy.optimize import minimize
import totals_rel

def rel_totals(data,yr):
    """Bat/bowl totals updates with the player-relative mapping, per fold (reuses the same posterior)."""
    out=E/f'rel_{yr}.npz'
    if out.exists():return dict(np.load(out))
    d,t,p,v,_=load(data);tr,x,m=setup(d,t,p,v,yr)
    pri=structural_prior(tr,p,v,m);clf=fit_anonymous(tr,p);coef=fit_totals(tr,p,m);ef=end_fit(tr,p,v,m)
    rc=totals_rel.fit_totals(tr,p,m,v)
    res={k:np.zeros((len(x),7)) for k in ['ba','bo']}
    for f in range(3):
        j,comp,o=fold_parts(x,f,p,v,m,pri,clf,coef,ef)
        ba,bo=totals_rel.update_totals(o['one'],backtrack(o['one']),p,rc,o['B'],o['W'],o['bc'],o['wc'])
        res['ba'][j]=ba[o['b']];res['bo'][j]=bo[o['w']]
    np.savez_compressed(out,**res);return res

def five_shares(df,p):
    """(fives, non-forced states) per player, as in model.field_profile (chase needing > 40 excluded)."""
    o=power_likelihood(df,p);return o[:,0],o.sum(1)
def five_trend_feature(data,yr,a0=12.,k=40.):
    """Per row: shrunk change in the batter's five-fielder share, current support vs earlier seasons."""
    out=E/f'five_{yr}.npy'
    if out.exists():return np.load(out)
    d,t,p,v,_=load(data);tr,x,m=setup(d,t,p,v,yr)
    n5p,np_=five_shares(tr,p);prior=(n5p+.5)/(np_+1)
    feat=np.zeros(len(x))
    for f in range(3):
        s,_=two_draws(x,f);j=np.flatnonzero(folds(x)==f)
        n5c,nc=five_shares(s,p)
        cur=(n5c+a0*prior)/(nc+a0)                 # current share shrunk toward the batter's own history
        dlt=(cur-prior)*np_/(np_+k)                 # less weight when the earlier history is short
        feat[j]=dlt[p.index.get_indexer(x.batter_id.iloc[j])]
    np.save(out,feat);return feat

def same_batter_index(x):
    """Pairs (row, earlier row of the same over) where the rebuilt earlier striker is the row's batter."""
    h=backtrack(x)
    earlier=(h.source_index-h.offset).to_numpy();src=h.source_index.to_numpy()
    assert (x.label.values[earlier]==h.label.values).mean()>.999
    assert (x.batter_id.values[earlier][h.batter_id.notna()]==h.batter_id.dropna().values).mean()>.999
    same=(h.batter_id.values==x.batter_id.values[src])
    return src[same],earlier[same]

def same_residual(x,G,pairs):
    y=codes(x);R=np.eye(7)[y]-G
    r=np.zeros_like(G);np.add.at(r,pairs[0],R[pairs[1]]);return r

def softmax_rows(z):return softmax(z,1)
def fit_strength(Z,F,y,w,kind):
    """kind 'diag': z + F*lam (lam per class); 'vec': z + f[:,None]*beta. Weighted log loss, small ridge."""
    rows=np.arange(len(y))
    def fn(c):
        add=F*c if kind=='diag' else F[:,None]*c[None,:]
        q=softmax(Z+add,1);loss=-(w*np.log(q[rows,y])).sum()/w.sum()+1e-4*(c**2).sum()
        g=q.copy();g[rows,y]-=1;g*=w[:,None]/w.sum()
        grad=(g*F).sum(0) if kind=='diag' else F@g
        return loss,grad+2e-4*c
    return minimize(fn,np.zeros(7),jac=True,method='L-BFGS-B',bounds=[(-2,2)]*7 if kind=='diag' else None).x
def crossfit(Z,F,x,ff,kind):
    y=codes(x);w=wgt(x);w=w/w.mean();out=Z.copy();coefs=[]
    for f in range(3):
        tr=ff!=f;c=fit_strength(Z[tr],F[tr],y[tr],w[tr],kind);coefs.append(c)
        out[ff==f]=Z[ff==f]+(F[ff==f]*c if kind=='diag' else F[ff==f][:,None]*c[None,:])
    return out,np.array(coefs)

def variant_logits(r,rel,five_f,x,ff,pairs,no_totals=False,use_rel=False,five=False,same=True):
    z=r['posterior']+r['anon']+.5*r['prev']+.6*r['ss']
    if not no_totals:
        z=z+.5*((rel['ba']+rel['bo']) if use_rel else (r['ba']+r['bo']))
    info={}
    if five:z,info['five']=crossfit(z,five_f,x,ff,'vec')
    if same:
        rr=same_residual(x,softmax(z,1),pairs)
        z,info['lam']=crossfit(z,rr,x,ff,'diag')
    return z,info

VARIANTS={'baseline (raw)':dict(same=False),
          'samebatter':dict(),
          'samebatter+no_totals':dict(no_totals=True),
          'samebatter+rel_totals':dict(use_rel=True),
          'samebatter+five_trend':dict(five=True),
          'samebatter+rel_totals+five_trend':dict(use_rel=True,five=True),
          'samebatter+no_totals+five_trend':dict(no_totals=True,five=True)}

if __name__=='__main__':
    data=sys.argv[1];only=sys.argv[2:] or list(VARIANTS)
    rows=[];allres={}
    for yr in [2024,2025]:
        x,r=base(data,yr);ff=r['fold'];rel=rel_totals(data,yr);five_f=five_trend_feature(data,yr)
        pairs=same_batter_index(x)
        cached=read(Path(f'probabilities/{yr}.npz'),x)
        for name in only:
            z,info=variant_logits(r,rel,five_f,x,ff,pairs,**VARIANTS[name]);G=softmax(z,1)
            res={'gen':evaluate(x,G,ff)}
            if yr==2025:res['blend']=evaluate(x,.75*G+.25*cached['reference_adjusted'],ff)
            allres.setdefault(name,{})[yr]=res
            print(yr,'%-34s gen %s'%(name,fmt(res['gen'])),('| blend '+fmt(res['blend'])) if yr==2025 else '',flush=True)
            if 'lam' in info and name=='samebatter':print('   lambda (per fold)',np.round(info['lam'],3).tolist())
            if 'five' in info:print('   five-trend beta (per fold)',np.round(info['five'],3).tolist())
    print('\n%-34s %9s %8s %9s %8s %8s  %s'%('variant','2024 ll','2024 F1','2025 ll','2025 F1','blendF1','blend folds'))
    for name,a in allres.items():
        b=a[2025]['blend']
        print('%-34s %9.5f %8.5f %9.5f %8.5f %8.5f  %s'%(name,a[2024]['gen']['ll'],a[2024]['gen']['f1'],a[2025]['gen']['ll'],a[2025]['gen']['f1'],b['f1'],' / '.join('%.5f'%q for q in b['folds'])))
    (E/'variants.json').write_text(json.dumps(allres,indent=1))
