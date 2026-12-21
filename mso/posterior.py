"""Gaussian player priors and full-covariance posterior updates from visible evidence."""
import numpy as np
import pandas as pd
from scipy.special import softmax,ndtr,log_ndtr
from scipy.optimize import minimize
from model import logits,field_profile,SPIN_AXIS,BAT_COV,BOWL_COV,prior_penalty
from protocol import codes,LABELS
from history import backtrack

AX=SPIN_AXIS.copy()
I7=np.eye(7)
M7=I7-1/7
# Approximate structural prior. One dominant change in boundary hitting by season.
BREAK=np.array([-.10,-.065,-.04,.14,.15,-.05,-.035])
PITCH=np.array([-.03,-.015,.005,.03,.065,-.05,-.005])
def group_sum(z,idx,n):
    ans=np.zeros((n,)+z.shape[1:])
    np.add.at(ans,idx,z)
    return ans
def fisher(p):
    return p[:,:,None]*(I7-p[:,None,:])
def project(sp):
    s=np.empty((len(sp),7,8))
    s[:,:,:7]=I7
    s[:,:,7]=sp[:,None]*AX
    return s
def hess(p,bat,bow,spin,n):
    hb=np.zeros((n,8,8));hw=np.zeros((n,7,7))
    for j in range(0,len(p),24000):
        sl=slice(j,j+24000)
        info=fisher(p[sl])
        a=project(spin[sl])
        np.add.at(hb,bat[sl],a.swapaxes(1,2)@info@a)
        np.add.at(hw,bow[sl],info)
    return hb,hw
def power_likelihood(d,p):
    f=field_profile(d).reindex(p.index)
    size=f['size'].fillna(0).to_numpy()
    n5=(f['five']*f['size']).fillna(0).to_numpy()
    return np.column_stack([n5,size-n5])
def post_power(obs,base,sd=.83):
    grid=np.linspace(-4.8,4.8,161)
    logdens=obs[:,0,None]*log_ndtr(grid)+obs[:,1,None]*log_ndtr(-grid)-.5*((grid-base[:,None])/sd)**2
    probs=softmax(logdens,1)
    mu=probs@grid
    return mu,probs@(grid**2)-mu**2
def ids(x,p):
    i=p.index.get_indexer(x.batter_id);j=p.index.get_indexer(x.bowler_id)
    assert i.min()>=0 and j.min()>=0
    return i,j,x.field_plan.str.startswith('spin').to_numpy(dtype=float)-.33
def structural_prior(tr,p,v,m):
    b,w,spin=ids(tr,p)
    n=len(p)
    probs=softmax(logits(tr,p,v,m),1)
    bh,wh=hess(probs,b,w,spin,n)
    bp=np.zeros((8,8))
    bp[:7,:7]=prior_penalty('bat')
    bp[7,7]=.82
    wp=prior_penalty('bowl')
    bc=np.linalg.inv(bh+bp);wc=np.linalg.inv(wh+wp)
    base=(p.career_strike_rate.to_numpy()-136.)/24
    power=power_likelihood(tr,p)
    f0=pd.Series(m['field']).reindex(p.index).fillna(pd.Series(base,index=p.index)).values
    bnew=np.bincount(b,minlength=n)==0
    wnew=np.bincount(w,minlength=n)==0
    # Expected change in the residual skill after a revision to the prior mean.
    adj=(bc@bp)[:,:,:7]@np.asarray(m['weights']['field_proxy'])
    return dict(bc=bc,wc=wc,base=base,power=power,f0=f0,bnew=bnew,wnew=wnew,adj=adj)
def conditional_evidence(snap,p,v,m,f_all,prior_history=None):
    h=backtrack(snap) if prior_history is None else prior_history
    a=h[h.batter_id.notna()].reset_index(drop=True)
    meta=snap.loc[a.source_index].reset_index(drop=True)
    for col in ['innings','target','pitch','field_plan','dew','over','venue_id']:a[col]=meta[col]
    a['ball']=a.bowler_balls%6+1
    prefix=[text.split()[:j-1] for text,j in zip(meta.this_over,a.delivery)]
    a['this_over']=[' '.join(e) for e in prefix]
    a['prev_ball']=['2' if e and e[-1]=='3' else e[-1] if e else '.' for e in prefix]
    a['fielders_out']=4
    z=logits(a,p,v,m)
    ib,iw,sp=ids(a,p)
    field=np.where(a.target-a.score>40,1.,ndtr(f_all[ib]))
    z+=field[:,None]*np.array(m['weights']['five'])
    # Before the start of the visible over, feedback is missing.
    # Smooth over a modest prior frequency of wides, boundaries and dismissals.
    first=a.delivery.eq(1).to_numpy()
    for pr,typ in [(.043,'extra'),(.21,'boundary'),(.08,'wicket')]:
        z[first]+=pr*np.array(m['weights']['prev_'+typ])
    z[:,5]=-100.
    return z,ib,iw,sp,codes(a),h
def apply_delta(B,W,b,w,sp):
    return B[b,:7]+W[w]+(sp*B[b,7])[:,None]*AX
def conditional_map(ev,bprior,wprior,offset,trust=.9):
    z,b,w,sp,y,_=ev
    n=len(bprior)
    base=z+apply_delta(offset,np.zeros((n,7)),b,w,sp)
    # Optimize in standardized coordinates, preconditioned on likely information.
    H,J=hess(softmax(base,1),b,w,sp,n)
    ib=np.linalg.inv(bprior);iw=np.linalg.inv(wprior)
    A=np.linalg.cholesky(np.linalg.inv(ib+trust*H))
    D=np.linalg.cholesky(np.linalg.inv(iw+trust*J))
    def unpack(x):
        vec=x.reshape(-1,15)
        return (A@vec[:,:8,None])[:,:,0],(D@vec[:,8:,None])[:,:,0]
    rows=np.arange(len(b))
    def fn(x):
        be,wo=unpack(x)
        q=softmax(base+apply_delta(be,wo,b,w,sp),1)
        gb=(ib@be[:,:,None])[:,:,0]
        gw=(iw@wo[:,:,None])[:,:,0]
        loss=-trust*np.log(q[rows,y]).sum()+.5*((gb*be).sum()+(gw*wo).sum())
        q[rows,y]-=1
        q*=trust
        np.add.at(gb[:,:7],b,q)
        np.add.at(gb[:,7],b,(q@AX)*sp)
        np.add.at(gw,w,q)
        ga=np.einsum('nij,ni->nj',A,gb)
        gd=np.einsum('nij,ni->nj',D,gw)
        return loss,np.concatenate([ga,gd],axis=1).ravel()
    opt=minimize(fn,np.zeros(n*15),jac=True,method='L-BFGS-B',options={'maxiter':55,'ftol':1e-9})
    assert np.isfinite(opt.fun)
    B,W=unpack(opt.x)
    B+=offset
    hh,jj=hess(softmax(z+apply_delta(B,W,b,w,sp),1),b,w,sp,n)
    return B,W,np.linalg.inv(ib+trust*hh),np.linalg.inv(iw+trust*jj)
def predictive_adjustment(Bcov,Wcov,b,w,sp,z):
    q=softmax(z,1)
    a=project(sp)
    C=a@Bcov[b]@a.swapaxes(1,2)+Wcov[w]
    # Second-order Gaussian integration of logits. Damp when variance is large.
    diag=C.diagonal(axis1=1,axis2=2)
    correction=(.5*diag-(C@q[:,:,None])[:,:,0])/(1+diag.mean(1)[:,None])
    return correction
def one_fold(snap,x,p,v,m,prior,trust=.9,fix=False,use_field=True,prior_history=None):
    obs=prior["power"]+(power_likelihood(snap,p) if use_field else 0.)
    f,s2=post_power(obs,prior['base'])
    df=f-prior['f0']
    offset=prior['adj']*df[:,None]
    bprior=prior['bc'].copy()
    wprior=prior['wc'].copy()
    bprior+=s2[:,None,None]*prior['adj'][:,:,None]*prior['adj'][:,None,:]
    known=~prior['bnew']
    bprior[known,:7,:7]+=np.outer(BREAK,BREAK)*1.4+.004*M7
    wprior[~prior['wnew']]+=np.outer(PITCH,PITCH)*1.35+.002*M7
    ev=conditional_evidence(snap,p,v,m,f,prior_history)
    if fix:
        from prefix import correct_prefix
        ev=correct_prefix(ev,snap)
    b,w,sp=ids(x,p)
    z0=logits(x,p,v,m)
    zf=z0+apply_delta(offset,np.zeros((len(p),7)),b,w,sp)
    B,W,bc,wc=conditional_map(ev,bprior,wprior,offset,trust)
    z=z0+apply_delta(B,W,b,w,sp)
    adj=predictive_adjustment(bc,wc,b,w,sp,z)
    return {'base':z0,'field':zf,'map':z,'posterior':z+adj,'half':z+.5*adj},(B,W,bc,wc,ev)
