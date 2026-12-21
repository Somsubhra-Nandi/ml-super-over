"""Penalized multinomial surrogate for the seven outcomes.

All training and playback paths use the same feature functions. No row IDs,
match IDs, future deliveries or current labels enter the feature matrix.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
import pandas as pd
from scipy.special import ndtri, softmax
from scipy.optimize import minimize
from scipy import sparse
from history import LABELS

def field_profile(df):
    """Remove the deterministic >40 override before estimating batter tendencies."""
    u=df[(df.target-df.score).fillna(0)<=40]
    g=u.groupby('batter_id',observed=True).fielders_out.agg(['mean','size'])
    g['five']=g['mean']-4
    g['p']=(g.five*g['size']+.5)/(g['size']+1)
    return g

def design(df,players,venues,profiles=None,variant="core"):
    # Numeric and categorical parts are built separately to permit unseen IDs.
    t=players.loc[df.batter_id].reset_index(drop=True)
    l=players.loc[df.bowler_id].reset_index(drop=True)
    v=venues.loc[df.venue_id].reset_index(drop=True)
    d=df.reset_index(drop=True)
    sp=d.field_plan.str.startswith('spin').astype(int)
    bb=d.batter_balls
    ch=(d.innings==2).astype(int)
    need=(d.target-d.score).fillna(0)
    rate=6*need/d.balls_remaining
    ov=d.over
    ex=d.delivery-d.ball
    prev=d.prev_ball
    hist=d.this_over.astype('object').fillna('')
    bounds=hist.str.count('[46]')
    rate_prior=(t.career_strike_rate-136.)/24
    power=d.batter_id.map(profiles or {}).astype(float)
    vals={
       'intercept':np.ones(len(d)),
       'bat_sr':(t.career_strike_rate-130.)/20,
       'bat_avg':(t.career_bat_avg-24.)/10,
       'bowl_econ':(l.career_economy-8.)/.6,
       'bowl_sr':(l.career_bowl_sr-20.)/3,
       'field_proxy':power.fillna(rate_prior)-rate_prior,
       'green_pace':d.pitch.eq('green')*(1-sp),
       'slow_spin':d.pitch.eq('slow')*sp,
       'dew':d.dew,'dew_spin':d.dew*sp,
       'boundary5':(v.boundary_m-68.)/5,
       'height500':(v.altitude_m-400.)/500,
       'five':d.fielders_out-4,
       'late_first':(ov-18)*(1-ch)/2,
       'late_chase':(ov-18)*ch/2,
       'chase':ch,
       'pressure':ch*(rate.clip(4,19)-12)/6,
       'easy':ch*(need<d.balls_remaining),
       'settled':(bb.clip(upper=27)-15)/15,
       'new':bb<3,
       'form':(d.batter_runs-1.25*bb)/10,
       'expense':(d.bowler_runs-1.35*d.bowler_balls)/10,
       'prev_wicket':prev.eq('W'),
       'prev_extra':prev.eq('wd'),
       'prev_boundary':prev.isin(['4','6']),
       'one_extra':ex==1,'two_plus_extras':ex>=2,
       'ball':(d.ball-3.5)/3,
       'boundaries':bounds,
       'dots':hist.str.count(r'\.'),
       'over_wickets':hist.str.count('W'),
       'wickets':(d.wickets-4)/3
    }
    cat={'role':t.role,'style':l.bowl_style,
         'hand_style':t.bat_hand.astype('object')+'_'+l.bowl_style.astype('object'),
         'plan':d.field_plan,'pitch':d.pitch,'bat':d.batter_id,'bowl':d.bowler_id,
         'spinbat':d.batter_id}
    if variant=='linear':
        vals['pressure']=ch*(rate.clip(upper=65)-12)/6
        vals['settled']=(bb-15)/15
    if variant not in ('core','linear','no_steps'):
        from variants import additional
        additional(vals,d,variant)
    return vals,cat,sp

# Approximate prior covariances on centered log-odds, based on exploratory
# 2022-24 fits. The low dimensional structures below are modeling decisions.
BAT_COV=np.array([
 [.277,-.203,-.191,-.034,.074,.007,.070],
 [-.203,.327,.275,-.167,-.061,-.110,-.061],
 [-.191,.275,.290,-.146,-.063,-.106,-.059],
 [-.034,-.167,-.146,.406,-.037,-.011,-.012],
 [.074,-.061,-.063,-.037,.109,-.030,.008],
 [.007,-.110,-.106,-.011,-.030,.288,-.038],
 [.070,-.061,-.059,-.012,.008,-.038,.091]])
BOWL_COV=np.array([
 [.306,.014,.015,-.119,-.166,-.050,.001],
 [.014,.043,.022,.017,.023,-.044,-.076],
 [.015,.022,.056,.014,.013,-.053,-.067],
 [-.119,.017,.014,.123,.113,-.029,-.119],
 [-.166,.023,.013,.113,.185,-.025,-.143],
 [-.050,-.044,-.053,-.029,-.025,.340,-.138],
 [.001,-.076,-.067,-.119,-.143,-.138,.542]])
SPIN_AXIS=np.array([.10,.13,.05,-.46,-.58,.65,.11])
SPIN_AXIS-=SPIN_AXIS.mean()
COV={'bat':BAT_COV,'bowl':BOWL_COV,'spinbat':np.outer(SPIN_AXIS,SPIN_AXIS)}
def prior_penalty(key):
    a=COV[key]
    val,vec=np.linalg.eigh(a)
    val=np.where(val<.075,.012,val*1.18)
    return (vec*(1/val))@vec.T

def matrix(inputs,skip=()):
    vals,cat,sp=inputs
    blocks=[]; names=[]; pen=[]; groups={}
    for k,v in vals.items():
        if k in skip:continue
        blocks.append(sparse.csr_matrix(np.asarray(v,dtype=float).reshape(-1,1)))
        names.append(k)
        pen.append(.01 if k=='intercept' else 2.)
    for k,v in cat.items():
        if k in skip:continue
        idx,levels=pd.factorize(v,sort=True)
        assert idx.min()>=0
        col=np.ones(len(v)) if k!='spinbat' else np.asarray(sp)-.33
        blocks.append(sparse.csr_matrix((col,idx,np.arange(len(v)+1)),shape=(len(v),len(levels))))
        start=len(names)
        names.extend([k+'|'+str(g) for g in levels])
        groups[k]=slice(start,len(names))
        pen.extend([{'role':15,'style':25,'hand_style':15}.get(k,2.)]*len(levels))
    return sparse.hstack(blocks,format='csr'),names,np.array(pen),groups

def fit(df,players,venues,skip=(),maxiter=650,variant="core",warm=None):
    profile=field_profile(df)
    power=dict(zip(profile.index,ndtri(profile.p)))
    X,names,pen,groups=matrix(design(df,players,venues,power,variant),skip)
    extra={k:prior_penalty(k)-2*np.eye(7) for k in COV if k in groups}
    rows=np.arange(len(df))
    y=pd.Categorical(df.label,categories=LABELS).codes
    assert (y>=0).all()
    # A change of coordinates speeds up the optimization of sparse player effects.
    diag=X.power(2).sum(axis=0).A1*.10
    S=np.repeat(np.eye(7)[None,:,:],X.shape[1],axis=0)*((diag+pen)**-.5)[:,None,None]
    for k,mat in extra.items():
        val,vec=np.linalg.eigh(mat+2*np.eye(7))
        scale=(diag[groups[k],None]+val)**-.5
        S[groups[k]]=(vec[None,:,:]*scale[:,None,:])@vec.T
    def scale(u):
        return np.einsum('ijk,ik->ij',S,u.reshape(-1,7))
    def fun(u):
        w=scale(u)
        pw=w*pen[:,None]
        for k,mat in extra.items():pw[groups[k]]+=w[groups[k]]@mat
        z=X@w
        np.exp(z,out=z)
        z/=z.sum(axis=1,keepdims=True)
        cost=-np.log(z[rows,y]).sum()+.5*(pw*w).sum()
        z[rows,y]-=1
        return cost,scale(X.T@z+pw).ravel()
    init=np.zeros(X.shape[1]*7)
    if warm is not None:
        ref=np.array([warm['weights'].get(k,[0.]*7) for k in names])
        init=np.linalg.solve(S,ref[:,:,None]).ravel()
    opt=minimize(fun,init,method='L-BFGS-B',jac=True,
                 options={'ftol':3e-9,'maxiter':maxiter,'maxcor':15})
    if not np.isfinite(opt.fun):raise FloatingPointError(opt.message)
    return dict(variant=variant,weights=dict(zip(names,scale(opt.x).tolist())),field=power,
                iterations=int(opt.nit),optimization=str(opt.message),labels=LABELS)

def logits(df,players,venues,model):
    vals,cat,sp=design(df,players,venues,model['field'],model.get('variant','core'))
    weights=model['weights']
    z=np.zeros((len(df),7))
    for k,v in vals.items():
        if k in weights:z+=np.asarray(v,dtype=float)[:,None]*np.asarray(weights[k])
    for k,v in cat.items():
        ids,key=pd.factorize(v,sort=False)
        block=np.array([weights.get(k+'|'+str(g),[0.]*7) for g in key])[ids]
        if k=='spinbat':block*=(np.asarray(sp)-.33)[:,None]
        z+=block
    return z

def macro_rule(probs,w):
    """Soft-count fixed point for macro-F1. No evaluation labels used."""
    w=w/w.sum()
    truth=probs.T@w
    pred=truth.copy()
    tp=truth*.45
    for _ in range(25):
        score=(probs-tp/(truth+pred))/(truth+pred)
        j=score.argmax(1)
        pred=.65*pred+.35*np.bincount(j,weights=w,minlength=7)
        tp=.65*tp+.35*np.bincount(j,weights=w*probs[np.arange(len(w)),j],minlength=7)
    return j

def metrics(y,probs,w):
    pred=macro_rule(probs,w)
    m=np.bincount(y.astype(int)*7+pred,weights=w,minlength=49).reshape(7,7)
    f1=2*np.diag(m)/(m.sum(0)+m.sum(1))
    return dict(log_loss=float(np.average(-np.log(probs[np.arange(len(y)),y]),weights=w)),
                macro_f1=float(f1.mean()),per_class=f1.tolist())
