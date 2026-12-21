"""Adjust likelihood of a token appearing before a sampled snapshot.
Learn the rate of partly anonymous wickets from past seasons only."""
import numpy as np
import pandas as pd
from scipy.special import expit,softmax
from protocol import codes,wgt
import lightgbm as lgb
from posterior import group_sum,M7
def correct_prefix(ev,s):
    z,b,w,sp,y,h=ev
    a=h[h.batter_id.notna()]
    r=s.iloc[a.source_index].reset_index(drop=True)
    # Chance of seeing a later snapshot depends on legal deliveries left in over.
    left=5-(a.bowler_balls.to_numpy()%6)
    need=r.target.fillna(1e4).to_numpy()-a.score.to_numpy()
    z=z.copy()
    z[:,6]+=np.log((left+1.)/left.clip(.04))
    z[left==0,6]+=25
    for k,run in enumerate([0,1,2,4,6,0,1]):
        z[need<=run,k]=-100.
    z[need==3,2]+=np.log(.855)
    return z,b,w,sp,y,h
def anonymous_features(d,p):
    def z(e):return np.asarray(e,dtype=float)
    c=d.innings-1
    need=(d.target-d.score).fillna(200)
    rrr=(6*need/d.balls_remaining).clip(upper=25)*c
    sp=d.field_plan.str.startswith('spin')
    return np.stack([z(x) for x in [rrr,need.clip(upper=50),d.balls_remaining,d.wickets,
        d.bowler_balls%6,d.delivery-d.bowler_balls%6,d.dew,sp,
        d.pitch.eq('green')&~sp,d.pitch.eq('slow')&sp,
        d.pitch.eq('flat'),d.prev_ball.eq('W'),d.prev_ball.eq('wd'),
        d.prev_ball.isin(['4','6']),d.field_plan.eq('short_ball_field'),d.field_plan.eq('wide_line_field'),
        d.field_plan.eq('spin_deep')]],1)
def fit_anonymous(train,p):
    # Each prior event appears once for every eligible later snapshot in that over.
    distance=train.groupby(['match_id','innings','over']).cumcount(ascending=False).values
    active=distance>0
    used=train.loc[active].copy()
    used.loc[used.delivery==1,'prev_ball']='?'
    wts=(distance*wgt(train))[active]
    m=lgb.LGBMClassifier(n_estimators=135,learning_rate=.05,num_leaves=12,min_child_samples=140,reg_lambda=5,random_state=111,n_jobs=2,verbosity=-1)
    m.fit(anonymous_features(used,p),used.label.eq('wicket').astype(int),sample_weight=wts/wts.mean())
    return m
def anonymous_update(h,snap,p,m,clf,wo,wc):
    a=h.copy()
    q=snap.iloc[a.source_index].reset_index(drop=True)
    for col in ['innings','target','pitch','field_plan','dew','over']:a[col]=q[col]
    a['prev_ball']=[tx.split()[i-2] if i>1 else '?' for tx,i in zip(q.this_over,a.delivery)]
    logits=clf.booster_.predict(anonymous_features(a,p),raw_score=True,num_threads=2)
    # Relative log-odds of wicket against a context-marginalized opponent.
    idx=p.index.get_indexer(a.bowler_id)
    base=np.array([m['weights'].get('bowl|'+j,[0.]*7) for j in p.index])+wo
    for attr,center,scale,key in [('career_economy',8.,.6,'bowl_econ'),('career_bowl_sr',20.,3,'bowl_sr')]:
        base+=((p[attr].fillna(center).to_numpy()-center)/scale)[:,None]*np.array(m['weights'][key])
    axis=np.array([-.32,-.30,-.06,-.12,-.13,1.,-.07])*.82
    prob=expit(logits+(base@axis)[idx]-.1)
    g=np.bincount(idx,weights=(a.label=='wicket').astype(float).values-prob,minlength=len(p))
    u=np.bincount(idx,weights=prob*(1-prob),minlength=len(p))
    h1=wc@axis
    # A single Newton step with a covariance-aware shrinkage denominator.
    return h1*(g/(1+u*(h1@axis)))[:,None]
