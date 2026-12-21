"""Account for preferential sampling of short innings. Learn conditional expected
inverse duration from other seasons only. No held-out durations are used in this fit."""
import numpy as np
from protocol import codes,wgt
import lightgbm as lgb
import pandas as pd
def selection_offsets(train,x):
    def before(d):
        b=d.balls_remaining.to_numpy()
        # Approximate elapsed delivery number counting wides. Previous overs are unknown.
        i=30-b+1+(d.delivery-d.ball).to_numpy()+.28*(d.over-16).to_numpy()
        return b,i,d.wickets.to_numpy(),(d.target-d.score).fillna(250).to_numpy(),d.batter_balls.to_numpy(),d.non_striker_balls.to_numpy()
    def after(arr,y,run):
        b,i,w,need,bat,ns=arr
        y=np.broadcast_to(y,b.shape)
        run=np.broadcast_to(run,b.shape)
        left=b-(y!=6)
        rem=need-run
        wk=w+(y==5)
        face=np.where(y==5,0,np.where(run%2==1,ns,bat+1))
        rate=np.where(need>200,0,np.minimum(28,6*rem/left.clip(1)))
        return np.column_stack([left,wk,rem.clip(max=120),rate,face.clip(max=25),i+b-31,(b-1)%6,y==5,y==6,run>=4]),(left<=0)|(rem<=0)|(wk==10)
    y=codes(train)
    a=before(train)
    X,end=after(a,y,np.array([0,1,2,4,6,0,1])[y])
    target=30*wgt(train)
    model=lgb.LGBMRegressor(n_estimators=130,learning_rate=.07,num_leaves=19,
          min_child_samples=110,reg_lambda=7,objective='poisson',verbosity=-1,n_jobs=2,random_state=779)
    model.fit(X[~end],target[~end])
    u=before(x)
    # End-of-innings draws have exactly this inverse duration up to unknown prior wides.
    weights=[]
    for k,runs in enumerate([0,1,2,4,6,0,1,3]):
        z,terminal=after(u,min(k,6) if k!=7 else 2,runs)
        q=model.booster_.predict(z,num_threads=2)
        q=np.where(terminal,30/u[1],np.minimum(q,30/(u[1]+1)))
        weights.append(q)
    weights[2]=.855*weights[2]+.145*weights[-1]
    z=np.log(np.column_stack(weights[:7]).clip(.35))
    return z-z.mean(1,keepdims=True)
