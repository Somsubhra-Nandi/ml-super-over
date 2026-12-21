"""PLAYER-RELATIVE copy of totals.py: running totals are compared with what THAT player was expected to
produce (player expected rate from the fitted generator on training rows, shrunk to the population),
instead of a population constant.

Independent evidence from running totals at the start of the visible over.
Only the pre-over remainder is eligible. Published career data and historical
estimated ability are controls, with the same mapping in training and prediction.
"""
import numpy as np
import pandas as pd
from posterior import group_sum,M7
from sklearn.linear_model import Ridge

def pre_over(s,h=None):
    # Both survivors at over start can contribute, including the non-striker.
    s=s.reset_index(drop=True)
    if h is None:
        a=s[s.delivery==1].copy().reset_index(drop=True)
    else:
        assert np.array_equal(s.index,s.index.values)
        a=s.copy()
        first=h[h.delivery==1]
        assert len(first)==(s.delivery>1).sum()
        for col in ['batter_id','non_striker_id','batter_runs','batter_balls','non_striker_runs','non_striker_balls','bowler_runs','bowler_balls','bowler_wickets','score','wickets','balls_remaining']:
            a.loc[first.source_index,col]=first[col].to_numpy()
        assert (a.bowler_balls%6==0).all()
    def part(k):
        f=a[['over','innings','score','target','wickets','balls_remaining','pitch','dew',k+'_id',k+'_runs',k+'_balls','bowler_wickets']].copy()
        f=f.rename(columns={k+'_id':'player',k+'_runs':'r',k+'_balls':'b'})
        f['non']=int(k=='non_striker')
        return f.dropna(subset=['player'])
    bat=pd.concat([part('batter'),part('non_striker')],ignore_index=True)
    bowl=part('bowler')
    return bat[(bat.b>0)&(bat.over>=17)].copy(),bowl[(bowl.b>0)&(bowl.over>=18)].copy()
def latent(p,m,bat):
    w=m['weights']
    def off(k):return np.asarray(w[k])
    if bat:
        z=np.array([w.get('bat|'+i,[0.]*7) for i in p.index])
        z+=np.array([w.get('role|'+j,[0.]*7) for j in p.role])
        mean=(p.career_strike_rate.values-136)/24
        f=pd.Series(m['field']).reindex(p.index).fillna(pd.Series(mean,index=p.index)).values
        z+=(f-mean)[:,None]*off('field_proxy')
        z+=((p.career_strike_rate.values-130)/20)[:,None]*off('bat_sr')
        z+=((p.career_bat_avg.values-24)/10)[:,None]*off('bat_avg')
    else:
        z=np.array([w.get('bowl|'+i,[0.]*7) for i in p.index])
        z+=((p.career_economy.fillna(8).values-8)/.6)[:,None]*off('bowl_econ')
        z+=((p.career_bowl_sr.fillna(20).values-20)/3)[:,None]*off('bowl_sr')
    return z
def context(a,bat):
    b=a.b.to_numpy()
    age=(a.over-16).to_numpy()
    need=(a.target-a.score).fillna(0)
    rate=(6*need/a.balls_remaining).clip(upper=22)
    ch=a.innings-1
    z=[b/10,(b/15)**2,(b/20)**3,np.sqrt(b),np.minimum(b,16)/8,
       ch,a.wickets/4,(a.score-120)/30,rate/10,a.non,a.dew,
       a.pitch.eq('flat'),a.pitch.eq('slow'),a.pitch.eq('green'),np.log1p(b)]
    for j in range(1,5):
        u=1.*(age==j)
        z.extend([u,u*b/10,u*ch])
    if not bat:z.extend([b==j for j in (6,12,18,24,30)])
    return np.column_stack(z)
RUNS=np.array([0,1,2,4,6,0,1.])
def player_rates(tr,p,v,m,k=300):
    """Ratio of each player's expected death-over runs (and wickets) per ball to the population, from
    the generator's own probabilities on the training rows; shrunk with k pseudo-balls. Pre-season only."""
    from model import logits
    from scipy.special import softmax
    P=softmax(logits(tr,p,v,m),1)
    er=P@RUNS;ew=P[:,5]
    out=[]
    for col,vals in [('batter_id',[er]),('bowler_id',[er,ew])]:
        ix=p.index.get_indexer(tr[col]);n=np.bincount(ix,minlength=len(p))
        cols=[]
        for e in vals:
            g=e.mean();s=np.bincount(ix,weights=e,minlength=len(p))
            cols.append(((s+k*g)/(n+k))/g)
        out.append(np.column_stack(cols))
    return out
def normalize(a,bat,ratio=None):
    b=a.b.values
    if ratio is None:ratio=np.ones((len(a),1 if bat else 2))
    if bat:return ((a.r.values-1.25*ratio[:,0]*b)/(2+.25*b+np.minimum(b,9)**.6))[:,None]
    return np.column_stack([(a.r.values-1.35*ratio[:,0]*b)/(4+.30*b),a.bowler_wickets.values-.046*ratio[:,1]*b])
def exposure(a,bat):
    # First two death overs cannot contain a repeat bowler. At 24+ previous
    # balls there must have been a previous death over.
    if bat:return np.minimum(1.,a.b.values/4)*np.minimum((a.over.values-16)/2,1.)
    return np.where(a.b.values>=24,1.,(a.over.values-17)*.22)
def fit_totals(tr,p,m,v):
    out=[]
    rates=player_rates(tr,p,v,m)
    for bat,a,rt in zip([True,False],pre_over(tr),rates):
        x=context(a,bat)
        z=latent(p,m,bat)
        r=normalize(a,bat,rt[p.index.get_indexer(a.player)])
        X=np.c_[x,z[p.index.get_indexer(a.player)]*exposure(a,bat)[:,None]]
        reg=Ridge(alpha=90).fit(X,r)
        cov=np.atleast_2d(np.cov((r-reg.predict(X).reshape(r.shape)).T))
        out.append((z,reg,np.linalg.inv(cov),rt))
    return out
def update_totals(snap,h,p,coefs,B,W,bc,wc):
    updates=[]
    for bat,a,(z,reg,prec,rt),mu,cov in zip([True,False],pre_over(snap,h),coefs,[B,W],[bc,wc]):
        ix=p.index.get_indexer(a.player)
        assert ix.min()>=0
        e=exposure(a,bat)
        X=np.c_[context(a,bat),(z+mu[:,:7])[ix]*e[:,None]]
        r=normalize(a,bat,rt[ix])-reg.predict(X).reshape(len(X),-1)
        V=np.atleast_2d(reg.coef_)[:,-7:]
        g=group_sum((r@prec@V)*e[:,None],ix,len(p))
        hess=(V.T@prec@V)[None]*np.bincount(ix,weights=e**2,minlength=len(p))[:,None,None]
        post=np.linalg.inv(np.linalg.inv(cov[:,:7,:7])+hess)
        updates.append((post@g[:,:,None])[:,:,0])
    return updates
