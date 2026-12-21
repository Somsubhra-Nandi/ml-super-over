"""Controlled signal tests. Only pre-delivery inputs are used to infer past outcomes."""
from protocol import *
from model import softmax
from posterior import group_sum,structural_prior,one_fold,ids,AX
from prefix import fit_anonymous,anonymous_update
from totals import latent,fit_totals,update_totals
from experiments import offset
from scipy.optimize import minimize
def previous(df,players,venues):
    # Only first deliveries of overs 17–20 can expose a new, unambiguous previous label.
    a=df[(df.delivery==1)&(df.over>16)&df.prev_ball.isin(['.','1','4','6'])].copy()
    if 'label' in a.columns:a=a.drop(columns=['label'])
    single=(a.prev_ball=='1')
    player=a.batter_id.where(single,a.non_striker_id)
    run=a.prev_ball.map({'.':0,'1':1,'4':4,'6':6})
    b=a.batter_balls.where(single,a.non_striker_balls)-1
    y=a.prev_ball.map({'.':0,'1':1,'4':2,'6':3}).to_numpy()
    j=players.index.get_indexer(player)
    assert j.min()>=0 and b.min()>=0
    ch=a.innings-1
    rem=(a.target-a.score+run).fillna(0)
    r=6*rem/(a.balls_remaining+1)
    ground=(a.venue_id.map(venues.boundary_m)-68)/5-(a.venue_id.map(venues.altitude_m)-400)/1900
    f=np.column_stack([np.ones(len(a)),(a.over-18)/2,ch,ch*(r.clip(4.5,18.75)-12)/6,
        (r<6)*ch,ground,b<3,b.clip(upper=26)/15,a.dew,a.pitch=='flat',a.pitch=='slow',a.pitch=='green'])
    return a,j,y,f
def end_fit(train,p,v,m):
    a,j,y,F=previous(train,p,v)
    assert np.array_equal(train.batter_id.iloc[a.index-1].to_numpy(),p.index.values[j])
    assert np.array_equal(codes(train.iloc[a.index-1]),np.array([0,1,3,4])[y])
    z=latent(p,m,True)[:,[0,1,3,4]]
    field=pd.Series(m['field']).reindex(p.index).fillna(0).values
    z+=np.array(m['weights']['five'])[[0,1,3,4]]*(np.tanh(.75*field[:,None])*.5)
    rows=np.arange(len(y))
    def loss(x):
        coef=x[:-1].reshape(-1,4)
        q=softmax(F@coef+x[-1]*z[j],1)
        val=-np.log(q[rows,y]).sum()+1.*(coef**2).sum()
        q[rows,y]-=1.
        return val,np.r_[(F.T@q+2*coef).ravel(),(q*z[j]).sum()]
    fit=minimize(loss,np.zeros(F.shape[1]*4+1),jac=True,method='L-BFGS-B')
    return fit.x[:-1].reshape(-1,4),fit.x[-1],z
def end_update(snap,p,v,model,B,bc):
    a,j,y,F=previous(snap,p,v)
    coef,scale,z=model
    C=np.eye(7)[[0,1,3,4]]*scale
    q=softmax(F@coef+scale*z[j]+B[j,:7]@C.T,1)
    g=group_sum((np.eye(4)[y]-q)@C,j,len(p))
    I=q[:,:,None]*(np.eye(4)-q[:,None,:])
    H=C.T@group_sum(I,j,len(p))@C
    return (np.linalg.inv(np.linalg.inv(bc[:,:7,:7])+H)@g[:,:,None])[:,:,0]
def run(path,yr,ns=5,dense=False):
    assert not dense or yr<2026
    suf='_rich' if dense else '' 
    d,t,p,v,_=load(path)
    tr,x=year_split(d,t,yr)
    m=json.loads(Path('fitfiles/shape_%d.json'%yr).read_text())
    clf=fit_anonymous(tr,p)
    pri=structural_prior(tr,p,v,m)
    coef=fit_totals(tr,p,m)
    ee=end_fit(tr,p,v,m)
    ss=offset(tr,x,yr)
    stats={}
    for seed in range(71,71+ns if yr!=2026 else 72):
        z={}
        for f,s,j in schedule(x,seed):
            if dense:
                s=x[folds(x)!=f].groupby(['match_id','innings','over'],sort=False).sample(n=1,random_state=seed).drop(columns='label').reset_index(drop=True)
                assert set(x.iloc[j].match_id).isdisjoint(s.match_id)
            xv=x.iloc[j].drop(columns=['label','match_id'],errors='ignore')
            b,w,sp=ids(xv,p)
            pred,(B,W,bc,wc,ev)=one_fold(s,xv,p,v,m,pri,fix=True)
            prior=anonymous_update(ev[-1],s,p,m,clf,W,wc)
            ba,bo=update_totals(s,ev[-1],p,coef,B,W,bc,wc)
            add=end_update(s,p,v,ee,B,bc)
            z0=pred['posterior']+.6*prior[w]
            # Keep the observed per-ball field in x. Ablate only the new season's
            # contribution to the across-match five-fielder frequency.
            other,(B2,W2,bc2,wc2,ev2)=one_fold(s,xv,p,v,m,pri,fix=True,use_field=False)
            p2=anonymous_update(ev2[-1],s,p,m,clf,W2,wc2)
            partial=other['posterior']+.6*p2[w]
            # Probability marginalized over pre-over total evidence.
            for key,val in dict(prefix=z0,without_frequency=partial,previous=z0+add[b],half_previous=z0+.5*add[b],
                  all_moderate=z0+.5*(add[b]+ba[b]+bo[w]),quarter_totals=z0+.25*(ba[b]+bo[w])).items():
                z.setdefault(key,np.zeros_like(ss))[j]=val
        probs={k:softmax(val+.6*ss,1) for k,val in z.items()}
        if seed==71:
            save(C/f'extra{suf}_{yr}.npz',x,**probs)
            assert np.allclose(probs['prefix'],np.load(C/f'shape{suf}_{yr}.npz')['unknown_wicket'])
        if yr==2026:
            a,j,y,feat=previous(t,p,v)
            q={'previous_known':len(j),'unseen_batter_previous':int((~p.index[j].isin(tr.batter_id)).sum()),
            'first_of_later_over':int(((x.delivery==1)&(x.over>16)).sum()),'labels':a.prev_ball.value_counts().to_dict()}
            (R/'extra_2026.json').write_text(json.dumps(q,indent=2))
            print(q)
        else:
            stats[seed]={k:score(x,arr) for k,arr in probs.items()}
            print(yr,seed,*[(k,round(v['ll'],6),round(v['f1'],6)) for k,v in stats[seed].items()],flush=True)
    if stats:(R/f'extra{suf}_{yr}.json').write_text(json.dumps(stats,indent=1))
if __name__=='__main__':
    import sys
    if '--rich' in sys.argv:
        for yr in [2024,2025]:run(sys.argv[1],yr,ns=4,dense=True)
    else:
        for yr in [2024,2025,2026]:run(sys.argv[1],yr)
