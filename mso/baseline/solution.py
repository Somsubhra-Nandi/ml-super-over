"""
ML Super Over - full solution, version 2 (one file).

  python solution.py              trains on everything, writes submission.csv  (about 45-50 min on a laptop CPU)
  python solution.py --validate   honest check on the 2025 season (about 1.5-2 hours)

Needs: python -m pip install numpy pandas scikit-learn lightgbm catboost torch
Put it next to train.csv, test.csv, players.csv, venues.csv (or set the DATA environment variable to that folder).
Only the provided files are used.

How it works
 1. base()       turns each ball into numbers: run rate needed, how set the batter is, the over so far, ground size...
 2. recon()      `this_over` lists the earlier balls of the over. Walking backwards through it rebuilds who faced
                 each one and what happened: ~77,000 known balls from 2026, including players new that season.
                 (Each test row is from a different match, so this never reveals a test answer.)
 3. encs()       player skill: how often each outcome happened vs how often it was expected, pulled towards average
                 when a player has few balls.
 4. Four kinds of model, averaged:
      nnet on skill features  60%   small neural network that gets the skill numbers AND learns a vector per player
      LightGBM                20%   many small decision trees
      nnet, plain              10%  same network without the skill numbers
      CatBoost                10%   another decision-tree library, handles categories its own way
 5. Class weights: macro-F1 counts every class equally, so rare outcomes need a push. The weights are chosen
    to maximise the macro-F1 the model itself EXPECTS on the test set (no labels needed). On 2025 this beat
    weights tuned on labels by about 0.002.
"""
import os,sys,time
import numpy as np,pandas as pd,lightgbm as lgb,torch,torch.nn as nn
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
torch.set_num_threads(2)
D=os.environ.get('DATA','.')+'/'

LAB=['dot','single','double','four','six','wicket','extra'];K=7
def load():
    tr=pd.read_csv(D+'train.csv');te=pd.read_csv(D+'test.csv')
    p=pd.read_csv(D+'players.csv').set_index('player_id');v=pd.read_csv(D+'venues.csv').set_index('venue_id')
    return tr,te,p,v
TOK={'.':0,'1':1,'2':2,'3':2,'4':3,'6':4,'W':5,'wd':6}
STY=['right_fast','left_fast','right_medium','off_spin','leg_spin','left_arm_spin','unknown','none']
def base(d,p,v):
    X=pd.DataFrame(index=d.index)
    for c in ['innings','over','ball','delivery','score','wickets','balls_remaining','batter_runs','batter_balls','non_striker_runs','non_striker_balls','bowler_balls','bowler_runs','bowler_wickets','fielders_out','dew','temperature_c','humidity']: X[c]=d[c]
    X['rn']=d.target-d.score;X['target']=d.target
    X['rrr']=X.rn*6/d.balls_remaining
    bowled=120-d.balls_remaining
    X['crr']=d.score*6/bowled;X['rr_gap']=X.rrr-X.crr
    X['bsr']=d.batter_runs*100/(d.batter_balls+1);X['bbpr']=(d.batter_runs-1.3*d.batter_balls)
    X['bec']=d.bowler_runs*6/(d.bowler_balls+1)
    X['new_bat']=(d.batter_balls==0).astype(int)
    for n,col in [('b',d.batter_id),('ns',d.non_striker_id),('w',d.bowler_id)]:
        q=p.reindex(col).set_index(d.index)
        if n!='w':
            X[n+'_csr']=q.career_strike_rate;X[n+'_cavg']=q.career_bat_avg
        X[n+'_age']=d.season-q.born;X[n+'_exp']=d.season-q.debut_season
        X[n+'_role']=q.role.map({r:i for i,r in enumerate(sorted(p.role.unique()))})
        if n=='b': X['b_L']=(q.bat_hand=='L').astype(int)
        if n=='w':
            X['w_ec']=q.career_economy;X['w_sr']=q.career_bowl_sr
            X['sty']=q.bowl_style.map({s:i for i,s in enumerate(STY)})
            X['spin']=q.bowl_style.isin(STY[3:6]).astype(int)
    X['matchup']=X.sty*2+X.b_L
    for c in ['boundary_m','altitude_m','dew_prone']: X[c]=v[c].reindex(d.venue_id).values
    X['eff_bound']=X.boundary_m-X.altitude_m/150
    for c in ['pitch','field_plan','league','venue_id']: X[c]=d[c].map({s:i for i,s in enumerate(sorted(d[c].unique()))})
    to=[[TOK[t] for t in s.split()] for s in d.this_over.fillna('')]
    runs=[0,1,2,4,6,0,1]
    C=np.zeros((len(d),K),int);L=np.full((len(d),4),-1);R=np.zeros(len(d));S=np.zeros(len(d),int)
    for i,t in enumerate(to):
        for a in t: C[i,a]+=1;R[i]+=runs[a]
        for j in range(min(4,len(t))): L[i,j]=t[-1-j]
        if t:
            k=1
            while k<len(t) and t[-1-k]==t[-1]:k+=1
            S[i]=k
    for k in range(K): X['o_'+LAB[k]]=C[:,k]
    for j in range(4): X['l%d'%(j+1)]=L[:,j]
    X['o_runs']=R;X['streak']=S;X['prev']=d.prev_ball.map(TOK)
    X['o_rpb']=R/np.maximum(1,C.sum(1))
    return X
CAT=['pitch','field_plan','league','venue_id','matchup','sty','l1','l2','prev']

RUN={'.':0,'1':1,'2':2,'3':3,'4':4,'6':6,'W':0,'wd':1};TL={'.':'dot','1':'single','2':'double','3':'double','4':'four','6':'six','W':'wicket','wd':'extra'}
def recon(d):
    """Walk backwards through `this_over` and rebuild each earlier ball of the over: who faced it, the state before it, and its real outcome."""
    out=[]
    for r in d[d.this_over.notna()].to_dict('records'):
        T=r['this_over'].split();n=len(T)
        s={k:r[k] for k in r if k not in('label',)}
        A=[r['batter_id'],r['batter_runs'],r['batter_balls']];B=[r['non_striker_id'],r['non_striker_runs'],r['non_striker_balls']]
        known=True
        for j in range(n-1,-1,-1):
            t=T[j];run=RUN[t]
            s=dict(s)
            s['score']-=run;s['delivery']=j+1;s['bowler_runs']-=run
            if t!='wd': s['ball']-=1;s['balls_remaining']+=1;s['bowler_balls']-=1
            if t=='W':
                s['wickets']-=1;s['bowler_wickets']=max(0,s['bowler_wickets']-1)
                # the batter who got out is not named: striker unknown from here back
                if A[0] is not None and A[2]==0: A=[None,np.nan,np.nan]
                else: A,B=[None,np.nan,np.nan],(A if B[2]==0 else B)
            elif t in('1','3'): A,B=B,A
            if t not in('W','wd') and A[0] is not None: A=[A[0],A[1]-run,A[2]-1]
            s['batter_id'],s['batter_runs'],s['batter_balls']=A;s['non_striker_id'],s['non_striker_runs'],s['non_striker_balls']=B
            s['this_over']=' '.join(T[:j]) if j else np.nan;s['prev_ball']=T[j-1] if j else None
            s['src']=r['id'];s['label']=TL[t];out.append(s)
    return pd.DataFrame(out)

PR=dict(objective='multiclass',num_class=K,learning_rate=.06,num_leaves=31,min_data_in_leaf=100,feature_fraction=.5,bagging_fraction=.8,bagging_freq=1,lambda_l2=5,verbose=-1,num_threads=2,max_cat_to_onehot=8)
def oof(X,y,fold,n=300,nf=4):
    P=np.zeros((len(y),K));M=[]
    for f in range(nf):
        a=fold!=f;m=lgb.train(PR,lgb.Dataset(X[a],y[a],categorical_feature=CAT),n);P[~a]=m.predict(X[~a]);M.append(m)
    return P,M

def mfold(d,nf,seed=0):
    u=d.match_id.unique();r=np.random.RandomState(seed).permutation(len(u))%nf
    return pd.Series(r,index=u).reindex(d.match_id).values

OH=['pitch','field_plan','league','venue_id','matchup','l1','l2','l3','l4','prev','over','ball','wickets','b_role','w_role','ns_role','streak']
def prep(X,fit=None):
    X=X.copy()
    num=[c for c in X if c not in OH+['sty','altitude_m','boundary_m']]
    Z=X[num].copy()
    Z['chase']=X.innings==2;Z['lrrr']=np.log1p(Z.rrr.clip(0,60));Z['rrr']=Z.rrr.clip(0,36);Z['rr_gap']=Z.rr_gap.clip(-15,25)
    for c in ['batter_balls','non_striker_balls','batter_runs','rn']: Z['l_'+c]=np.log1p(Z[c].clip(0))
    Z['b0']=X.batter_balls==0;Z['b2']=X.batter_balls<=2;Z['b5']=X.batter_balls<=5
    Z['easy']=(X.rrr<6);Z['bm']=X.boundary_m
    Z['o_six2']=X.o_six/(X.delivery);Z['o_four2']=X.o_four/X.delivery;Z['o_dot2']=X.o_dot/X.delivery
    Z['delivery']=Z.delivery.clip(upper=12)
    Z['o_extra']=Z.o_extra.clip(upper=8)
    Z=Z.astype(float)
    if fit is None: fit=dict(mu=Z.mean(),sd=Z.std()+1e-6,lv={c:sorted(X[c].clip(-1,12 if c!='venue_id' else 99).unique()) for c in OH})
    A=((Z-fit['mu'])/fit['sd']).clip(-5,5).fillna(0)
    parts=[A.values]
    for c in OH:
        w=X[c].clip(-1,12 if c!='venue_id' else 99).values[:,None]==np.array(fit['lv'][c])[None];parts.append(w.astype(float))
    return np.concatenate(parts,1).astype('float32'),fit
class Net(nn.Module):
    def __init__(s,nf,nb,nw,d=24,h=192,dr=.25):
        super().__init__()
        s.eb=nn.Embedding(nb+1,d,padding_idx=0);s.ew=nn.Embedding(nw+1,d,padding_idx=0);s.en=nn.Embedding(nb+1,6,padding_idx=0)
        for e in(s.eb,s.ew,s.en): nn.init.normal_(e.weight,0,.02);e.weight.data[0]=0
        s.inp=nn.Linear(nf+2*d+6,h);s.b1=nn.Sequential(nn.LayerNorm(h),nn.SiLU(),nn.Dropout(dr),nn.Linear(h,h));s.b2=nn.Sequential(nn.LayerNorm(h),nn.SiLU(),nn.Dropout(dr),nn.Linear(h,h))
        s.out=nn.Sequential(nn.LayerNorm(h),nn.SiLU(),nn.Dropout(dr),nn.Linear(h,K));s.lin=nn.Linear(nf+2*d,K);s.ed=nn.Dropout(.1)
    def forward(s,x,b,w,n):
        B,W,N=s.ed(s.eb(b)),s.ed(s.ew(w)),s.en(n)
        h=s.inp(torch.cat([x,B,W,N],1));h=h+s.b1(h);h=h+s.b2(h)
        return s.out(h)+s.lin(torch.cat([x,B,W],1))

def season_agg(S,d,own):
    """2026-style form from running totals: strike rate / economy / wickets of each player this season, other matches only"""
    S=S.assign(_m=S[own].astype(str));d=d.assign(_m=d[own].astype(str));out=pd.DataFrame(index=d.index)
    a=S[['season','_m','batter_id','batter_runs','batter_balls']].set_axis(['season','_m','pl','r','b'],axis=1)
    b=S[['season','_m','non_striker_id','non_striker_runs','non_striker_balls']].set_axis(['season','_m','pl','r','b'],axis=1)
    A=pd.concat([a,b]).groupby(['season','pl','_m'])[['r','b']].max().reset_index()
    c=S[['season','_m','bowler_id','bowler_runs','bowler_balls','bowler_wickets']].set_axis(['season','_m','pl','r','b','w'],axis=1).groupby(['season','pl','_m'])[['r','b','w']].max().reset_index()
    def look(T,key,cols):
        tot=T.groupby(['season','pl'])[cols].sum();me=T.set_index(['season','pl','_m'])[cols]
        q=tot.reindex(pd.MultiIndex.from_arrays([d.season,d[key]])).fillna(0).values-me.reindex(pd.MultiIndex.from_arrays([d.season,d[key],d._m])).fillna(0).values
        return q
    q=look(A,'batter_id',['r','b']);out['ss_sr']=(q[:,0]+125*.6)/(q[:,1]+60)*100;out['ss_bn']=q[:,1]
    q=look(c,'bowler_id',['r','b','w']);out['ss_ec']=(q[:,0]+80)/(q[:,1]+60)*6;out['ss_wk']=(q[:,2]+3)/(q[:,1]+60)*100;out['ss_wn']=q[:,1]
    return out
GR={'bat':('b',lambda d,X:'',60),'bow':('w',lambda d,X:'',60),'batsp':('b',lambda d,X:X.spin.astype(str),60),'bowh':('w',lambda d,X:X.b_L.astype(str),60),
 'batf':('b',lambda d,X:d.field_plan,40),'batst':('b',lambda d,X:X.sty.astype(str),40),'bowf':('w',lambda d,X:d.field_plan,40),
 'h2h':('b',lambda d,X:d.bowler_id,20)}
def kf(g,d,X):
    a,fn,_=GR[g];s=fn(d,X);k=(d.batter_id if a=='b' else d.bowler_id).astype(str)
    return (k+'_'+s).values if not isinstance(s,str) else k.values
def encs(src,d,X,fold,nf,slots=None):
    """src: list of (d,X,O,E,fold)"""
    o=[]
    for g,(_,_,a) in GR.items():
        ks=np.concatenate([kf(g,s[0],s[1]) for s in src]);O_=np.concatenate([s[2] for s in src]);E_=np.concatenate([s[3] for s in src]);f_=np.concatenate([s[4] for s in src])
        u,c=np.unique(ks,return_inverse=True);O=np.zeros(((slots or nf+1),len(u),K));E=O.copy();np.add.at(O,(f_,c),O_);np.add.at(E,(f_,c),E_)
        ix=pd.Index(u).get_indexer(kf(g,d,X));ok=(ix>=0)[:,None];i=np.maximum(ix,0)
        OO=O.sum(0)[i];EE=E.sum(0)[i]
        if fold is not None: OO=OO-O[fold,i];EE=EE-E[fold,i]
        pri=src[0][3].mean(0)*a;o.append(pd.DataFrame(np.c_[np.log((OO+pri)/(EE+pri))*ok,EE.sum(1)*ok[:,0]],d.index,[f'{g}_{l}' for l in LAB]+[g+'_n']))
    return pd.concat(o,axis=1).astype('float32')
def stage1(d1,X1,y1,nf=4):
    f=mfold(d1,nf);P,M=oof(X1,y1,f,300,nf);return f,P,M
class Net2(Net):
    def __init__(s,nf,nb,nw,ns,nws,**k):
        super().__init__(nf,nb,nw,**k);d=s.eb.weight.shape[1];s.ebs=nn.Embedding(ns+1,d,padding_idx=0);s.ews=nn.Embedding(nws+1,d,padding_idx=0)
        for e in(s.ebs,s.ews): nn.init.normal_(e.weight,0,.01);e.weight.data[0]=0
    def forward(s,x,b,w,n,bs,ws):
        B,Wv,N=s.ed(s.eb(b)+s.ebs(bs)),s.ed(s.ew(w)+s.ews(ws)),s.en(n);h=s.inp(torch.cat([x,B,Wv,N],1));h=h+s.b1(h);h=h+s.b2(h)
        return s.out(h)+s.lin(torch.cat([x,B,Wv],1))
def nnet(d1,X1,y1,S1,d2,X2,S2,R,XR,SR,epochs=8,seed=0,use_rec=True,wd_e=3.,wd=.05,dr=.4,h=224,lr=3e-3,d=24,drop=.06,wr=1.,sdrop=1.,noss=False):
    torch.manual_seed(seed);np.random.seed(seed)
    F1,ft=prep(pd.concat([X1,S1],axis=1));F2,_=prep(pd.concat([X2,S2],axis=1),ft);D=[d1];F=[F1];y=y1;c=np.zeros(len(y1),bool)
    if use_rec:
        yr=R.label.map({l:i for i,l in enumerate(LAB)}).values;k=R.batter_id.notna().values&(yr!=W)
        FR,_=prep(pd.concat([XR,SR],axis=1)[k],ft);D.append(R[k]);F.append(FR);y=np.r_[y,yr[k]];c=np.r_[c,np.ones(k.sum(),bool)]
    key=lambda D:[D.batter_id.astype(str),D.bowler_id.astype(str),D.non_striker_id.astype(str),D.batter_id.astype(str)+D.season.astype(str),D.bowler_id.astype(str)+D.season.astype(str)]
    DD=pd.concat(D);K1=key(DD);K2=key(d2);ub=pd.Index(pd.unique(pd.concat([K1[0],K1[2]])));U=[ub,pd.Index(K1[1].unique()),ub,pd.Index(K1[3].unique()),pd.Index(K1[4].unique())]
    J1=[torch.tensor(u.get_indexer(q)+1) for u,q in zip(U,K1)];J2=[torch.tensor(u.get_indexer(q)+1) for u,q in zip(U,K2)]
    Xa=torch.tensor(np.concatenate(F));Xb=torch.tensor(F2);Y=torch.tensor(y);c=torch.tensor(c)
    m=Net2(Xa.shape[1],len(ub),len(U[1]),len(U[3]),len(U[4]),d=d,h=h,dr=dr);em=[q for n_,q in m.named_parameters() if n_.startswith('e')];ot=[q for n_,q in m.named_parameters() if not n_.startswith('e')]
    bs=1024;T=epochs*(len(Y)//bs+1);op=torch.optim.AdamW([dict(params=em,weight_decay=wd_e),dict(params=ot,weight_decay=wd)],lr=lr);sc=torch.optim.lr_scheduler.OneCycleLR(op,max_lr=lr,total_steps=T,pct_start=.15)
    for ep in range(epochs):
        pm=torch.randperm(len(Y))
        for i in range(0,len(Y),bs):
            q=pm[i:i+bs];j=[a[q].clone() for a in J1];u=torch.rand(len(q),3)<drop
            j[0][u[:,0]]=0;j[3][u[:,0]]=0;j[1][u[:,1]]=0;j[4][u[:,1]]=0;j[2][u[:,2]]=0;v=torch.rand(len(q),2)<sdrop;j[3][v[:,0]]=0;j[4][v[:,1]]=0
            z=m(Xa[q],*j);cq=c[q]
            z=torch.cat([z[:,:W],z[:,W:W+1].masked_fill(cq[:,None],-30.),z[:,W+1:]],1)   # rebuilt balls: "given it was not a wicket"
            l=nn.functional.cross_entropy(z,Y[q]);op.zero_grad();l.backward();op.step();sc.step()
    m.eval()
    if sdrop>=1: J2[3][:]=0;J2[4][:]=0
    with torch.no_grad(): return torch.cat([m(Xb[i:i+8192],*[a[i:i+8192] for a in J2]).softmax(1) for i in range(0,len(Xb),8192)]).double().numpy()

W=LAB.index('wicket')
def tabfeats(d1,X1,y1,S1,d2,X2,S2,R,XR,st):
    f,P1,M=st;nf=4;Y=np.eye(K)[y1];src=[(d1,X1,Y,P1,f)]
    yr=R.label.map({l:i for i,l in enumerate(LAB)}).values;pr=0
    for fo,w in((4,.42),(5,.58)):
        Z=XR.copy();Z['fielders_out']=fo
        for m in M: pr=pr+w*m.predict(Z)/nf
    pr=pr.copy();pr[:,W]=0;pr/=pr.sum(1,keepdims=True);k=R.batter_id.notna().values&(yr!=W)
    src.append((R[k],XR[k],np.eye(K)[yr[k]],pr[k],np.full(k.sum(),nf)))
    E1=encs(src,d1,X1,f,nf);E2=encs(src,d2,X2,None,nf);rs=np.random.RandomState(5)
    for a in 'bw':
        c=[x for x in E1 if GR[x.split('_')[0]][0]==a];E1.loc[rs.rand(len(E1))<.05,c]=0
    rr=np.random.RandomState(9).randint(0,4,k.sum());src2=src[:1]+[src[1][:4]+(nf+rr,)]
    fr=np.zeros(len(R),int);fr[k]=nf+rr;fr[~k]=nf+8  # rebuilt rows: leave out their own quarter
    ER=encs(src2,R,XR,fr,nf,slots=nf+9)
    return pd.concat([X1,E1,S1],axis=1),pd.concat([X2,E2,S2],axis=1),ER

def expf1(P,z):
    S=P.sum(0);n=np.bincount(z,minlength=K);TP=np.array([P[z==k,k].sum() for k in range(K)]);return (2*TP/(n+S)).mean()
def tune_exp(P,it=5):
    """treat the model's probabilities as truth; pick per-class multipliers that maximise expected macro-F1"""
    w=np.ones(K)/P.mean(0)**.5;best=expf1(P,(P*w).argmax(1))
    for r in range(it):
        for k in range(K):
            for f in [.8,.9,.95,.98,1.02,1.05,1.1,1.25]:
                w2=w.copy();w2[k]*=f;s=expf1(P,(P*w2).argmax(1))
                if s>best:best,w=s,w2
    return w

CB_CATS=['pitch','field_plan','league','venue_id','matchup','sty','prev','l1']
def catb(A,y1,B,it=430):
    A2,B2=A.copy(),B.copy()
    for c in CB_CATS: A2[c]=A2[c].fillna(-1).astype(int);B2[c]=B2[c].fillna(-1).astype(int)
    m=CatBoostClassifier(loss_function='MultiClass',iterations=it,learning_rate=.14,depth=6,l2_leaf_reg=5,thread_count=2,verbose=0,random_seed=0,cat_features=CB_CATS,one_hot_max_size=8)
    return m.fit(A2,y1).predict_proba(B2)
PLAIN=[dict(),dict(),dict(h=128,dr=.3),dict(h=320,dr=.5)]
SKILL=[dict(),dict(),dict(h=320,dr=.5),dict()]
def log(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
def models(d1,X1,y1,S1,d2,X2,S2,R,XR,SR,st,lgb_seeds=(0,)):
    A,B,ER=tabfeats(d1,X1,y1,S1,d2,X2,S2,R,XR,st);log('skill features ready')
    AR=pd.concat([XR,ER,SR],axis=1)[A.columns];E0=pd.DataFrame(index=A.index)
    L=0
    for s in lgb_seeds: L=L+lgb.train(PR|dict(learning_rate=.04,seed=s,feature_fraction=.35),lgb.Dataset(A,y1,categorical_feature=CAT),320).predict(B)/len(lgb_seeds)
    log('LightGBM done');C=catb(A,y1,B);log('CatBoost done')
    N1=sum(nnet(d1,X1,y1,S1,d2,X2,S2,R,XR,SR,seed=i,**k) for i,k in enumerate(PLAIN))/len(PLAIN);log('plain nets done')
    N2=sum(nnet(d1,A,y1,E0,d2,B,E0.reindex(B.index),R,AR,E0.reindex(AR.index),seed=i,**k) for i,k in enumerate(SKILL))/len(SKILL);log('skill nets done')
    return .6*N2+.2*L+.1*N1+.1*C
def main():
    tr,te,p,v=load();X=base(tr,p,v);y=tr.label.map({l:i for i,l in enumerate(LAB)}).values
    tr['grp']=tr.match_id;S=season_agg(tr,tr,'grp')
    if '--validate' in sys.argv:
        va=(tr.season==2025).values;d1,X1,y1,S1=tr[~va],X[~va],y[~va],S[~va];dv,Xv,yv,Sv=tr[va],X[va],y[va],S[va]
        st=stage1(d1,X1,y1);f3=mfold(dv,3,7);q=np.zeros(len(yv),int);P=np.zeros((len(yv),K))
        for f in range(3):   # two thirds of 2025 only lend their this_over history; the last third is scored
            b=f3==f;A=dv[~b];R=pd.concat([recon(A.groupby(['match_id','innings','over']).sample(1,random_state=s)) for s in(1,2)])
            R['u']=R.batter_id.isna();R=R.sort_values('u',kind='stable').drop_duplicates(['match_id','innings','over','delivery']).reset_index(drop=True)
            log('fold',f+1);P[b]=models(d1,X1,y1,S1,dv[b],Xv[b],Sv[b],R,base(R,p,v),season_agg(tr,R,'grp'),st);q[b]=(P[b]*tune_exp(P[b])).argmax(1)
        print('log loss',round(-np.log(P[np.arange(len(yv)),yv]).mean(),5),' macro-F1 on 2025:',round(f1_score(yv,q,average='macro'),4));return
    Xt=base(te,p,v);te['grp']=te.id;St=season_agg(te,te,'grp')
    R=recon(te).reset_index(drop=True);R['grp']=R.src;log('rebuilt 2026 balls:',len(R))
    st=stage1(tr,X,y);log('stage 1 done')
    P=models(tr,X,y,S,te,Xt,St,R,base(R,p,v),season_agg(te,R,'grp'),st,lgb_seeds=(0,1))
    np.save('test_probabilities.npy',P);w=tune_exp(P);z=(P*w).argmax(1)
    sub=pd.DataFrame({'id':te.id,'label':[LAB[i] for i in z]});sub.to_csv('submission.csv',index=False)
    log('wrote submission.csv   expected macro-F1 (model\'s own estimate):',round(expf1(P,z),4))
    print(pd.DataFrame({'predicted':sub.label.value_counts(normalize=True).reindex(LAB).round(3),'model_expects':P.mean(0).round(3),'train':tr.label.value_counts(normalize=True).reindex(LAB).round(3),'weight':w.round(3)},index=LAB))
if __name__=='__main__': main()