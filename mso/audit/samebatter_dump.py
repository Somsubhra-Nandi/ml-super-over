"""
AUDIT COPY of samebatter.py: identical, plus it saves its probabilities and lambda to audit/samebatter_dump.npz.
Run from mso/:  python audit/samebatter_dump.py ..\ml-super-over-dataset

Same-batter update on top of the 0.4620 generator blend.  Run from mso/:

  python samebatter.py ..\ml-super-over-dataset [path\to\test_probabilities.npy]

Finding: when the same batter faced an earlier ball in the same over, the generator's error on that ball
repeats on the next one. For every test row, the earlier balls of its own over that the SAME batter faced are
rebuilt from this_over; their residual (outcome - generator prediction) is added to the row's logits with a
per-class strength learned on 2024 only. On 2025 (strength from 2024): blend macro-F1 0.4548 -> 0.4554,
better in all 3 folds; weighted log loss 1.2356 -> 1.2349. Writes submission_samebatter.csv.
Without a probabilities path it uses the original V2 probabilities stored in probabilities/2026.npz.
"""
import sys,os
sys.path.insert(0,os.getcwd())
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[var]='2'
from scipy.optimize import minimize
DATA=sys.argv[1] if len(sys.argv)>1 else '../data'
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[var]='2'
from protocol import *
from model import fit,macro_rule
from posterior import structural_prior,one_fold,ids
from prefix import fit_anonymous,anonymous_update
from totals import fit_totals,update_totals
from additional import end_fit,end_update
from experiments import offset
from selection import selection_offsets
from history import backtrack
from correction import get_factors,apply
from scipy.special import softmax
import time
t0=time.time()

# ---- 1. learn the update strength on 2024 (cached out-of-fold generator predictions, labels of 2024 only)
tr=pd.read_csv(Path(DATA)/'train.csv');tr['y']=tr.label.map({l:i for i,l in enumerate(LABELS)})
z4=np.load('probabilities/2024.npz',allow_pickle=False);d4=tr[tr.season==2024].reset_index(drop=True);assert np.array_equal(z4['id'],d4.id.values)
P4=z4['generator'];y4=d4.y.values;R4=np.eye(7)[y4]-P4;key=(d4.match_id.astype(str)+'|'+d4.innings.astype(str)+'|'+d4.over.astype(str)).values
r4=np.zeros((len(d4),7))
for _,g in d4.groupby(key,sort=False):
    ix=g.index.values[np.argsort(g.delivery.values)];bb=d4.batter_id.values[ix]
    for q in range(1,len(ix)):
        mm=bb[:q]==bb[q]
        if mm.any(): r4[ix[q]]=R4[ix[:q][mm]].sum(0)
L4=d4.groupby(['match_id','innings']).id.transform('size').values;w4=1/L4;w4=w4/w4.mean()
def adjust(P,r,l): zz=np.log(P)+r*l;zz-=zz.max(1,keepdims=True);e=np.exp(zz);return e/e.sum(1,keepdims=True)
lam=minimize(lambda l:-(w4*np.log(adjust(P4,r4,l)[np.arange(len(y4)),y4])).sum()/w4.sum(),np.zeros(7),method='L-BFGS-B',bounds=[(-1,1)]*7).x
print('update strength per class (learned on 2024):',dict(zip(LABELS,np.round(lam,3))),flush=True)
d,t,p,v,_=load(DATA);cached=read(Path('probabilities/2026.npz'),t)
m=json.loads(Path('fitfiles/shape_2026.json').read_text());ss=offset(d,t,2026)
pri=structural_prior(d,p,v,m);clf=fit_anonymous(d,p);cf=fit_totals(d,p,m);ef=end_fit(d,p,v,m)
# earlier balls of each test row's over, as prediction rows
h=backtrack(t);h=h[h.batter_id.notna()].reset_index(drop=True);src=t.loc[h.source_index].reset_index(drop=True)
x=src.copy()
for c in ['delivery','batter_id','non_striker_id','bowler_id','score','wickets','balls_remaining','batter_runs','batter_balls','non_striker_runs','non_striker_balls','bowler_balls','bowler_runs','bowler_wickets']: x[c]=h[c].values
x['ball']=(h.bowler_balls%6+1).values
pre=[s.split()[:j-1] for s,j in zip(src.this_over,h.delivery)]
x['this_over']=[' '.join(e) if e else np.nan for e in pre];x['prev_ball']=['2' if e and e[-1]=='3' else (e[-1] if e else src.prev_ball.iloc[0]) for e in pre]
x['id']=['H%07d'%i for i in range(len(x))]
for c in['batter_runs','batter_balls','non_striker_runs','non_striker_balls']: x[c]=x[c].astype(float)
print('earlier balls with known striker',len(x),round(time.time()-t0),'s',flush=True)
def full(xx,sx):
    pred,(B,W,bc,wc,ev)=one_fold(t,xx,p,v,m,pri,fix=True);h2=ev[-1]
    adj=anonymous_update(h2,t,p,m,clf,W,wc);ba,bo=update_totals(t,h2,p,cf,B,W,bc,wc);prev=end_update(t,p,v,ef,B,bc)
    b,w,_=ids(xx,p);z=pred['posterior']+.6*adj[w]+.5*(prev[b]+ba[b]+bo[w]);return softmax(z+.6*sx,axis=1)
g_t=full(t,ss);print('test generator reproduces cached:',float(abs(g_t-cached['generator']).max()),flush=True)
ssx=selection_offsets(d,x.drop(columns=['match_id','label'],errors='ignore'))
g_x=full(x,ssx);print('earlier-ball predictions done',round(time.time()-t0),'s',flush=True)
LABS=list(LABELS);yx=h.label.map({l:i for i,l in enumerate(LABS)}).values
R=np.eye(7)[yx]-g_x
same=(h.batter_id.values==t.batter_id.values[h.source_index])
r=np.zeros((len(t),7));np.add.at(r,h.source_index.values[same],R[same])
print('test rows with earlier same-batter balls',round(float((np.abs(r).sum(1)>0).mean()),3),round(time.time()-t0),'s')

raw=np.load(sys.argv[2],allow_pickle=False) if len(sys.argv)>2 else cached['reference_raw']
ref=apply(raw,get_factors(2026))
G=adjust(g_t,r,lam);Q=.75*G+.25*ref
zl=macro_rule(Q,np.ones(len(t)))
out=pd.DataFrame({'id':t.id,'label':np.array(LABELS)[zl]});out.to_csv('audit/submission_samebatter_dump.csv',index=False);np.savez('audit/samebatter_dump.npz',G=G,Q=Q,g_t=g_t,g_x=g_x,r=r,lam=lam,src=h.source_index.values,same=same)
z0=macro_rule(cached['candidate'],np.ones(len(t)))
print('wrote submission_samebatter.csv; changed vs 0.4620 upload:',int((zl!=z0).sum()),'rows')
