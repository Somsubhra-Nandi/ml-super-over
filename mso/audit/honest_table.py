"""Variant table with strengths learned on the OTHER season (2025 <- 2024: the honest, earlier-season direction;
2024 <- 2025 only as a second look). Validation path of exp_variants (real earlier rows). Run from mso/:
  python audit/honest_table.py ..\\ml-super-over-dataset
"""
import os,sys;sys.path.insert(0,os.getcwd())
from exp_variants import *
data=sys.argv[1];S={}
for yr in [2024,2025]:
    x,r=base(data,yr);S[yr]=dict(x=x,z=logits(r),f=five_trend_feature(data,yr),pairs=same_batter_index(x),ff=r['fold'],y=codes(x),w=wgt(x)/wgt(x).mean())
def learn_on(o,five):
    s=S[o];z=s['z'];beta=None
    if five:beta=fit_strength(z,s['f'],s['y'],s['w'],'vec');z=z+s['f'][:,None]*beta
    lam=fit_strength(z,same_residual(s['x'],softmax(z,1),s['pairs']),s['y'],s['w'],'diag');return beta,lam
def apply_(yr,beta,lam):
    s=S[yr];z=s['z']
    if beta is not None:z=z+s['f'][:,None]*beta
    if lam is not None:z=z+same_residual(s['x'],softmax(z,1),s['pairs'])*lam
    return softmax(z,1)
ref=read(Path('probabilities/2025.npz'),S[2025]['x'])['reference_adjusted']
print('%-22s %-6s %s'%('variant','year','result'))
for name,five,same in [('baseline',False,False),('samebatter',False,True),('samebatter+five_trend',True,True),('five_trend only',True,False)]:
    for yr,o in [(2024,2025),(2025,2024)]:
        if not same and not five:beta,lam=None,None
        elif same:beta,lam=learn_on(o,five)
        else:
            s=S[o];beta=fit_strength(s['z'],s['f'],s['y'],s['w'],'vec');lam=None
        G=apply_(yr,beta,lam);msg='gen '+fmt(evaluate(S[yr]['x'],G,S[yr]['ff']))
        if yr==2025:msg+=' | blend '+fmt(evaluate(S[yr]['x'],.75*G+.25*ref,S[yr]['ff']))
        print('%-22s %d<-%d %s'%(name,yr,o,msg),flush=True)
