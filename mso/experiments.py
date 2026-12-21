from protocol import *
from model import softmax,fit
from posterior import structural_prior,one_fold
from prefix import fit_anonymous,anonymous_update
from totals import fit_totals,update_totals
from selection import selection_offsets
import argparse
def offset(tr,x,year):
    pth=C/f'sampling_{year}.npz'
    if pth.exists():
        with np.load(pth) as r:
            assert np.array_equal(r['id'],x.id)
            return r['delta']
    delta=selection_offsets(tr,x.drop(columns=['match_id','label'],errors='ignore'))
    np.savez_compressed(pth,id=np.array(x.id,dtype=str),delta=delta)
    return delta
def build(tr,x,p,v,m,clf,ss,seed=71,dense=False,priors=None,coef=None):
    if priors is None:priors=structural_prior(tr,p,v,m)
    if coef is None:coef=fit_totals(tr,p,m)
    res={}
    for f,s,j in schedule(x,seed):
        if dense:
            disjoint=folds(x)!=f
            s=x[disjoint].groupby(['match_id','innings','over'],sort=False).sample(n=1,random_state=seed).drop(columns='label').reset_index(drop=True)
            assert set(x.iloc[j].match_id).isdisjoint(s.match_id)
        if 'label' in s:raise RuntimeError('label in support')
        xv=x.iloc[j].drop(columns=['label','match_id'],errors='ignore')
        out,(B,W,bc,wc,ev)=one_fold(s,xv,p,v,m,priors,fix=True)
        up=anonymous_update(ev[-1],s,p,m,clf,W,wc)
        ba,bo=update_totals(s,ev[-1],p,coef,B,W,bc,wc)
        bidx=p.index.get_indexer(xv.batter_id);widx=p.index.get_indexer(xv.bowler_id)
        out['unknown_wicket']=out['posterior']+.6*up[widx]
        out['bat_total']=out['unknown_wicket']+ba[bidx]
        out['bowl_total']=out['unknown_wicket']+bo[widx]
        out['both_total']=out['bat_total']+bo[widx]
        out['moderate']=out['unknown_wicket']+.5*(ba[bidx]+bo[widx])
        for k,z in out.items():res.setdefault(k,np.zeros_like(ss))[j]=z
    return res
def run(data,year,seedlist,rich=False,variant='core'):
    d,t,p,v,_=load(data)
    tr,x=year_split(d,t,year)
    src=Path(f'fitfiles/{year}.json')
    if not src.exists():src.write_text(json.dumps(fit(tr,p,v)))
    m=json.loads(src.read_text())
    if variant!='core':
        from variants import alternative
        m=alternative(tr,p,v,year,variant,m)
    prior=structural_prior(tr,p,v,m)
    coef=fit_totals(tr,p,m)
    clf=fit_anonymous(tr,p)
    ss=offset(tr,x,year)
    metrics={}
    if year==2026:seedlist=[71]
    for seed in seedlist:
        z=build(tr,x,p,v,m,clf,ss,seed,rich,prior,coef)
        probs={k:softmax(e+.6*ss,1) for k,e in z.items()}
        probs['unadjusted']=softmax(z['unknown_wicket'],1)
        probs['full_selection']=softmax(z['unknown_wicket']+ss,1)
        if seed==71:
            save(C/f'{variant}{"_rich" if rich else ""}_{year}.npz',x,**probs)
        if year<2026:
            metrics[seed]={k:score(x,q) for k,q in probs.items()}
            print(year,seed,' '.join('%s %.6f/%.6f'%(k,a['ll'],a['f1']) for k,a in metrics[seed].items()),flush=True)
        else: print(year,probs['unknown_wicket'].mean(0))
    if metrics:(R/f'{variant}{"_rich" if rich else ""}_{year}.json').write_text(json.dumps(metrics,indent=1))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('data');a.add_argument('--years',nargs='+',type=int,default=[2024,2025,2026])
    a.add_argument('--variant',default='core');a.add_argument('--rich',action='store_true')
    a.add_argument('--draws',type=int,default=1)
    args=a.parse_args()
    for year in args.years:run(args.data,year,range(71,71+args.draws),args.rich,args.variant)
