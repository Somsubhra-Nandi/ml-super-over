"""Run the provided V2 functions unchanged with strictly match-disjoint snapshot support.
Run with the user's ORIGINAL trusted solution.py as the second positional argument.
No updates are written to the original source or its directory.
"""
from protocol import *
import argparse,importlib.util,sys,os,time

def baseline(path, source, year):
    sys.dont_write_bytecode=True
    spec=importlib.util.spec_from_file_location("original",source)
    ref=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    assert ref.LAB==LABELS
    d,t,p,v,_=load(path)
    tr,x=year_split(d,t,year)
    tr['grp']=tr.match_id
    x['grp']=x.match_id
    ref.log('historical features')
    X=ref.base(tr,p,v)
    xv=ref.base(x.drop(columns='label'),p,v)
    y=codes(tr)
    S=ref.season_agg(tr,tr,'grp')
    ref.log('historical conditional rates')
    st=ref.stage1(tr,X,y)
    ref.log('starting held-out folds')
    P=np.zeros((len(x),7))
    for f,s,j in schedule(x):
        tar=x.iloc[j].drop(columns=['label'])
        s=s.copy()
        assert set(tar.match_id).isdisjoint(s.match_id)
        sr=ref.recon(s).reset_index(drop=True)
        xs=ref.base(sr,p,v)
        # S for a target comes from the same disjoint one-snapshot reference as ours.
        sv=ref.season_agg(s,tar,'grp')
        ss=ref.season_agg(s,sr,'grp')
        ref.log('fold',f,len(sr),len(tar))
        P[j]=ref.models(tr,X,y,S,tar,xv.iloc[j],sv,sr,xs,ss,st)
        save(C/f'reference_{year}_part{f}.npz',tar,reference=P[j])
        ref.log('fold',f,score(x.iloc[j],P[j]))
    save(C/f'reference_{year}.npz',x,reference=P)
    print('total',year,score(x,P))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('data')
    a.add_argument('source')
    a.add_argument('--year',type=int,default=2025)
    opt=a.parse_args()
    baseline(opt.data,opt.source,opt.year)
