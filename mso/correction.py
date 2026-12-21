"""Compute the original postprocess.py ratios using only pre-cutoff outcomes.
This is the only step that needs the original base LightGBM features for the correction.
If a trusted out-of-fold matrix is already available, no fit is performed.
"""
from protocol import *
from pathlib import Path
import argparse,sys,hashlib
import io,zipfile
def ratio(tr,pred):
    w=wgt(tr)
    y=codes(tr)
    return np.array([(w*(y==k)).sum()/(w*pred[:,k]).sum() for k in range(7)])
def apply(raw,ratios):
    v=raw*np.asarray(ratios)[None]
    return v/v.sum(axis=1,keepdims=True)
def get_raw(path):
    if str(path).endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            return np.load(io.BytesIO(z.read('test_probabilities.npy')),allow_pickle=False)
    return np.load(path,allow_pickle=False)
def compute(data,year,probs,expected):
    from baseline import solution as S
    d,t,p,v,_=load(data)
    tr,x=year_split(d,t,year)
    assert S.LAB==LABELS
    pth=C/f'correction_oof_{year}.npz'
    if pth.exists():
        P=read(pth,tr)['oof']
    else:
        X=S.base(tr,p,v)
        y=codes(tr)
        S.log('estimating class adjustment',year,len(tr))
        _,P,_=S.stage1(tr,X,y)
        save(pth,tr,oof=P)
    factors=ratio(tr,P)
    record={'cutoff':year,'through':year-1,'rows':len(tr),'labels':LABELS,'factors':factors.tolist()}
    if year==2026:
        raw=get_raw(probs)
        assert raw.shape==(len(t),7)
        Q=apply(raw,factors)
        decision=S.tune_exp(Q)
        z=(Q*decision).argmax(1)
        q=pd.read_csv(expected)
        assert q.id.equals(t.id) and list(q.columns)==['id','label']
        a=np.array(LABELS)[z]
        matches=int(np.sum(a==q.label.values))
        record.update({'matched':matches,'total':len(t),'class_weight':decision.tolist(),
            'original_csv_sha256':hashlib.sha256(Path(expected).read_bytes()).hexdigest(),
            'original_npy_sha256':hashlib.sha256(raw.tobytes()).hexdigest(),
            'counts':np.bincount(z,minlength=7).tolist()})
        print('Matched labels',matches,'/',len(q))
        # Record numerical differences for diagnosis, never fit to the supplied labels.
    print(record)
    (R/f'correction_{year}.json').write_text(json.dumps(record,indent=2))
def get_factors(year):
    note=json.loads((R/f'correction_{year}.json').read_text())
    assert note['labels']==LABELS and note['through']==year-1
    return np.array(note['factors'])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('data')
    a.add_argument('probs')
    a.add_argument('--year',type=int,nargs='+',default=[2025,2026])
    a.add_argument('--expected',default='baseline/submission_pp.csv')
    args=a.parse_args()
    for y in args.year:compute(args.data,y,args.probs,args.expected)
