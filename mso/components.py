"""Audit without re-training any member. Two folds have separate sparse predictions."""
from aligned import *
import sys
def build(x):
    dst=C/'sparse_components.npz'
    f=folds(x)
    if dst.exists():return read(dst,x[f>0])
    names={'skill_nets':'net1','lightgbm':'lgb','plain_nets':'net0','catboost':'cat'}
    pred={k:np.zeros((len(x),7)) for k in names}
    for j in (1,2):
        for k,src in names.items():pred[k][f==j]=np.load(f'work/ref_parallel/{j}/{src}.npy')
    pred={k:a[f>0] for k,a in pred.items()}
    save(dst,x[f>0],**pred)
    return pred
def run(data,src):
    d,t,*_=load(data)
    tr,x=year_split(d,t,2025)
    co,raw,ref,checks=evaluate_cache(src,x)
    ff=folds(x)
    sh=ff>0
    w=co.test_sampling_weight.to_numpy()[sh]; y=codes(x)[sh]
    a=build(x)
    old=read(C/'reference_2025.npz',x)['reference'][sh]
    assert np.allclose(.6*a['skill_nets']+.1*a['plain_nets']+.2*a['lightgbm']+.1*a['catboost'],old,rtol=1e-12)
    a['blend']=old
    def point(q):
        pp=np.zeros(len(q),dtype=int)
        for j in [1,2]:
            mask=ff[sh]==j
            pp[mask]=(q[mask]*tune(q[mask],w[mask])).argmax(1)
        return dict(f1=f1(cm(y,pp,w)).mean(),ll=np.average(-np.log(q[np.arange(len(q)),y]),weights=w))
    result={}
    for k,q in a.items():
        r=co[[f'{k}__{l}' for l in LABELS]].values[sh]
        result[k]={'sparse':point(q),'supplied':point(r),'mean_abs_difference':abs(q-r).mean()}
        print(k,result[k],flush=True)
    (R/'components_folds_1_2.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':run(*sys.argv[1:])
