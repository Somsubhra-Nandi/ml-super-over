"""Reconstruct test predictions without using validation predictions or labels.
Default uses the fitted generator, cached selection offsets and cached original V2.
--raw accepts a separately supplied V2 cache. --refit-generator also estimates its
coefficients and selection offsets from 2022-25. Run from the package root.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ[var]='1' if var=='OPENBLAS_NUM_THREADS' else '2'
from protocol import *
from model import fit
from posterior import structural_prior,one_fold,ids
from prefix import fit_anonymous,anonymous_update
from totals import fit_totals,update_totals
from additional import end_fit,end_update
from experiments import offset
from correction import get_factors,get_raw,apply
from reproduce import verify_arrays
from scipy.special import softmax
import argparse,hashlib

def predict(tr,t,p,v,refit):
    assert set(t.season)=={2026} and tr.season.max()==2025 and 'label' not in t
    if refit:
        from selection import selection_offsets
        core=fit(tr,p,v)
        m=fit(tr,p,v,variant='shape',warm=core)
        ss=selection_offsets(tr,t)
    else:
        m=json.loads(Path('fitfiles/shape_2026.json').read_text())
        ss=offset(tr,t,2026)
    assert m['labels']==LABELS
    pri=structural_prior(tr,p,v,m)
    clf=fit_anonymous(tr,p)
    cf=fit_totals(tr,p,m)
    ef=end_fit(tr,p,v,m)
    b,w,_=ids(t,p)
    pred,(B,W,bc,wc,ev)=one_fold(t,t,p,v,m,pri,fix=True)
    h=ev[-1]
    assert (h.offset>0).all() and (h.delivery+h.offset==t.delivery.values[h.source_index]).all()
    adj=anonymous_update(h,t,p,m,clf,W,wc)
    ba,bo=update_totals(t,h,p,cf,B,W,bc,wc)
    prev=end_update(t,p,v,ef,B,bc)
    z=pred['posterior']+.6*adj[w]+.5*(prev[b]+ba[b]+bo[w])
    return softmax(z+.6*ss,axis=1)

def main(data,raw=None,refit=False):
    d,t,p,v,_=load(data)
    original=Path('probabilities/2026.npz')
    cached=read(original,t) if original.exists() else None
    if not raw and not cached:raise ValueError('Provide --raw probs.zip or test_probabilities.npy')
    a=get_raw(raw) if raw else cached['reference_raw']
    verify_arrays(t,a)
    g=predict(d,t,p,v,refit)
    q=.75*g+.25*apply(a,get_factors(2026))
    if cached:
        print('Max absolute difference from frozen candidate',np.max(abs(q-cached['candidate'])))
    z=macro_rule(q,np.ones(len(t)))
    output=pd.DataFrame({'id':t.id,'label':np.array(LABELS)[z]})
    buf=output.to_csv(index=False,lineterminator='\n').encode()
    digest=hashlib.sha256(buf).hexdigest()
    assert digest==json.loads((R/'run.json').read_text())['csv_sha256'], 'Candidate differs. Check versions and source array.'
    path=Path('submission_generator_blend.csv')
    assert not path.is_symlink()
    if path.exists():assert buf==path.read_bytes()
    else:path.write_bytes(buf)
    print(len(t),'labels verified',digest)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--raw')
    ap.add_argument('--refit-generator',action='store_true')
    opt=ap.parse_args()
    main(opt.data,opt.raw,opt.refit_generator)
