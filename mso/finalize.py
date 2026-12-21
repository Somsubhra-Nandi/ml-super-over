"""Verify both baselines before writing exactly one offline blend. Run from the package root."""
from protocol import *
from aligned import evaluate_cache, decode, eval_mat, boot
from correction import apply, get_factors, get_raw
from reproduce import verify_arrays
from scipy.special import softmax
import argparse, hashlib, zipfile
D=Path('probabilities')
OUT=Path('submission_generator_blend.csv')
SHARE=.75

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def mix(g,ref):
    return SHARE*g+(1.-SHARE)*ref

def get_template(data):
    p=Path(data)
    if p.is_dir(): return pd.read_csv(p/'sample_submission.csv')
    with zipfile.ZipFile(p) as z: return pd.read_csv(z.open('sample_submission.csv'))

def unadjust(g,x,year):
    with np.load(C/f'sampling_{year}.npz') as r:
        assert np.array_equal(r['id'],x.id)
        s=r['delta']
    raw=softmax(np.log(g)-.60*s,1)
    assert np.allclose(softmax(np.log(raw)+.60*s,1),g,atol=1e-13)
    return raw

def publish(d,t,raw_path,oof_path):
    D.mkdir(exist_ok=True)
    raw=get_raw(raw_path)
    verify_arrays(t,raw)
    for year in [2024,2025]:
        _,x=year_split(d,t,year)
        a=read(C/f'dense_{year}.npz',x)
        g=a.pop('all_moderate')
        a['generator']=g
        a['fixed_field_profile']=read(C/f'no_field_{year}.npz',x)['prefix']
        a['sparse_generator']=read(C/f'extra_{year}.npz',x)['all_moderate']
        a['one_per_over']=read(C/f'extra_rich_{year}.npz',x)['all_moderate']
        if year==2025:
            frame,r,ref,checks=evaluate_cache(oof_path,x)
            # Use the supplied corrected columns exactly, preserving six-decimal precision.
            a.update(reference_raw=r,reference_adjusted=ref,candidate=mix(g,ref))
            a['sparse_reference_raw']=read(C/'reference_2025.npz',x)['reference']
            np.savez_compressed(D/'holdout_design.npz',id=x.id.to_numpy(dtype=str),fold=folds(x),
                evaluation_weight=frame.test_sampling_weight.to_numpy(),sparse_positions=support_indices(x))
        save(D/f'{year}.npz',x,**a)
    g=read(C/'extra_2026.npz',t)['all_moderate']
    ref=apply(raw,get_factors(2026))
    save(D/'2026.npz',t,reference_raw=raw,reference_adjusted=ref,generator=g,
        generator_unadjusted=unadjust(g,t,2026),candidate=mix(g,ref))

def validate(x,Q):
    with np.load(D/'holdout_design.npz') as design:
        assert np.array_equal(design['id'],x.id)
        ff=design['fold']; w=design['evaluation_weight']
        assert np.array_equal(ff,folds(x)) and np.allclose(w,wgt(x)/wgt(x).mean(),rtol=1e-12)
    assert np.max(abs(apply(Q['reference_raw'],get_factors(2025))-Q['reference_adjusted']))<3.e-6
    assert np.array_equal(Q['candidate'],mix(Q['generator'],Q['reference_adjusted']))
    y=codes(x)
    res={};decisions={}
    for name,key,dec in [('raw','reference_raw','official'),('reference','reference_adjusted','official'),
                         ('reference_soft','reference_adjusted','soft'),('blend_multiplier','candidate','official'),
                         ('candidate','candidate','soft')]:
        q=Q[key]
        z=decode(q,ff,w,dec)
        res[name]=eval_mat(q,z,y,ff,w)
        decisions[name]=z
    assert round(res['raw']['f1'],4)==.4485 and round(res['reference']['f1'],4)==.4497
    for baseline,variant in [('reference','blend_multiplier'),('reference_soft','candidate'),('reference','candidate')]:
        r,b=res[baseline],res[variant]
        assert b['ll']<r['ll'] and b['f1']>r['f1'] and all(u>v for u,v in zip(b['folds'],r['folds']))
    res['bootstrap']=boot(x,decisions['reference'],decisions['candidate'],y,w)
    assert res['bootstrap']['interval'][0]>0
    # Independently test a decision rule that never sees the realized innings lengths.
    for name in ['reference_adjusted','candidate']:
        q=Q[name]
        z=decode(q,ff,np.ones(len(w)),'soft')
        res[name+'_equal_weight_decisions']=eval_mat(q,z,y,ff,w)
    return res

def write(data,d,t,out=OUT):
    template=get_template(data)
    assert len(t)==30000 and t.id.is_unique and t.id.equals(template.id)
    assert list(template.columns)==['id','label'] and 'label' not in t.columns
    Q=read(D/'2026.npz',t)
    # Confirm original array hash, frozen correction, decoder, every label and CSV byte.
    baseline=verify_arrays(t,Q['reference_raw'])
    assert baseline['sha256']==json.loads((R/'correction_2026.json').read_text())['original_csv_sha256']
    assert np.array_equal(Q['reference_adjusted'],apply(Q['reference_raw'],get_factors(2026)))
    assert np.allclose(unadjust(Q['generator'],t,2026),Q['generator_unadjusted'],rtol=1.e-12,atol=1.e-13)
    mat=mix(Q['generator'],Q['reference_adjusted'])
    assert np.array_equal(mat,Q['candidate']) and np.max(abs(mat.sum(1)-1))<1e-12 and mat.min()>0
    assert np.isfinite(mat).all()
    _,x=year_split(d,t,2025)
    valid=validate(x,read(D/'2025.npz',x))
    old=codes(pd.read_csv('baseline/submission_pp.csv'))
    z=macro_rule(mat,np.ones(len(t)))
    submission=pd.DataFrame({'id':t.id,'label':np.array(LABELS)[z]})
    assert submission.id.equals(template.id) and set(submission.label)==set(LABELS)
    out=Path(out)
    assert out.name=='submission_generator_blend.csv' and not out.is_symlink()
    buf=submission.to_csv(index=False,lineterminator='\n').encode()
    if out.exists() and out.read_bytes()!=buf: raise RuntimeError('Existing candidate differs. Use a fresh folder.')
    if not out.exists(): out.write_bytes(buf)
    assert pd.read_csv(out).equals(submission)
    info=dict(baseline=baseline,validation=valid,generator_share=SHARE,decoder='macro_rule',rows=len(t),
        changed_vs_pp=int(np.sum(z!=old)),counts=np.bincount(z,minlength=7).tolist(),
        prior_x_new_counts=cm(old,z,np.ones(len(t))).astype(int).tolist(),
        probability_means={k:v.mean(0).tolist() for k,v in Q.items()},csv_sha256=digest(out))
    (R/'run.json').write_text(json.dumps(info,indent=2))
    print('Validation',[(k,round(v['f1'],6)) for k,v in valid.items() if 'f1' in v])
    print('Candidate',out,info['csv_sha256'],info['counts'],'changes',info['changed_vs_pp'])
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',help='Provided competition ZIP or extracted folder')
    p.add_argument('raw',nargs='?',help='Original probs.zip or test_probabilities.npy')
    p.add_argument('oof',nargs='?',help='oof_2025_cache.zip')
    p.add_argument('--cached',action='store_true')
    args=p.parse_args()
    if not args.cached and not (args.raw and args.oof):p.error('Supply both original probability archives or use --cached.')
    d,t,*_=load(args.data)
    if not args.cached: publish(d,t,args.raw,args.oof)
    write(args.data,d,t)
