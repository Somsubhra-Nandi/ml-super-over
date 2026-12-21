"""Verify the baseline directly from the raw probability cache, class order and frozen OOF factors."""
from protocol import *
from correction import apply,get_factors,get_raw
from pathlib import Path
import hashlib,sys,zipfile,ast
def trusted_decoder(path=Path('baseline/solution.py')):
    # Use the original two self-contained functions to eliminate training dependencies for this check.
    tree=ast.parse(path.read_text())
    items=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('expf1','tune_exp')]
    LAB=next(ast.literal_eval(s.value) for s in tree.body if isinstance(s,ast.Assign) and getattr(s.targets[0],'id','')=='LAB')
    assert LAB==LABELS
    context={'np':np,'K':7}
    exec(compile(ast.Module(body=items,type_ignores=[]),str(path),'exec'),context)
    return context['tune_exp']
def reproduce(data,probs,expected='baseline/submission_pp.csv'):
    path=Path(data)
    if path.is_dir():test=pd.read_csv(path/'test.csv',usecols=['id'])
    else:
        with zipfile.ZipFile(path) as z:test=pd.read_csv(z.open('test.csv'),usecols=['id'])
    return verify_arrays(test,get_raw(probs),expected)

def verify_arrays(test,raw,expected='baseline/submission_pp.csv'):
    ref=pd.read_csv(expected)
    assert test.id.is_unique and test.id.equals(ref.id)
    params=json.loads((R/'correction_2026.json').read_text())
    assert hashlib.sha256(raw.tobytes()).hexdigest()==params['original_npy_sha256']
    assert raw.shape==(len(test),7) and np.isfinite(raw).all() and raw.min()>0
    assert np.allclose(raw.sum(1),1.,rtol=1e-6)
    q=apply(raw,get_factors(2026))
    w=trusted_decoder()(q)
    z=(q*w).argmax(1)
    made=pd.DataFrame(dict(id=test.id,label=np.array(LABELS)[z]))
    assert made.equals(ref)
    original=Path(expected).read_bytes()
    newline='\r\n' if b'\r\n' in original else '\n'
    actual=made.to_csv(index=False,lineterminator=newline).encode()
    assert actual==original
    check={'matched':len(test),'identical_bytes':True,'sha256':hashlib.sha256(actual).hexdigest(),'label_order':LABELS}
    print(check)
    return check
if __name__=='__main__':reproduce(*sys.argv[1:])
