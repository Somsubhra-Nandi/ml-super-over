"""
Reproduce the final upload from scratch (no frozen per-row arrays, no exact-hash checks).

  python reproduce_fresh.py <data folder> <test_probabilities.npy from a fresh solution.py run>

Steps: refit the generator coefficients and selection offsets from the 2022-25 training data, apply the
2022-25 sampling factors (7 numbers in results/correction_2026.json; recomputable with postprocess.py or
correction.py) to the fresh V2 probabilities, blend 75% generator + 25% corrected V2,
decode with the soft-count macro-F1 rule, and write submission_repro.csv. If submission_generator_blend.csv
(the uploaded file) is present, label agreement with it is printed. Expect ~99.5%+: neural-network training
and numerical refits differ slightly between machines and library versions.
"""
import sys
import rebuild_test as rt
from protocol import *
from correction import get_factors,apply
def main(data,raw_path):
    d,t,p,v,_=load(data)
    raw=np.load(raw_path,allow_pickle=False);assert raw.shape==(len(t),7) and np.isfinite(raw).all()
    g=rt.predict(d,t,p,v,True)
    q=.75*g+.25*apply(raw,get_factors(2026))
    z=macro_rule(q,np.ones(len(t)))
    out=pd.DataFrame({'id':t.id,'label':np.array(LABELS)[z]});out.to_csv('submission_repro.csv',index=False)
    print('wrote submission_repro.csv',out.label.value_counts().reindex(LABELS).tolist())
    ref=Path('submission_generator_blend.csv')
    if ref.exists():
        up=pd.read_csv(ref);assert up.id.equals(out.id);print('label agreement with uploaded file',round(float((up.label==out.label).mean()),4))
if __name__=='__main__':main(*sys.argv[1:3])
