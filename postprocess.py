"""
ML Super Over - post-processing step (run after solution.py).

  python solution.py        -> test_probabilities.npy
  python postprocess.py     -> submission_pp.csv   (about 3-5 min)

Why: the test file holds one ball per innings, with every innings equally likely to be picked, then a uniform
ball from it. Short innings are therefore over-represented, and a wicket shortens an innings, so wickets are
more common on test (about 10%) than in the training file (about 8%), even for the same match situation.
The models were trained on every ball, so they under-predict wickets for the test.

Fix: learn one multiplier per class from the training data itself. Out-of-fold LightGBM probabilities on the
training rows are compared with the real outcomes, with each training row weighted by 1 / (balls recorded in
its innings), which mimics the test sampling. The saved test probabilities are multiplied by these factors,
then the usual macro-F1 class weights are tuned on them.
On the 2025 season (factors learned on 2022-24 only) this added about +0.0012 macro-F1, better on all 3 folds.
"""
import os,sys,importlib.util
import numpy as np,pandas as pd
here=os.path.dirname(os.path.abspath(__file__))
spec=importlib.util.spec_from_file_location('solution',os.path.join(here,'solution.py'));S=importlib.util.module_from_spec(spec);spec.loader.exec_module(S)
def main():
    tr,te,p,v=S.load();X=S.base(tr,p,v);y=tr.label.map({l:i for i,l in enumerate(S.LAB)}).values
    S.log('learning test-sampling correction')
    f,P1,M=S.stage1(tr,X,y)                                        # out-of-fold probabilities on training rows
    w=1/tr.groupby(['match_id','innings']).id.transform('size').values
    r=np.array([(w*(y==k)).sum()/(w*P1[:,k]).sum() for k in range(S.K)])
    print(pd.Series(r,index=S.LAB).round(3).to_string())
    P=np.load(os.environ.get('PROBS','test_probabilities.npy'));assert P.shape==(len(te),S.K)
    Q=P*r;Q/=Q.sum(1,keepdims=True)
    cw=S.tune_exp(Q);z=(Q*cw).argmax(1)
    sub=pd.DataFrame({'id':te.id,'label':[S.LAB[i] for i in z]});sub.to_csv('submission_pp.csv',index=False)
    S.log('wrote submission_pp.csv')
    print(pd.DataFrame({'predicted share':sub.label.value_counts(normalize=True).reindex(S.LAB).round(3),'class weight':cw.round(3)},index=S.LAB))
if __name__=='__main__': main()
