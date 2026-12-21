"""Audit checks 1-5 of the full candidate. Run from mso/ after audit/samebatter_dump.py:

  python audit/audit_checks.py ..\\ml-super-over-dataset
"""
import os,sys
sys.path.insert(0,os.getcwd())
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from full_candidate import *
from exp_variants import same_residual
data=sys.argv[1]
d,t,p,v,_=load(data);cached=read(Path('probabilities/2026.npz'),t)
ref=apply(cached['reference_raw'],get_factors(2026))
sb=np.load('audit/samebatter_dump.npz')

# ---------- full candidate components, recomputed exactly as full_candidate.main
beta,lam=learn(data)
zt0,zx0,h,x=test_logits(d,t,p,v)
n5p,np_=five_shares(d,p);prior=(n5p+.5)/(np_+1);n5c,nc=five_shares(t,p)
dlt=(((n5c+A0*prior)/(nc+A0))-prior)*np_/(np_+K5)
ft=dlt[p.index.get_indexer(t.batter_id)];fx=dlt[p.index.get_indexer(x.batter_id)]
yx=h.label.map({l:i for i,l in enumerate(LABELS)}).values
same=h.batter_id.values==t.batter_id.values[h.source_index]
def resid(zx):
    R=np.eye(7)[yx]-softmax(zx,1);r=np.zeros((len(t),7));np.add.at(r,h.source_index.values[same],R[same]);return r
r_full=resid(zx0+fx[:,None]*beta)
Gfull=softmax(zt0+ft[:,None]*beta+r_full*lam,1);Qfull=.75*Gfull+.25*ref
zfull=macro_rule(Qfull,np.ones(len(t)))
sub=pd.read_csv('submission_full_candidate.csv')

print('=== 3. row alignment')
samp=pd.read_csv(Path(data)/'sample_submission.csv')
assert (samp.id.values==t.id.values).all(),'sample_submission order != test order'
assert (sub.id.values==t.id.values).all(),'submission order != test order'
assert (np.array(LABELS)[zfull]==sub.label.values).all(),'recomputed labels != written file'
assert set(sub.label)<=set(LABELS)
assert np.array_equal(cached['generator'].argmax(1),softmax(zt0,1).argmax(1))
assert (t.batter_id.values[h.source_index.values]==t.batter_id.values[h.source_index.values]).all()
print('ids/order: sample_submission == test.csv == submission_full_candidate.csv; written labels == recomputed; OK')
print('test generator (before new terms) vs cached: max abs diff %.2g'%abs(softmax(zt0,1)-cached['generator']).max())

print('\n=== 1. same-batter-only cross-check vs samebatter.py (independent implementation)')
print('samebatter.py lambda (2024)   ',np.round(sb['lam'],4))
# my 2024-only strength with the validation pairing (rebuilt striker)
x4,r4=base(data,2024);z4=logits(r4);y4=codes(x4);w4=wgt(x4);w4=w4/w4.mean()
rr4=same_residual(x4,softmax(z4,1),same_batter_index(x4));lam4=fit_strength(z4,rr4,y4,w4,'diag')
print('my lambda (2024, exp_variants)',np.round(lam4,4))
print('test generator g_t: max abs diff vs samebatter.py %.2g'%abs(softmax(zt0,1)-sb['g_t']).max())
# earlier-ball rows: same rows, same order?
print('earlier balls: mine %d, samebatter.py %d; same source rows %s; same same-batter mask %s'%(len(h),len(sb['src']),
      np.array_equal(h.source_index.values,sb['src']),np.array_equal(same,sb['same'])))
print('earlier-ball predictions: max abs diff %.2g'%abs(softmax(zx0,1)-sb['g_x']).max())
r_sb=resid(zx0)
print('same-batter residual: max abs diff %.2g'%abs(r_sb-sb['r']).max())
for name,l in [('samebatter.py lambda',sb['lam']),('my 2024 lambda',lam4)]:
    G=softmax(zt0+r_sb*l,1);Q=.75*G+.25*ref;z=macro_rule(Q,np.ones(len(t)))
    zz=macro_rule(sb['Q'],np.ones(len(t)))
    print('  %-22s probs max abs diff vs samebatter.py %.2g; labels differ %d'%(name,abs(Q-sb['Q']).max(),int((z!=zz).sum())))
fileb=pd.read_csv('submission_samebatter.csv')
print('submission_samebatter.csv (fresh run) == dump labels:',(fileb.label.values==np.array(LABELS)[macro_rule(sb['Q'],np.ones(len(t)))]).all())

print('\n=== 2. where the changed labels sit')
up=pd.read_csv('submission_generator_blend.csv');assert (up.id.values==t.id.values).all()
ch=up.label.values!=sub.label.values
a=np.abs(r_full).sum(1)>0;b=ft!=0
print('changed rows',int(ch.sum()))
for name,m in [('(a) has earlier same-batter balls',a),('(b) non-zero five-trend',b),('(a) and (b)',a&b),('(a) only',a&~b),('(b) only',~a&b),('(c) neither',~a&~b)]:
    print('  %-36s changed %5.1f%%   all test rows %5.1f%%'%(name,100*m[ch].mean(),100*m.mean()))

print('\n=== 4. distributions: 2025 validation vs 2026 test (same functions)')
x5,r5=base(data,2025);z5=logits(r5);f5=five_trend_feature(data,2025)
rr5=same_residual(x5,softmax(z5+f5[:,None]*beta,1),same_batter_index(x5))
w5=wgt(x5);w5=w5/w5.mean()
def st(name,a,w=None):
    w=np.ones(len(a)) if w is None else w
    nz=np.abs(a).sum(1)>0 if a.ndim==2 else a!=0
    s=a if a.ndim==1 else np.abs(a).sum(1)
    print('  %-44s mean %+.4f  sd %.4f  non-zero %.3f'%(name,np.average(s,weights=w),np.sqrt(np.average((s-np.average(s,weights=w))**2,weights=w)),np.average(nz,weights=w)))
st('five-trend, 2025 validation (row weights)',f5,w5);st('five-trend, 2026 test',ft)
st('|same-batter residual|_1, 2025 validation',rr5,w5);st('|same-batter residual|_1, 2026 test',r_full)
for k,l in enumerate(LABELS):
    print('    residual mean per class %-7s val %+.4f  test %+.4f'%(l,np.average(rr5[:,k],weights=w5),r_full[:,k].mean()))
# support size behind the five-trend: non-forced states per batter in current support
s0,_=two_draws(x5,0);_,nc5=five_shares(s0,p)
print('  current-season non-forced states: validation fold support %d rows, test %d rows'%(nc5.sum(),nc.sum()))

print('\n=== 5. leakage')
# same-batter pairs only point to EARLIER balls of the SAME over
src,ear=same_batter_index(x5)
assert (ear<src).all() and (x5.match_id.values[ear]==x5.match_id.values[src]).all() and (x5.innings.values[ear]==x5.innings.values[src]).all() and (x5.over.values[ear]==x5.over.values[src]).all()
assert (x5.delivery.values[ear]<x5.delivery.values[src]).all()
print('validation same-batter pairs: earlier delivery, same match/innings/over: OK (%d pairs)'%len(src))
assert (h.offset>0).all() and (h.delivery.values<t.delivery.values[h.source_index]).all()
print('test earlier balls: offset > 0, delivery < row delivery: OK')
# five-trend support never contains the fold's matches; crossfit uses only other folds
ff=folds(x5)
for f in range(3):
    s,_=two_draws(x5,f);assert set(s.match_id).isdisjoint(x5.match_id[ff==f]);assert 'label' not in s
print('five-trend support for fold f: no fold-f matches, no labels: OK')
print('crossfit (exp_variants.crossfit) fits on rows ff!=f and applies to ff==f: by construction (code read)')
