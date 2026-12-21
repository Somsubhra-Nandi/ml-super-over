"""Check 6: run the TEST-time code path of full_candidate.py on validation rows and compare with exp_validate.

  python audit/test_path_2025.py ..\\ml-super-over-dataset [YEAR] [fix] [nofive]

Per fold, the fold's rows play the role of test rows: their earlier balls are rebuilt from this_over with
full_candidate.history_rows and predicted with the same fold posterior (support = density.two_draws of the
other folds, exactly as exp_validate). Strengths (five-trend beta, same-batter lambda) are learned on 2024
only (for YEAR=2024: on 2025, only to compare paths). Also compares each rebuilt earlier ball with the real
earlier row (features and predicted probabilities).
"""
import os,sys
sys.path.insert(0,os.getcwd())
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from full_candidate import *
from exp_variants import same_residual,crossfit
data=sys.argv[1];yr=int(sys.argv[2]) if len(sys.argv)>2 else 2025;FIX='fix' in sys.argv[3:];NOFIVE='nofive' in sys.argv[3:]

def strengths(other):
    xo,ro=base(data,other);zo=logits(ro);fo=five_trend_feature(data,other);yo=codes(xo);wo=wgt(xo);wo=wo/wo.mean()
    beta=fit_strength(zo,fo,yo,wo,'vec');z1=zo+fo[:,None]*beta
    lam=fit_strength(z1,same_residual(xo,softmax(z1,1),same_batter_index(xo)),yo,wo,'diag')
    return beta,lam

if __name__=='__main__':
    other=2024 if yr==2025 else 2025
    beta,lam=strengths(other)
    if NOFIVE:   # same-batter only: lambda learned without the five-trend term
        xo,ro=base(data,other);zo=logits(ro);yo=codes(xo);wo=wgt(xo);wo=wo/wo.mean()
        beta=np.zeros(7);lam=fit_strength(zo,same_residual(xo,softmax(zo,1),same_batter_index(xo)),yo,wo,'diag')
    print('strengths learned on',other,'beta',np.round(beta,3).tolist(),'lambda',np.round(lam,3).tolist(),flush=True)
    d,t,p,v,_=load(data);tr,x,m=setup(d,t,p,v,yr)
    pri=structural_prior(tr,p,v,m);clf=fit_anonymous(tr,p);coef=fit_totals(tr,p,m);ef=end_fit(tr,p,v,m)
    _,r=base(data,yr);ff=r['fold'];f_val=five_trend_feature(data,yr)
    n5p,np_=five_shares(tr,p);prior=(n5p+.5)/(np_+1)
    y=codes(x)
    Z_test=np.zeros((len(x),7));G_hist_test=[];G_hist_val=[];cmpf=[]
    prev_w=np.array(m['weights']['prev_wicket']);five_w=np.array(m['weights']['five'])
    for f in range(3):
        s,hs=two_draws(x,f);j=np.flatnonzero(ff==f)
        xf=x.iloc[j].drop(columns='label').reset_index(drop=True)
        hh,hx=history_rows(xf)
        if FIX:
            # unknowns of a rebuilt earlier ball: fielders_out (changes within an over) and, at delivery 1,
            # prev_ball (last ball of the previous over). Treat them as conditional_evidence does.
            from scipy.special import ndtr
            hx['fielders_out']=4
        both=pd.concat([xf,hx],ignore_index=True)
        b,w,_=ids(both,p)
        model,(B,W,bc,wc,ev)=one_fold(s,both.drop(columns='match_id'),p,v,m,pri,fix=True,prior_history=hs)
        adj=anonymous_update(hs,s,p,m,clf,W,wc)
        one=s.drop_duplicates(['match_id','innings','over']).reset_index(drop=True)
        ba,bo=update_totals(one,backtrack(one),p,coef,B,W,bc,wc);prev=end_update(s,p,v,ef,B,bc)
        ssx=selection_offsets(tr,hx.drop(columns=['match_id','label'],errors='ignore'))
        z=model['posterior']+.6*adj[w]+.5*(prev[b]+ba[b]+bo[w])+.6*np.r_[r['ss'][j],ssx]
        if FIX:
            from scipy.special import ndtr
            from posterior import post_power,power_likelihood
            fpow,_=post_power(pri['power']+power_likelihood(s,p),pri['base'])
            need=(hx.target-hx.score).fillna(0).values;ib=p.index.get_indexer(hx.batter_id)
            z[len(xf):]+=np.where(need>40,1.,ndtr(fpow[ib]))[:,None]*five_w
            d1=(hh.delivery==1).values
            # prev_ball of a delivery-1 ball is unknown: remove the copied value, add the prior mixture
            zh=z[len(xf):]
            for col,wk in [('W','prev_wicket'),('wd','prev_extra')]:
                zh[d1&(hx.prev_ball.values==col)]-=np.array(m['weights'][wk])
            zh[d1&np.isin(hx.prev_ball.values,['4','6'])]-=np.array(m['weights']['prev_boundary'])
            for pr,typ in [(.043,'extra'),(.21,'boundary'),(.08,'wicket')]:zh[d1]+=pr*np.array(m['weights']['prev_'+typ])
            z[len(xf):]=zh
        zt,zx=z[:len(xf)],z[len(xf):]
        # validation-path check of the test rows themselves
        assert np.allclose(softmax(zt,1),softmax(logits(r)[j],1),atol=1e-9),'test-path target logits != exp_validate'
        n5c,nc=five_shares(s,p);dl=(((n5c+A0*prior)/(nc+A0))-prior)*np_/(np_+K5)
        ftt=dl[p.index.get_indexer(xf.batter_id)];fxx=dl[p.index.get_indexer(hx.batter_id)]
        assert np.allclose(ftt,f_val[j]),'five-trend differs from exp_variants'
        yx=hh.label.map({l:i for i,l in enumerate(LABELS)}).values
        same=hh.batter_id.values==xf.batter_id.values[hh.source_index]
        Gx=softmax(zx+fxx[:,None]*beta,1)
        rr=np.zeros((len(xf),7));np.add.at(rr,hh.source_index.values[same],(np.eye(7)[yx]-Gx)[same])
        Z_test[j]=zt+ftt[:,None]*beta+rr*lam
        # compare each rebuilt earlier ball with the real earlier row
        real=j[hh.source_index.values]-hh.offset.values
        assert (y[real]==yx).all()
        Gv=softmax(logits(r)[real]+f_val[real][:,None]*beta,1)
        G_hist_test.append(Gx);G_hist_val.append(Gv)
        xr=x.iloc[real].reset_index(drop=True)
        cols=['batter_id','non_striker_id','bowler_id','score','wickets','balls_remaining','batter_runs','batter_balls','non_striker_runs','non_striker_balls','bowler_balls','bowler_runs','bowler_wickets','ball','delivery','prev_ball','this_over','fielders_out','field_plan','target']
        mm={c:float((~((hx[c].values==xr[c].values)|(pd.isna(hx[c].values)&pd.isna(xr[c].values)))).mean()) for c in cols}
        cmpf.append(mm);print(yr,'fold',f,'rebuilt vs real earlier rows, share differing:',{k:round(v_,4) for k,v_ in mm.items() if v_>0},flush=True)
    Gt=np.concatenate(G_hist_test);Gv=np.concatenate(G_hist_val)
    print('earlier-ball predictions, rebuilt vs real row: mean abs diff %.4f, max %.3f'%(abs(Gt-Gv).mean(),abs(Gt-Gv).max()))
    # validation path with the same strengths
    pairs=same_batter_index(x);z0=logits(r)+f_val[:,None]*beta
    Z_val=z0+same_residual(x,softmax(z0,1),pairs)*lam
    cached=read(Path(f'probabilities/{yr}.npz'),x)
    for name,Z in [('exp_validate path (real earlier rows)',Z_val),('full_candidate test path'+(' FIXED' if FIX else ''),Z_test)]:
        G=softmax(Z,1);s1=evaluate(x,G,ff);msg='%s gen %s'%(name,fmt(s1))
        if yr==2025:msg+=' | blend '+fmt(evaluate(x,.75*G+.25*cached['reference_adjusted'],ff))
        print(yr,msg)
    np.savez_compressed(f'audit/test_path_{yr}{"_fix" if FIX else ""}{"_nofive" if NOFIVE else ""}.npz',Z_test=Z_test,Z_val=Z_val)
