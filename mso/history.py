"""Reconstruct ONLY already-recorded events, never the current row's label."""
from collections import defaultdict
import numpy as np
import pandas as pd

LABELS = ['dot','single','double','four','six','wicket','extra']
DECODE = {'.': 'dot','1': 'single','2': 'double','3': 'double','4': 'four',
          '6': 'six','W': 'wicket','wd': 'extra'}
RUNS = {'.':0, '1':1, '2':2, '3':3, '4':4, '6':6, 'W':0, 'wd':1}

def backtrack(rows):
    """One row per prior token. Use separate matches for independent support.

    At a wicket the preceding striker is no longer identifiable. We keep tracking
    the surviving batter. The bowler and the field plan are fixed for the over.
    """
    available=['id','this_over','batter_id','non_striker_id','bowler_id',
               'score','wickets','batter_runs','batter_balls','non_striker_runs',
               'non_striker_balls','bowler_balls','bowler_runs','bowler_wickets',
               'balls_remaining','delivery']
    ans=[]
    for r in rows[available].itertuples():
        if pd.isna(r.this_over):
            continue
        bat,a,b=r.batter_id,r.batter_runs,r.batter_balls
        other,c,e=r.non_striker_id,r.non_striker_runs,r.non_striker_balls
        sc,w,bl,bc,bw,rem=r.score,r.wickets,r.bowler_balls,r.bowler_runs,r.bowler_wickets,r.balls_remaining
        for j,token in enumerate(reversed(r.this_over.split()),1):
            runs=RUNS[token]
            played=int(token!='wd')
            if token in ('1','3'):
                bat,other=other,bat
                a,b,c,e=c,e,a,b
            if token=='W':
                bat,a,b=None,np.nan,np.nan
                w-=1
                bw-=1
            if played:
                a-=runs
                b-=1
            bl-=played
            bc-=runs
            sc-=runs
            rem+=played
            ans.append((r.Index,r.id,j,r.delivery-j,DECODE[token],token,bat,other,r.bowler_id,
                        sc,w,rem,a,b,c,e,bl,bc,bw))
    return pd.DataFrame(ans,columns=['source_index','source_id','offset','delivery','label',
                           'token','batter_id','non_striker_id','bowler_id','score','wickets',
                           'balls_remaining','batter_runs','batter_balls','non_striker_runs',
                           'non_striker_balls','bowler_balls','bowler_runs','bowler_wickets'])

def verify_history(train):
    # Use the last snapshot in each over. This covers each visible prior delivery once.
    rows=train.drop_duplicates(['match_id','innings','over'],keep='last')
    h=backtrack(rows)
    past=train.iloc[(h.source_index-h.offset).to_numpy()].reset_index(drop=True)
    counts={}
    for col in ['label','batter_id','non_striker_id','bowler_id','score','wickets','balls_remaining',
                'batter_runs','batter_balls','non_striker_runs','non_striker_balls',
                'bowler_balls','bowler_runs','bowler_wickets','delivery']:
        ok=h[col].notna()
        counts[col]=[int(ok.sum()),int((h.loc[ok,col].to_numpy()!=past.loc[ok,col].to_numpy()).sum())]
    return counts
