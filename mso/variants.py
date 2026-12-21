"""Nested hypotheses about score generation. Use identical player priors and sampling."""
from pathlib import Path
import numpy as np
import json
from model import fit

def additional(vals,d,kind):
    if kind in ('core','no_steps','linear'):return
    b=d.batter_balls.astype(float)
    w=d.bowler_balls.astype(float)
    need=(d.target-d.score).fillna(0)
    r=need*6/d.balls_remaining
    c=d.innings-1
    # Alternative saturation and smooth run-rate relationships.
    vals['pressure']=c*(r.clip(4.5,18.65)-12)/6
    vals['settled']=(b.clip(upper=26.5)-15)/15
    vals['form']=(d.batter_runs-1.25*b)/(b+8)*2
    vals['expense']=(d.bowler_runs-1.35*w)/(w+9)*2
    if kind=='shape':
        vals.update({
            'pressure_second':vals['pressure']**2,
            'press_near':c*(r-12).abs().clip(0,6)/6,
            'late_pressure':vals['pressure']*(d.over-18)/2,
            'last':c*d.balls_remaining.le(3),
            'newer':(3-b).clip(lower=0)/3,
            'early_settled':b.clip(upper=10)/10,
            'last_field':need.gt(40),
            'above_40':c*(need-40).clip(0,40)/40,
            'settled_form':vals['form']*vals['settled'],
            'log_wide':np.log1p(d.delivery-d.ball),
            'over_six':d.this_over.fillna('').str.count('6'),
            'streak':d.this_over.fillna('').str.contains(r'[46] [46]$'),
            'first_plan':d.delivery.eq(1)&d.prev_ball.isin(['4','6']),
            'first_dot':d.delivery.eq(1)&d.prev_ball.eq('.'),
        })

def alternative(tr,p,v,year,variant,core):
    f=Path('fitfiles')/f'{variant}_{year}.json'
    if f.exists():return json.loads(f.read_text())
    assert variant in ('no_steps','linear','smooth','shape')
    skip=('easy','new','one_extra','two_plus_extras') if variant in ('no_steps','linear') else ()
    model=fit(tr,p,v,skip=skip,variant=variant,warm=core)
    f.write_text(json.dumps(model))
    return model
