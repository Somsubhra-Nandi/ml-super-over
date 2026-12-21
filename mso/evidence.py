"""Summarize the signal tests without refitting or selecting on the current test labels."""
from pathlib import Path
import numpy as np
import json
def average(name,yr):
    obj=json.loads(Path('results/%s_%s.json'%(name,yr)).read_text())
    out={}
    for k in obj['71']:
        score=np.array([[m[k]['ll'],m[k]['f1']] for m in obj.values()])
        out[k]=dict(ll=float(score[:,0].mean()),f1=float(score[:,1].mean()),draws=len(score),min_f1=float(score[:,1].min()),max_f1=float(score[:,1].max()))
    return out
def summarize():
    out={}
    for yr in [2024,2025]:
        out[yr]={}
        for kind in ('core','shape','linear','no_steps','extra','extra_rich','shape_rich'):
            out[yr][kind]=average(kind,yr)
    Path('results/means.json').write_text(json.dumps(out,indent=1))
    return out
if __name__=='__main__':
    out=summarize()
    for typ,key in [('core','base'),('linear','unknown_wicket'),('no_steps','unknown_wicket'),('core','unknown_wicket'),
      ('shape','unknown_wicket'),('extra','without_frequency'),('extra','half_previous'),('extra','all_moderate'),('extra_rich','prefix'),('extra_rich','all_moderate')]:
        print(typ,key,*(str(round(out[yr][typ][key]['ll'],6))+'/'+str(round(out[yr][typ][key]['f1'],6)) for yr in [2024,2025]))
