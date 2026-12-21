from protocol import *
from model import softmax
def study(x,base,model):
    q=np.log(base)
    b=x.batter_balls.to_numpy()
    r=((x.target-x.score)*6/x.balls_remaining).fillna(0).to_numpy()
    e=(x.delivery-x.ball).to_numpy()
    tests={
    'chase_below':('easy',lambda a:((x.innings==2)&(r<a)).astype(float).values,[4,5,5.5,6,6.01,6.5,7],6),
    'starter':('new',lambda a:(b<a).astype(float),[1,2,3,4,5],3),
    'rr_cap':('pressure',lambda a:np.clip(r,4,a)/6,[16,17,18,18.5,18.75,19,19.25,19.5,20,21,22],19),
    'rr_floor':('pressure',lambda a:(r>0)*np.clip(r,a,19)/6,[0,2,3,3.5,4,4.5,5,5.5,6],4),
    'experience_cap':('settled',lambda a:np.minimum(b,a)/15,[20,23,24,25,26,27,28,29,30,33],27),
    'extra_trigger':('two_plus_extras',lambda a:(e>=a).astype(float),[1,2,3,4],2)}
    w=wgt(x)
    y=codes(x)
    def loss(z):return float(np.average(-np.log(softmax(z,1)[np.arange(len(z)),y]),weights=w))
    out={}
    for name,(coef,fn,params,baseline) in tests.items():
        a=np.array(model['weights'][coef])
        out[name]={str(j):loss(q+(fn(j)-fn(baseline))[:,None]*a) for j in params}
    return out
if __name__=='__main__':
    import sys
    for year in [2024,2025]:
        x=pd.concat([z[z.season==year] for z in pd.read_csv(sys.argv[1],usecols=['match_id','season','label','innings','id','batter_balls','target','score','balls_remaining','delivery','ball'],chunksize=40000)],ignore_index=True)
        m=json.loads(Path('fitfiles/%s.json'%year).read_text())
        with np.load(C/f'core_{year}.npz') as c:base=c['unknown_wicket']
        out=study(x,base,m)
        print(year,{k:min(v,key=v.get) for k,v in out.items()})
        Path('results/sensitivity_%d.json'%year).write_text(json.dumps(out,indent=1))
