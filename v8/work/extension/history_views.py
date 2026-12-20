"""Alternative numerical coordinates for a frozen forecaster, using only the current history.

Self-assessment contexts end 48, 36 and 24 observations before the real origin.
Left padding uses the first available observation. The direct view uses all 96 points.
No candidate is evaluated on the true continuation during prediction.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np

HERE=Path(__file__).resolve().parent
VIEWS=('level','sqrt','log','increment','detrend','seasonal')
CUTS=(48,60,72,96)

def context(x,n):
    assert n in CUTS
    return np.pad(x[:,:n],((0,0),(96-n,0)),mode='edge')

def mapped(x,v,period):
    if v=='level':
        return x,lambda y:y
    if v in ('sqrt','log'):
        # Both maps are monotone on the full real line and commute with a unit change.
        s=np.maximum(np.mean(np.abs(x),axis=1,keepdims=True)*.1,x.std(1,keepdims=True)*.1)
        s=np.where(s>1e-12,s,1.)
        if v=='log':
            z=np.sign(x)*np.log1p(np.abs(x)/s)
            return z,lambda y:s*np.sign(y)*np.expm1(np.minimum(18,np.abs(y)))
        z=np.sign(x)*np.sqrt(np.abs(x)/s)
        return z,lambda y:s*y*np.abs(y)
    if v=='increment':
        diff=np.diff(x,axis=1)
        z=np.concatenate([diff[:,:1],diff],axis=1)
        return z,lambda y:x[:,-1:]+np.cumsum(y,axis=1)
    if v=='detrend':
        # Robust change per step from the latest four six-step blocks.
        slope=np.median(np.diff(x[:,-24:].reshape(-1,4,6).mean(2),axis=1),axis=1)[:,None]/6
        z=x-slope*np.arange(-95,1)[None,:]
        return z,lambda y:y+slope*np.cumsum(.96**np.arange(1,y.shape[1]+1))[None,:]
    if v=='seasonal':
        # A weekly or daily reference, when at least two cycles fit the history.
        p=np.where(np.isin(period,[7,24]),period,24).astype(int)
        t=np.arange(-96,24)[None,:]
        ref=np.empty((len(x),120))
        for m in np.unique(p):
            mask=p==m
            cycles=96//m
            a=np.median(x[mask,-m*cycles:].reshape(-1,cycles,m),1)
            ref[mask]=a[:,(t%m)[0]]
        return x-ref[:,:96],lambda y:y+ref[:,96:96+y.shape[1]]
    raise ValueError(v)

def compute(model,inputs,metadata,checkpoint,where,actions=VIEWS,cuts=CUTS,batch=64):
    meta=json.loads(metadata.read_text())
    with np.load(inputs,allow_pickle=False)as f:
        x,sid,d,ids=[f[k] for k in ('x','sid','d','w')]
    periods=np.array([meta[s].get('period',dict(electricity=96,environment=24,mobility=24,
                                               finance=5,retail=7,industrial=12).get(domain,24))
                      for s,domain in zip(sid,d)])
    out=where/checkpoint.parent.name
    out.mkdir(parents=True,exist_ok=True)
    model.load(checkpoint)
    for i in cuts:
        past=context(x,i)
        nn=past.min(1)>=0
        for v in actions:
            path=out/f'{i}_{v}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False)as z:
                    assert np.array_equal(z['ids'],ids)and np.isfinite(z['p']).all()
                continue
            obs,invert=mapped(past,v,periods)
            q,_=model.predict(model.prepare(obs,sid,d,meta),batch)
            p=invert(q[:,:,2].astype('float64'))
            # Apply the physical bound in original coordinates to the transformed point forecasts.
            p[nn]=np.maximum(p[nn],0.)
            assert np.isfinite(p).all()and p.shape==(len(ids),24)
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,ids=ids,p=p)
            tmp.replace(path)
            print(checkpoint.parent.name,i,v,len(ids),flush=True)

def main():
    sys.path.insert(0,str(HERE.parent/'tsfoundation_v25'))
    from forecast import Forecaster,train
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--metadata',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--views',nargs='+',choices=VIEWS,default=VIEWS)
    parser.add_argument('--cuts',type=int,nargs='+',choices=CUTS,default=CUTS)
    args=parser.parse_args()
    train.seed_all(11)
    model=Forecaster(24)
    for ck in args.checkpoint:
        compute(model,args.input,args.metadata,ck,args.out,args.views,args.cuts)

if __name__=='__main__':main()
