"""A count decision for intermittent daily sales, developed before the last product block.

This explicit median decision is separate from the TS-Foundation predictor. The same
posterior threshold and positive-count rule are used on all candidate forecasts.
It does not imply that zero recorded units measure zero latent demand.
"""
from pathlib import Path
import numpy as np
import json,argparse,time,hashlib

def features(x,lead):
    n=len(x)
    assert x.shape==(n,96) and lead.shape==(n,) and np.isfinite(x).all() and (x>=0).all()
    pos=(x>0).astype(float)
    log=np.log1p(x)
    span=np.arange(-96,0)
    rows=np.arange(n)
    # Same weekday as the requested lead, ordered from most recent.
    idx=96-7*(1+np.arange(13)[None,:])+lead[:,None]%7
    day=np.take_along_axis(pos,idx,axis=1)
    amount=np.take_along_axis(log,idx,axis=1)
    nr=pos.sum(1)
    last=(pos[:,::-1]).argmax(1)
    fields=[lead,lead%7,(nr==0),np.where(nr>0,last,96),log[rows,95-last],np.abs(np.diff(pos,axis=1)).mean(1)]
    for w in (3,7,14,28,56,96):
        v=pos[:,-w:]
        a=log[:,-w:]
        s=v.sum(1)
        fields.extend([s/w,a.sum(1)/np.maximum(1,s),a.std(1),a.max(1),np.median(a,axis=1)])
    for w in (3,7,13):
        z=day[:,:w]
        s=z.sum(1)
        a=amount[:,:w]
        fields.extend([s/w,a.sum(1)/np.maximum(1,s),a.max(1),a.mean(1),z.mean(1)-pos[:,-7*w:].mean(1)])
    for w in (7,14,28):
        mix=np.exp2(span/w)
        fields.append((pos*mix).sum(1)/mix.sum())
    weekday=pos[:,-91:].reshape(-1,13,7).mean(1)
    f=weekday[rows,lead%7]
    fields.extend([f-weekday.mean(1),f-weekday.min(1),f-weekday.max(1),weekday.std(1),
                   (pos[:,-28:].mean(1)-pos[:,-84:-28].mean(1)),(pos[:,7:]*pos[:,:-7]).mean(1)])
    return np.column_stack(fields+[log[:,-7:],day,amount[:,:6]]).astype('float32')

def fit(file,out,threads):
    import lightgbm as lgb
    t0=time.monotonic()
    with np.load(file)as f:
        products=f['units'];sid=f['sid']
    assert products.shape==(1116,369) and np.all(products==np.rint(products))
    rng=np.random.default_rng(11)
    data=[];labels=[]
    for i in range(0,len(sid),64):
        v=np.lib.stride_tricks.sliding_window_view(products[i:i+64],120,axis=1).reshape(-1,120)
        # Two distinct leads per origin: one near and one later. No future feature.
        for lo,hi in ((0,3),(3,24)):
            lead=rng.integers(lo,hi,len(v))
            data.append(features(v[:,:96],lead))
            labels.append((v[np.arange(len(v)),96+lead]>0).astype(int))
    matrix=np.concatenate(data);target=np.concatenate(labels)
    print('Training',len(matrix),'support decisions',matrix.shape[1],'features',round(target.mean(),4),flush=True)
    train=lgb.Dataset(matrix,label=target)
    cfg=dict(objective='binary',num_leaves=31,min_data_in_leaf=540,learning_rate=.04,
             feature_fraction=.70,bagging_fraction=.75,bagging_freq=1,lambda_l2=4.,
             deterministic=True,force_col_wise=True,seed=11,max_bin=128,verbosity=-1,num_threads=threads)
    model=lgb.train(cfg,train,num_boost_round=240)
    out.mkdir(exist_ok=False,parents=True)
    model.save_model(str(out/'occurrence.txt'))
    record=dict(n=len(target),features=matrix.shape[1],training_series=len(sid),
                observations=products.shape[1],elapsed=time.monotonic()-t0,version=lgb.__version__,
                model_sha=hashlib.sha256((out/'occurrence.txt').read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record,flush=True)

def infer(model_file,x,h):
    import lightgbm as lgb
    model=lgb.Booster(model_file=str(model_file))
    return np.column_stack([model.predict(features(x,np.full(len(x),j)),num_threads=3)for j in range(h)])

def positive_quantile(x,p):
    y=np.zeros_like(p)
    for i,row in enumerate(x):
        a=np.sort(row[row>0])
        if len(a)==0:continue
        # F(y) = 1-p + p F+(y). Solve F(y)=1/2 when p>1/2.
        q=np.maximum(0.,1.-.5/np.maximum(p[i],.5))
        j=np.clip(np.ceil(q*len(a)).astype(int)-1,0,len(a)-1)
        y[i]=np.where(p[i]>.5,a[j],0.)
    return y

def apply(p,q,base):
    # A distribution at a non-negative integer count has a lower median at zero
    # whenever at least half of its mass is at zero.
    return np.where((p>.5)&(q>0),np.maximum(1.,np.floor(.5*(q+np.maximum(0.,base))+.5)),0.)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--train',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--threads',type=int,default=4)
    r=a.parse_args()
    fit(r.train,r.out,r.threads)
