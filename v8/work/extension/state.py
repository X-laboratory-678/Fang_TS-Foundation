"""Two diagnostics for industrial and concentration dynamics, fitted on prefix data.

State features include recent changes, lower-tail occupancy, analogue continuations and
a local oscillation. The forecaster sees only the past 96 points and measurement type.
Compared methods have access to identical auxiliary predictions. No series name lookup.
"""
from pathlib import Path
import json,time,sys,hashlib,argparse
import numpy as np
import lightgbm as lgb
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dense_data import DOMAINS,code
SCOPE=('industrial','environment')
def features(x,tags,d):
    x=np.ascontiguousarray(x,dtype='float64')
    n=len(x)
    assert d in SCOPE and x.shape==(n,96) and np.isfinite(x).all()
    center=x.mean(1,keepdims=True);raw_sd=x.std(1,keepdims=True)
    s=np.where(raw_sd<=1e-8,1.,raw_sd)
    z=(x-center)/s
    last=z[:,-1:]
    u=np.diff(z,axis=1)
    stat=[z[:,-16:],u[:,-10:],np.diff(u[:,-6:],axis=1),tags[:,None],
          center,np.log1p(s),x[:,-3:],np.quantile(z,[.01,.1,.25,.5,.75,.9,.99],axis=1).T]
    for p in (3,6,12,24,48,96):
        a=z[:,-p:]
        v=u[:,-min(p,len(u[0])):]
        stat.extend([j[:,None]for j in (a.min(1),a.mean(1),a.max(1),a.std(1),np.median(a,1),
                     v.mean(1),v.std(1),np.mean(np.abs(v),1),np.mean(a<=last,1),
                     ((a-a.mean(1,keepdims=True))*np.linspace(-1,1,p)).mean(1))])
    for frac in (.02,.25,.5,.75,.98):
        q=np.quantile(z,frac,axis=1,keepdims=True)
        mask=z>q
        stat.extend([np.argmax((mask!=mask[:,-1:])[:,::-1],1)[:,None],mask.mean(1)[:,None]])
    j=np.arange(24)
    mats=[]
    if d=='industrial':
        for width in (24,48,96):
            a=z[:,-width:]
            w=np.exp(np.linspace(-1.6,0,width))
            mu=np.average(a,1,weights=w)[:,None]
            spec=np.fft.rfft((a-mu)*w,axis=1,n=width*6)
            spec[:,:6]=0
            freq=np.abs(spec).argmax(1)
            omega=2*np.pi*freq[:,None]/(width*6)
            r=spec[np.arange(n),freq][:,None]/w.sum()*2*np.exp(1j*omega*(width-1))
            projection=(r*np.exp(1j*omega*(j+1))).real+mu
            stat.extend([omega,r.real,r.imag,np.abs(r)])
            mats.append(projection)
        for width in (4,9,18):
            lag=np.arange(1,96-width+1)
            # Compare the suffix ending at the origin to suffixes ending at candidate past origins.
            diff=np.zeros((n,len(lag)))
            for b in range(width):
                diff+=(z[:,95-b,None]-z[:,95-lag-b])**2*(1-b/width)
            diff/=((width+1)*.5)
            temp=.03+.18*np.median(diff,axis=1,keepdims=True)
            w=np.exp(-diff/temp-.014*lag)
            # Only past continuations known by the forecast origin may contribute.
            m=np.cumsum(w[:,::-1],axis=1)[:,::-1]
            stat.extend([diff[:,:10],diff.min(1,keepdims=True),np.argmin(diff,axis=1)[:,None]])
            near=[];mean=[];sd=[]
            for jj in j:
                past=z[:,96+jj-lag[jj:]]
                mass=w[:,jj:]/np.maximum(1e-40,m[:,jj,None])
                near.append(past[np.arange(n),np.argmax(mass,axis=1)])
                phi=(past*mass).sum(1)
                mean.append(phi)
                sd.append(np.sqrt(np.maximum((past**2*mass).sum(1)-phi**2,0)))
            mats.extend([np.stack(v,axis=1)for v in (mean,sd,near)])
        anchor=np.broadcast_to(np.median(z[:,-24:],axis=1)[:,None],(n,24))
    else:
        logx=np.log1p(np.maximum(x,0))
        stat.extend([logx[:,-6:],np.diff(logx[:,-6:],axis=1),np.log1p(np.maximum(x[:,-1:],0))-np.mean(logx,1,keepdims=True)])
        for p in (6,12,24,48):
            a=logx[:,-p:]
            stat.extend([v[:,None]for v in (a.mean(1),a.std(1),a.min(1),a.max(1))])
        for p in (24,48,72):
            stat.extend([z[:,-p-2:-p+2],z[:,-p-2:-p+2]-last])
        anchor=np.broadcast_to(last,(n,24))
    for m in (z[:,-24:],z[:,-48:-24],z.reshape(-1,4,24).mean(1),np.median(z.reshape(-1,4,24),axis=1)):
        mats.append(m)
    ctx=np.column_stack(stat)
    return ctx.astype('f'),np.stack(mats,2).astype('f'),anchor.astype('f'),center,s

def batch(x,tags,d):
    parts=[features(x[j:j+2048],tags[j:j+2048],d) for j in range(0,len(x),2048)]
    return tuple(np.concatenate(v) for v in zip(*parts))

def matrix(a,j):
    ctx,frames,anchor=a[:3]
    return np.concatenate([ctx,frames[:,j,:],frames[:,j,:]-anchor[:,j:j+1]],axis=1)
def apply(handle,x,tags,d,h,threads=2):
    a=batch(x,tags,d)
    out=[]
    for j in range(h):
        model=lgb.Booster(model_file=str(handle/d/f'{j:02d}.txt'))
        out.append(model.predict(matrix(a,j),num_threads=threads))
    _,_,base,mu,s=a
    r=mu+s*(np.stack(out,1)+base[:,:h])
    idx=x.min(1)>=0
    r[idx]=np.maximum(0,r[idx])
    return r
def main(args):
    d=args.domain
    root=args.out/d
    root.mkdir(parents=True,exist_ok=True)
    with np.load(args.train/'train.npz')as z:
        i=z['idx']
        i=i[i[:,2]==DOMAINS.index(d)]
        mat=z['x'][i[:,:1]+np.arange(120)]
    x=mat[:,:96];y=mat[:,96:]
    p0=time.monotonic()
    a=batch(x,i[:,1],d)
    _,_,base,mu,s=a
    # Bounded weights favor errors measured on the physical scale within a variable.
    weights=np.empty(len(i))
    for k in np.unique(i[:,1]):
        idx=i[:,1]==k
        weights[idx]=(s[idx,0]/np.median(s[idx,0])).clip(.2,4.)
    target=((y-mu)/s-base).clip(-10,10)
    print(d,'complete data',len(x),'features',matrix(a,0).shape[1],'sec',round(time.monotonic()-p0,1),flush=True)
    test={}
    for h in (3,24):
        for phase in ('validation','preference_train'):
            with np.load(args.early/f'{phase}_h{h}.npz')as t:
                ix=t['d']==d
                tag=np.array([code(d,sid)for sid in t['sid'][ix]])
                test[(phase,h)]=(batch(t['x'][ix],tag,d),t['w'][ix],t['x'][ix].min(1)>=0)
    for j in range(args.start,24,args.stride):
        path=root/f'{j:02d}.txt'
        if not path.exists():
            cfg=dict(objective='regression_l1',learning_rate=.053,num_leaves=31,min_data_in_leaf=110,
                feature_fraction=.56,bagging_fraction=.86,bagging_freq=1,lambda_l2=5.,max_bin=96,
                seed=11,deterministic=True,force_col_wise=True,verbosity=-1,num_threads=args.threads)
            train=lgb.Dataset(matrix(a,j),label=target[:,j],weight=weights)
            m=lgb.train(cfg,train,num_boost_round=200)
            m.save_model(str(path))
        else:m=lgb.Booster(model_file=str(path))
        for (phase,h),(t,w,nn) in test.items():
            if j>=h:continue
            val=t[3][:,0]+t[4][:,0]*(m.predict(matrix(t,j),num_threads=args.threads)+t[2][:,j])
            val[nn]=np.maximum(val[nn],0.)
            np.savez_compressed(root/f'{phase}_h{h}_{j:02d}.npz',w=w,p=val)
        print('completed',d,j,'time',round(time.monotonic()-p0,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--early',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--domain',choices=SCOPE,required=True)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stride',type=int,default=1)
    a=p.parse_args()
    assert 0<=a.start<a.stride
    main(a)
