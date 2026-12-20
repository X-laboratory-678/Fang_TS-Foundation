"""Transition and scale features for a historical forecasting branch. No future observations."""
from pathlib import Path
import argparse,sys,time,json
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'tsfoundation_v25'))
from features_v25 import extract_causal_features_v25,apply_cpsc_shifts_v2,DOMAINS


def encode(x,d,h):
    x=np.array(x,dtype=np.float64)
    f=extract_causal_features_v25(x,h)
    sd=x.std(1,keepdims=True)
    mu=x.mean(1,keepdims=True)
    s=np.where(sd>1e-8,sd,1.)
    z=(x-mu)/s
    dif=np.diff(z,axis=1)
    last=z[:,-1,None]
    w=np.quantile(z,[.02,.1,.25,.5,.75,.9,.98],axis=1).T
    blocks=[z[:,-12:],dif[:,-8:],w,z[:,-12:]-last,np.diff(dif[:,-6:],axis=1),
            np.clip(mu/s,-30,30),np.clip(x[:,-1:]/s,-30,30),
            np.stack([d==k for k in DOMAINS],1), (x==0).mean(1,keepdims=True)]
    for p in (3,6,12,24,48,96):
        v=z[:,-p:]
        blocks.extend([np.stack([v.mean(1),v.std(1),v.max(1),v.min(1),
                                    np.median(v,1),np.abs(np.diff(v,axis=1)).mean(1),
                                    np.mean(v<=last,axis=1)],axis=1),
                                   v.mean(1,keepdims=True)-last])
    # States and time since last transition at relative thresholds.
    for t in (0,2,3,4,6):
        high=z>w[:,t:t+1]
        same=high==high[:,-1:]
        start=np.where(same.all(1),96,np.argmin(same[:,::-1],axis=1))
        v=np.stack([start,high[:,-1],np.mean(high,1),np.mean(high[:,-8:],1),
                    np.mean(high[:,1:]!=high[:,:-1],1)],axis=1)
        blocks.append(v)
    for k in (2,3,4,5,6,7,8,12,24):
        corr=(z[:,k:]*z[:,:-k]).mean(1)
        blocks.append(np.stack([corr,z[:,-k],np.mean(np.abs(z[:,-12:]-z[:,-12-k:-k]),1)],1))
    for win in (18,48,96):
        v=z[:,-win:]
        window=(np.hanning(win)**.4)[None]
        y=(v-(v*window).sum(1,keepdims=True)/window.sum())*window
        ft=np.fft.rfft(y,n=win*8)
        ft[:,:8]=0
        amp=np.abs(ft)
        i=amp.argmax(1)
        coeff=ft[np.arange(len(x)),i]*np.exp(2j*np.pi*(win-1)*i/(win*8))/window.sum()
        blocks.append(np.stack([i,coeff.real,coeff.imag,np.abs(coeff),
                                np.abs(coeff)/np.maximum(v.std(1),1e-5)],1))
    ctx=np.concatenate(blocks,axis=1).astype(np.float32)
    b=f['basis']
    recent=np.median(z[:,-24:],axis=1,keepdims=True)
    anchors=np.repeat(last,h,axis=1)
    for dom,k in [('electricity',5),('mobility',3),('retail',11)]:
        m=d==dom
        anchors[m]=b[m,:,k]
    m=d=='industrial'
    anchors[m]=recent[m]
    ctx=np.clip(ctx,-100.,100.)
    return ctx,b,mu,s,sd,anchors
def matrix(ctx,b,lead,anchor):
    return np.concatenate([ctx,b[:,lead,:],b[:,lead,:]-anchor[:,lead,None]],axis=1).astype(np.float32)
def predict(x,d,h,folder):
    import lightgbm as lgb
    ctx,b,mu,s,sd,anchor=encode(x,d,h)
    res={}
    for mode in ('level','deviation'):
        a=np.zeros((len(x),h)) if mode=='level'else anchor
        v=[]
        for j in range(h):
            bst=lgb.Booster(model_file=str(folder/f'{mode}_{j}.txt'))
            v.append(bst.predict(matrix(ctx,b,j,anchor),num_threads=3))
        res['tree_'+mode]=np.where(sd>1e-8,mu+s*(a+np.stack(v,1)),mu)
    return res

def fit(args):
    import lightgbm as lgb
    h=args.horizon
    mode=args.mode
    path=args.out/f'h{h}'
    path.mkdir(parents=True,exist_ok=True)
    with np.load(args.early/f'sft_h{h}.npz',allow_pickle=False) as z:
        train=apply_cpsc_shifts_v2(z['x'],z['y'],z['d'],z['sid'],z['w'])
    ctx,b,mu,s,sd,anchor=encode(train['x'],train['d'],h)
    scale=np.asarray([len(train['d'])/6/max(1,(train['d']==k).sum()) for k in DOMAINS])
    weights=np.clip(np.stack([train['d']==k for k in DOMAINS],1)@scale,.65,2.5)
    weights[sd[:,0]<=1e-8]=0.
    y=np.clip((train['y']-mu)/s,-8,8)
    if mode=='deviation':y=y-anchor
    # Fixed training budget and random seed. Each lead has its own regressor, pooled across domains.
    for j in range(h):
        dst=path/f'{mode}_{j}.txt'
        if dst.exists():continue
        t=time.monotonic()
        m=matrix(ctx,b,j,anchor)
        record=lgb.Dataset(m,label=y[:,j],weight=weights)
        config={'objective':'regression_l1','learning_rate':.06,'num_leaves':31,'min_data_in_leaf':52,
                'feature_fraction':.63,'bagging_fraction':.83,'bagging_freq':1,'lambda_l2':3.,
                'verbosity':-1,'deterministic':True,'force_col_wise':True,'seed':11,'num_threads':args.threads,
                'max_bin':96}
        model=lgb.train(config,record,num_boost_round=190)
        model.save_model(str(dst))
        print(h,mode,j+1,round(time.monotonic()-t,2),flush=True)
    for phase in ('preference_train','validation'):
        with np.load(args.early/f'{phase}_h{h}.npz',allow_pickle=False)as z:
            v,b,mu,s,sd,a=encode(z['x'],z['d'],h)
            f=[]
            for j in range(h):
                bst=lgb.Booster(model_file=str(path/f'{mode}_{j}.txt'))
                f.append(bst.predict(matrix(v,b,j,a),num_threads=args.threads))
            pred=np.where(sd>1e-8,mu+s*(np.stack(f,1)+(a if mode=='deviation'else 0)),mu)
            dst=args.pred/('tree_'+mode)
            dst.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(dst/f'{phase}_h{h}.npz',w=z['w'],**{'tree_'+mode:pred})
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--horizon',type=int,choices=[3,24],required=True)
    a.add_argument('--early',type=Path,required=True)
    a.add_argument('--pred',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--mode',choices=['deviation','level'],required=True)
    a.add_argument('--threads',type=int,default=4)
    fit(a.parse_args())
