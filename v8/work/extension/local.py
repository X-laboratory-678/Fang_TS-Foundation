"""Numerical residual branch trained on historical windows only.

The branch predicts in local coordinates. It never accepts series identities, test
targets, peer outputs or calendar dates. A separately fitted selector combines it
with a frozen TS-Foundation forecast. Forecasts at unseen sites use the same mapping.
"""
import argparse, json, sys, hashlib, os, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'tsfoundation_v25'))
from features_v25 import extract_causal_features_v25, apply_cpsc_shifts_v2, DOMAINS

def inputs(x,d,h):
    x=np.ascontiguousarray(x,dtype='float64')
    assert x.shape==(len(d),96) and np.isfinite(x).all()
    feats=extract_causal_features_v25(x,h)
    mu=x.mean(1,keepdims=True)
    s=x.std(1,keepdims=True)
    stable=s>1e-8
    s=np.where(stable,s,1.)
    z=(x-mu)/s
    last=z[:,-1:]
    dom=np.stack([(d==k).astype('float64')for k in DOMAINS],1)
    # Channel identities are derived from the time series. No series lookup.
    dz=np.diff(z,axis=1,prepend=z[:,:1])
    quant=np.quantile(z,[.10,.25,.5,.75,.90],axis=1).T
    trend=[(z[:,-p:].mean(1),z[:,-p:].std(1)) for p in (3,6,12,24,48)]
    starts=np.stack([q for v in trend for q in v],1)
    context=np.concatenate([feats['stats'],dom*2,quant,starts,last,stable,(x.min(1)>=0)[:,None],
                            (x==0).mean(1)[:,None], np.clip(mu/s,-20,20)*.1],axis=1)
    q=feats['q_feat']
    # Moving autoregressions and harmonic prediction for the last cycles.
    # Damped AR and harmonic branches use only the supplied history.
    modes=[]
    for width, p,alpha in [(96,12,.75),(48,6,.5),(24,4,.4)]:
        ar=z[:,-width:]
        lag=np.lib.stride_tricks.sliding_window_view(ar,p+1,axis=1)
        lagged=lag[:,:,:p]
        target=lag[:,:,p]
        center=ar.mean(1)
        lagged=lagged-center[:,None,None]
        target=target-center[:,None]
        coef=np.linalg.solve(np.einsum('bti,btj->bij',lagged,lagged)+np.eye(p)[None]*alpha,
                             np.einsum('bti,bt->bi',lagged,target)[:,:,None])[:,:,0]
        hist=np.empty((len(x),p+h))
        hist[:,:p]=ar[:,-p:]-center[:,None]
        for j in range(h):hist[:,j+p]=np.clip((hist[:,j:j+p]*coef).sum(1),-6,6)
        modes.append(hist[:,p:]+center[:,None])
    leap=np.arange(1,h+1,dtype=float)
    for win in (24,48,96):
        t=np.arange(-win+1,1)
        r=z[:,-win:]
        # Estimate the dominant frequency on a grid finer than one Fourier bin.
        w=np.hanning(win)[None,:]**.5
        c=(r*w).sum(1,keepdims=True)/w.sum()
        e=(r-c)*w
        sp=np.fft.rfft(e,n=win*6,axis=1)
        sp[:,:6]=0
        at=np.abs(sp).argmax(1)
        freq=at[:,None]*(2*np.pi/(win*6))
        pair=sp[np.arange(len(r)),at]/w.sum()*2
        delta=pair.real[:,None]*np.cos(freq*(win-1+leap))-pair.imag[:,None]*np.sin(freq*(win-1+leap))
        modes.append(delta+c)
    lag=np.stack(modes,2)
    lead=leap[None,:,None]*np.ones((len(x),1,1))
    local=np.concatenate([q,feats['basis'],lag, np.repeat(dom[:,None,:],h,axis=1)*2,
                          np.log1p(lead)*.5, lead/h, 1/lead],axis=2)
    templates=np.concatenate([feats['basis'],lag],2)
    seq=np.stack([z,dz,np.abs(dz), (x==0), z-last,
                  (x>=np.quantile(x,.9,axis=1,keepdims=True)).astype(float)],1)
    y0=np.broadcast_to(last,(len(x),h)).copy()
    for group,name in [('electricity','lag96'),('mobility','lag24'),('retail','med7'),('industrial','short')]:
        m=d==group
        if name=='short':y0[m]=np.median(z[m,-24:],axis=1)[:,None]
        else:y0[m]=templates[m,:,{'lag96':5,'lag24':3,'med7':11}[name]]
    y0[(d=='retail')]=.65*y0[(d=='retail')]+.35*templates[(d=='retail'),:,9]
    xs=tuple(torch.from_numpy(np.ascontiguousarray(np.clip(a,-10,10),dtype=np.float32))
             for a in (seq,local,context,templates,y0))
    return xs,mu,s,stable

class Block(nn.Module):
    def __init__(self,width,drop=.12):
        super().__init__()
        self.f=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.SiLU(),nn.Dropout(drop),
                             nn.Linear(2*width,width))
    def forward(self,x):return x+self.f(x)

class Branch(nn.Module):
    def __init__(self,dimensions,h,style):
        super().__init__()
        seq,local,ctx,bases,_=dimensions
        self.h=h
        self.style=style
        width=128
        head=64
        self.embed=nn.Sequential(nn.Linear(ctx[-1],64),nn.SiLU(),nn.Linear(64,48))
        if style=='conv':
            self.first=nn.Sequential(nn.Conv1d(seq[0],24,5,stride=2,padding=2),nn.SiLU(),
                nn.Conv1d(24,32,5,2,2),nn.SiLU(),nn.Conv1d(32,32,3,2,1),nn.SiLU(),nn.Flatten())
            n=32*12
        else:
            self.first=nn.Sequential(nn.Flatten(),nn.Dropout(.03))
            n=96*3
        self.global_map=nn.Sequential(nn.Linear(n+48,width),Block(width),Block(width),nn.LayerNorm(width))
        self.lead=nn.Sequential(nn.Linear(local[-1],head),nn.SiLU(),nn.Linear(head,head))
        self.project=nn.Linear(width,head)
        self.output=nn.Sequential(nn.Linear(head+head,head),nn.SiLU(),nn.Dropout(.05),nn.Linear(head,head),nn.SiLU(),
                                  nn.Linear(head,bases[-1]+1))
        self.residual=nn.Linear(width,h)
        self.pos=nn.Parameter(torch.randn(1,h,head)*.04)
        self.residual.weight.data.zero_()
        self.residual.bias.data.zero_()

    def forward(self,seq,q,ctx,bases,y0):
        feats=self.first(seq if self.style=='conv'else seq[:,:3,:])
        whole=self.global_map(torch.cat((feats,self.embed(ctx)),1))
        head=self.lead(q)+self.pos
        gate=self.project(whole)[:,None,:].expand_as(head)
        out=self.output(torch.cat([head,gate],2))
        anchor=(torch.softmax(out[:,:,:-1],-1)*bases).sum(-1)
        w=.1 if self.style=='delta'else 1.
        return w*anchor+(1-w)*y0+out[:,:,-1]+self.residual(whole)

def tensors(path,h,augment):
    with np.load(path,allow_pickle=False)as a:
        az=({k:a[k] for k in ('x','d','w','y')} if not augment else
            apply_cpsc_shifts_v2(a['x'],a['y'],a['d'],a['sid'],a['w']))
    xs,mu,s,b=inputs(az['x'],az['d'],h)
    y=np.clip((az['y']-mu)/s,-12,12)
    return xs,torch.from_numpy(y.astype('float32')),az

@torch.inference_mode()
def predict(model,xx,batch=512):
    model.eval()
    return torch.cat([model(*[x[i:i+batch] for x in xx])for i in range(0,len(xx[0]),batch)]).cpu().numpy()

def fit(root,out,h,style,seeds,epochs):
    print('Preparing inputs',h,style,flush=True)
    xx,yy,az=tensors(root/f'sft_h{h}.npz',h,True)
    all_early={}
    for phase in ('preference_train','validation'):
        with np.load(root/f'{phase}_h{h}.npz',allow_pickle=False)as z:
            all_early[phase]=(inputs(z['x'],z['d'],h),z['w'])
    dims=[x.shape[1:] for x in xx]
    n=len(yy)
    for seed in seeds:
        path=out/f'{style}_h{h}_s{seed}'
        path.mkdir(exist_ok=True,parents=True)
        if (path/'summary.json').exists():continue
        start=time.monotonic()
        torch.manual_seed(seed)
        np.random.seed(seed)
        model=Branch(dims,h,style)
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.018)
        weights=torch.from_numpy(np.stack([np.where(az['d']==d,1.,0)for d in DOMAINS]).T.astype('float32'))
        per=(n/len(DOMAINS)/weights.sum(0)).clip(.7,2.)
        per=(per*weights).sum(1)
        nweights=sum(p.numel()for p in model.parameters())
        print('Start',path.name,nweights,'parameters',n,'windows',flush=True)
        batch=256
        avg=None
        steps=0
        for epoch in range(1,epochs+1):
            model.train()
            for b in torch.randperm(n).split(batch):
                steps+=1
                prog=steps/(epochs*math.ceil(n/batch))
                lrate=.002*(.06+.94*.5*(1+math.cos(math.pi*prog)))
                for pg in opt.param_groups:pg['lr']=lrate
                opt.zero_grad(set_to_none=True)
                pred=model(*(x[b]for x in xx))
                diff=pred-yy[b]
                loss=torch.sqrt(diff.square()+.0009).mean(1)+.045*diff.diff(dim=1).abs().mean(1)
                loss=(per[b]*loss).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            if epoch>epochs-4:
                if avg is None:avg={k:p.detach().clone()/4 for k,p in model.named_parameters()}
                else:
                    for k,p in model.named_parameters():avg[k].add_(p.detach()/4)
            if epoch%4==0:print(path.name,'epoch',epoch,'s',round(time.monotonic()-start,1),flush=True)
        model.load_state_dict(avg,strict=True)
        torch.save(avg,path/'state.pt')
        for phase,(pack,w)in all_early.items():
            xs,mu,s,stable=pack
            forecast=np.where(stable,predict(model,xs)*s+mu,mu)
            np.savez_compressed(path/(phase+'.npz'),w=w,p=forecast)
        record=dict(seed=seed,h=h,parameters=nweights,n=n,steps=steps,epochs=epochs,time_s=time.monotonic()-start,
                    arch=style,dims=[list(d)for d in dims],sha256=hashlib.sha256((path/'state.pt').read_bytes()).hexdigest())
        (path/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        print('Complete',path.name,round(record['time_s'],1),flush=True)

def apply(handle,x,d,h):
    pack,mu,s,stable=inputs(x,d,h)
    out=[]
    for root in handle:
        cfg=json.loads((root/'summary.json').read_text())
        model=Branch(cfg['dims'],h,cfg['arch'])
        model.load_state_dict(torch.load(root/'state.pt',map_location='cpu',weights_only=True))
        out.append(np.where(stable,predict(model,pack)*s+mu,mu))
    return np.mean(out,axis=0)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--early',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--horizon',type=int,choices=[3,24],required=True)
    a.add_argument('--style',choices=['dense','conv','delta'],required=True)
    a.add_argument('--seeds',type=int,nargs='+',default=[11,29,47])
    a.add_argument('--epochs',type=int,default=24)
    args=a.parse_args()
    assert args.epochs>=4
    torch.set_num_interop_threads(1)
    fit(args.early,args.out,args.horizon,args.style,args.seeds,args.epochs)
