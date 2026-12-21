"""Fit the common auxiliary forecaster to earlier target observations.

This experiment is separate from evaluation without target-specific updates. The
temporal auxiliary starts from the primary numerical branch. Language-backbone weights are fixed.
All matched-combination references receive the same per-task auxiliary outputs.
"""
from pathlib import Path
import time, sys, json, math, argparse, hashlib
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from temporal import Temporal, normalize, predict, sha, SEEDS

# Initialization of the new channel embeddings from source cadence, before fitting.
START={'ett1/H':0, 'jena_weather/H':1, 'SZ_TAXI/15T':0, 'm4_hourly':0,
       'bizitobs_l2c/H':0, 'restaurant':4, 'covid_deaths':2}

def train(p,root,target,task,seed,validation,device):
    key=task.replace('/','__')
    path=target/key/f's{seed}'
    path.mkdir(exist_ok=True,parents=True)
    if (path/'summary.json').exists():
        assert sha(path/'state.pt')==json.loads((path/'summary.json').read_text())['sha256']
        return
    begin=time.monotonic()
    torch.manual_seed(seed)
    np.random.seed(seed)
    old=root/f'joint_s{seed}'
    desc=json.loads((old/'summary.json').read_text())
    assert desc['style']=='joint' and desc['seed']==seed and desc['steps']==8192
    assert sha(old/'state.pt')==desc['sha256']
    prefix=p/'training'/(key+'.npz')
    with np.load(prefix,allow_pickle=False)as a:
        arr=torch.tensor(a['x'],device=device,dtype=torch.float64)
        idx=torch.tensor(a['idx'][:,:2],device=device,dtype=torch.long)
    n_tags=int(idx[:,1].max().item())+1
    model=Temporal('joint',ntags=n_tags).to(device)
    w=torch.load(old/'state.pt',map_location='cpu',weights_only=True)
    w['emb.weight']=w['emb.weight'][START[task]:START[task]+1].repeat(n_tags,1).clone()
    model.load_state_dict(w)
    rate=3e-4
    opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.02)
    n=len(idx); batch=min(256,n)
    steps=32*max(6,min(48,round(n**.5/6)))
    off=torch.arange(120,device=device)
    avg=None
    for j in range(1,steps+1):
        b=idx[torch.randint(n,(batch,),device=device)]
        buf=arr[b[:,:1]+off]
        z,zero,ratio,mu,s,good=normalize(buf[:,:96])
        y=((buf[:,96:]-mu)/s).float().clamp(-10.,10.)
        for group in opt.param_groups:
            group['lr']=rate*min(1,j/32)*(.06+.94*.5*(1+math.cos(math.pi*j/steps)))
        opt.zero_grad(set_to_none=True)
        res=model(z,b[:,1],zero,ratio)-y
        obs=torch.sqrt(res.square()+.0004).mean(1)+.025*res.diff(dim=1).abs().mean(1)
        loss=(obs*good[:,0]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j>steps//2 and j%(steps//8)==0:
            with torch.no_grad():
                if avg is None: avg={k:v.detach().clone()/4 for k,v in model.named_parameters()}
                else:
                    for k,v in model.named_parameters():avg[k].add_(v.detach()/4)
    with torch.no_grad():
        for k,v in model.named_parameters():v.copy_(avg[k])
    torch.save(model.state_dict(),path/'state.pt')
    ix=validation['task']==task
    yhat=predict(model,validation['x'][ix],validation['tag'][ix],24,device)
    np.savez_compressed(path/'validation.npz',w=validation['w'][ix],p=yhat)
    t=time.monotonic()-begin
    summary=dict(task=task,seed=seed,pretrained_sha=desc['sha256'],data_sha=sha(prefix),n=n,
                 weights=sum(v.numel()for v in model.parameters()),steps=steps,batch=batch,ntag=n_tags,rate=rate,
                 sha256=sha(path/'state.pt'),sec=t)
    (path/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Trained',task,seed,n,'origins',steps,'steps',round(t,1),'sec',flush=True)

def apply(root,x,task,tag):
    out=np.full((len(x),24),np.nan)
    for k in sorted(set(task)):
        forecasts=[]
        ix=task==k
        for s in SEEDS:
            folder=root/k.replace('/','__')/f's{s}'
            desc=json.loads((folder/'summary.json').read_text())
            f=folder/'state.pt'
            assert sha(f)==desc['sha256']
            m=Temporal('joint',ntags=desc['ntag'])
            m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
            forecasts.append(predict(m,x[ix],tag[ix],24))
        out[ix]=np.mean(forecasts,axis=0)
    assert np.isfinite(out).all()
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    a=p.parse_args()
    with np.load(a.prefix/'validation.npz',allow_pickle=False)as pack:
        val={k:pack[k]for k in ('x','tag','w','task')}
    device='cuda:0'if torch.cuda.is_available()else 'cpu'
    torch.set_num_interop_threads(1)
    for seed in a.seeds:
        for t in sorted(set(val['task'])):
            train(a.prefix,a.source,a.out,t,seed,val,device)
