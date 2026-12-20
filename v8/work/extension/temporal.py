"""Dense-prefix auxiliary model. One 24-step fit provides both 3- and 24-step estimates.

Only numerical history and broad measurement category enter the network. It uses a
shared representation and a lead-dependent combination of temporal templates.
This model uses additional sliding starts, unlike the capped-window experiment.
"""
from pathlib import Path
import argparse, json, time, hashlib, math, sys, os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dense_data import DOMAINS, CATEGORIES, code

STYLES=('convolution','joint','mixer')
SEEDS=(11,29,47)
# Sampling weights are specified before fitting. Changing style never changes the input corpus.
COUNTS=(410,154,82,225,102,51)

class Residual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.block=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.SiLU(),nn.Dropout(.10),nn.Linear(2*d,d))
    def forward(self,x):
        return x+self.block(x)

class Temporal(nn.Module):
    def __init__(self,style,ntags=len(CATEGORIES)):
        super().__init__()
        assert style in STYLES
        self.style=style
        self.emb=nn.Embedding(ntags,24)
        self.register_buffer('lead',torch.arange(24,dtype=torch.long))
        self.register_buffer('shift', torch.stack([torch.arange(24)%p+96-p for p in (2,3,4,6,7,8,12,24,48,96)],1))
        self.register_buffer('window_idx',torch.arange(-7,8)[None,:].add(torch.arange(24)[:,None]).remainder(96))
        direct=0
        if style!='convolution':
            self.linear=nn.Sequential(nn.Flatten(),nn.Dropout(.035),nn.Linear(3*96,128),nn.LayerNorm(128),nn.SiLU(),Residual(128))
            direct+=128
        if style!='mixer':
            self.conv=nn.Sequential(nn.Conv1d(5,32,5,padding=2),nn.SiLU(),nn.Conv1d(32,48,5,stride=2,padding=2),nn.SiLU(),
                nn.Conv1d(48,48,5,stride=2,padding=2),nn.SiLU(),nn.Conv1d(48,48,5,stride=2,padding=2),nn.SiLU(),
                nn.Flatten(),nn.Linear(48*12,144),nn.LayerNorm(144),nn.SiLU(),Residual(144))
            direct+=144
        self.join=nn.Sequential(nn.Linear(direct+24+23,192),Residual(192),Residual(192),nn.LayerNorm(192))
        self.query=nn.Sequential(nn.Linear(19+15+3,64),nn.SiLU(),nn.Linear(64,64))
        self.position=nn.Parameter(torch.randn(1,24,64)*.06)
        self.kv=nn.Linear(192,64)
        self.combine=nn.Sequential(nn.Linear(128,80),nn.SiLU(),nn.Dropout(.06),nn.Linear(80,64),nn.SiLU(),nn.Linear(64,20))
        self.direct=nn.Linear(192,24)
        with torch.no_grad():
            self.direct.weight.mul_(.1);self.direct.bias.zero_()
    def forward(self,z,tag,zero,ratio):
        last=z[:,-1:]
        delta=torch.diff(z,dim=1,prepend=z[:,:1])
        seq=torch.stack((z,delta,delta.abs(),z-last,zero),dim=1)
        parts=[self.emb(tag)]
        if self.style!='convolution':parts.append(self.linear(seq[:,:3]))
        if self.style!='mixer':parts.append(self.conv(seq))
        pool=[last,ratio.clamp(-18,18)*.1,zero.mean(1,keepdim=True),delta.abs().mean(1,keepdim=True),delta[:,-1:]]
        for w in (3,6,12,24,48,72):
            a=z[:,-w:]
            pool.extend([a.mean(1,keepdim=True),a.std(1,correction=0,keepdim=True),delta[:,-w:].abs().mean(1,keepdim=True)])
        rep=self.join(torch.cat(parts+pool,1))
        bank=z[:,self.shift]
        day=z.reshape(-1,4,24)
        wk=z[:,-91:].reshape(-1,13,7)
        cycle=wk.median(1)[0][:,self.lead%7]
        step=self.lead.to(z.dtype)[None,:]+1
        trend=last+(z[:,-3:].mean(1,keepdim=True)-z[:,-6:-3].mean(1,keepdim=True))*.24*(step*4/(4+step))
        anchors=torch.cat((last,z[:,-4:].mean(1,keepdim=True),z[:,-24:].mean(1,keepdim=True),
                           z[:,-12:].median(1,keepdim=True)[0],torch.zeros_like(last)),1)
        bank=torch.cat((bank,anchors[:,None,:].expand(-1,24,-1),cycle[:,:,None],day.mean(1)[:,:,None],
                       day.median(1)[0][:,:,None],trend[:,:,None]),2)
        pos=torch.stack((step/24,step.reciprocal(),step.log()/3),2).expand(len(z),-1,-1)
        q=self.query(torch.cat([bank,z[:,self.window_idx],pos],2))+self.position
        combine=self.combine(torch.cat([q,self.kv(rep)[:,None,:].expand(-1,24,-1)],2))
        base=(combine[:,:,:-1].softmax(-1)*bank).sum(-1)
        return base+combine[:,:,-1]+.30*self.direct(rep)

def normalize(x):
    mu=x.mean(1,keepdim=True)
    std=x.std(1,correction=0,keepdim=True)
    s=torch.where(std>1e-8,std,torch.ones_like(std))
    return ((x-mu)/s).float().clamp(-12,12),(x==0).float(),(mu/s).float(),mu,s,std>1e-8

@torch.no_grad()
def predict(m,x,tags,h,device='cpu'):
    assert h in (3,24) and np.isfinite(x).all()
    m.eval()
    pred=[]
    for j in range(0,len(tags),512):
        a=torch.as_tensor(x[j:j+512],device=device,dtype=torch.float64)
        t=torch.as_tensor(tags[j:j+512],device=device,dtype=torch.long)
        z,zero,ratio,mu,s,good=normalize(a)
        y=torch.where(good,mu+s*m(z,t,zero,ratio)[:,:h],mu)
        y=torch.where(a.amin(1,keepdim=True)>=0,y.clamp_min(0),y)
        pred.append(y.cpu().numpy())
    p=np.concatenate(pred,axis=0)
    assert p.shape==(len(x),h) and np.isfinite(p).all()
    return p

def codes(d,sid):
    return np.array([code(domain,k)for domain,k in zip(d,sid)])

def apply(paths,x,d,sid,h):
    tag=codes(d,sid)
    out=[]
    for path in paths:
        record=json.loads((path/'summary.json').read_text())
        f=path/'state.pt'
        assert sha(f)==record['sha256']
        m=Temporal(record['style'])
        m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
        out.append(predict(m,x,tag,h))
    return np.mean(out,axis=0)

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def fit(args):
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    with np.load(args.data/'train.npz',allow_pickle=False)as z:
        v=torch.tensor(z['x'],device=device,dtype=torch.float64)
        idx=z['idx']
    groups=[torch.tensor(idx[idx[:,2]==d,:2],device=device,dtype=torch.long)for d in range(6)]
    assert all(len(g)>0 for g in groups)
    offsets=torch.arange(120,device=device)
    steps=args.steps
    for seed in args.seeds:
        path=args.out/f'{args.style}_s{seed}'
        path.mkdir(exist_ok=True,parents=True)
        if (path/'summary.json').exists():
            log=json.loads((path/'summary.json').read_text())
            assert log['steps']==args.steps and log['sha256']==sha(path/'state.pt')
            continue
        start=time.monotonic()
        torch.manual_seed(seed)
        np.random.seed(seed)
        m=Temporal(args.style).to(device)
        nweights=sum(p.numel()for p in m.parameters())
        avg=None
        opt=torch.optim.AdamW(m.parameters(),lr=.0018,weight_decay=.018)
        print('Fitting',path.name,nweights,device,flush=True)
        for step in range(1,steps+1):
            zidx=torch.cat([g[torch.randint(len(g),(n,),device=device)]for g,n in zip(groups,COUNTS)])
            batch=v[zidx[:,:1]+offsets]
            h=batch[:,:96]
            y=batch[:,96:]
            z,zero,ratio,mu,s,good=normalize(h)
            target=((y-mu)/s).float().clamp(-8,8)
            lr=.0016*min(1.,step/256)*(.06+.94*.5*(1+math.cos(math.pi*step/steps)))
            for pg in opt.param_groups:pg['lr']=lr
            opt.zero_grad(set_to_none=True)
            yhat=m(z,zidx[:,1],zero,ratio)
            e=yhat-target
            val=torch.sqrt(e.square()+.000225)
            obj=.70*val.mean(1)+.30*val[:,:3].mean(1)+.035*e.diff(dim=1).abs().mean(1)
            loss=(obj*good[:,0]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            if step>steps*3//4 and step%(steps//16)==0:
                with torch.no_grad():
                    if avg is None:avg={k:p.detach().clone()/4 for k,p in m.named_parameters()}
                    else:
                        for k,p in m.named_parameters():avg[k].add_(p.detach()/4)
            if step%max(1,steps//16)==0:
                print('step',step,'loss',round(float(loss.detach()),6),'sec',round(time.monotonic()-start,1),flush=True)
        with torch.no_grad():
            for k,p in m.named_parameters():p.copy_(avg[k])
        torch.save(m.state_dict(),path/'state.pt')
        gpu_time=time.monotonic()-start
        for phase in ('validation','preference_train'):
            for h in (3,24):
                with np.load(args.early/f'{phase}_h{h}.npz',allow_pickle=False) as f:
                    p=predict(m,f['x'],codes(f['d'],f['sid']),h,device)
                    np.savez_compressed(path/f'{phase}_h{h}.npz',p=p,w=f['w'])
        record=dict(style=args.style,seed=seed,steps=steps,batch=sum(COUNTS),samples_per_step=COUNTS,
                num_weights=nweights,eligible=len(idx),train_sec=gpu_time,training=sha(args.data/'train.npz'),
                sha256=sha(path/'state.pt'),gpu=torch.cuda.get_device_name(0)if device!='cpu'else 'CPU',torch=str(torch.__version__))
        (path/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
        print('Complete',path.name,round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--early',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--style',choices=STYLES,required=True)
    p.add_argument('--steps',type=int,default=8192)
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    a=p.parse_args()
    assert a.steps>=16 and a.steps%16==0
    torch.set_num_interop_threads(1)
    fit(a)
