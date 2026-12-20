"""Train dedicated-forecaster controls on the same target examples and update budget.

Supply a local pretrained model folder and the corresponding primary adapter. Run each
method in the matching environment. The script never loads the final outcome archive.
"""
from pathlib import Path
import numpy as np
import json,sys,time,math,argparse,gc
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from adapt import BATCH, STEPS, EPOCHS, WARM, schedule, task_data, score, save_report, train, sha
RATES={'Chronos-2':1e-5,'TimesFM-2.5':1e-4,'Moirai-2':3e-4}
PARAMS={'Chronos-2':1206912,'TimesFM-2.5':1382912,'Moirai-2':155136}

class RankUpdate(nn.Module):
    def __init__(self,layer):
        super().__init__()
        self.base=layer
        self.drop=nn.Dropout(.05)
        self.upA=nn.Linear(layer.in_features,8,bias=False)
        self.upB=nn.Linear(8,layer.out_features,bias=False)
    def forward(self,x):
        return self.base(x)+2*self.upB(self.upA(self.drop(x)))

def load(a):
    if a.method=='Moirai-2':
        from uni2ts.model.moirai2 import Moirai2Forecast,Moirai2Module
        from safetensors.torch import load_file
        m=Moirai2Module(**json.loads((a.base/'config.json').read_text()))
        m.load_state_dict(load_file(a.base/'model.safetensors',device='cpu'),strict=True)
        m.requires_grad_(False)
        for key,mod in list(m.named_modules()):
            if not isinstance(mod,nn.Linear):continue
            if ('.self_attn.'in key and key.rsplit('.',1)[1]in ('q_proj','k_proj','v_proj','out_proj'))or key=='out_proj.output_layer':
                k,slot=key.rsplit('.',1)
                setattr(m.get_submodule(k),slot,RankUpdate(mod))
        model=Moirai2Forecast(prediction_length=24,target_dim=1,feat_dynamic_real_dim=0,
                              past_feat_dynamic_real_dim=0,context_length=96,module=m)
        state=load_file(a.adapter,device='cpu')
        def func(x,y):
            v=model(past_target=x.unsqueeze(-1),past_observed_target=torch.ones_like(x.unsqueeze(-1),dtype=torch.bool),
                past_is_pad=torch.zeros_like(x,dtype=torch.bool))
            loss=None
            if y is not None:
                err=y[:,None,:]-v
                tau=v.new_tensor(model.module.quantile_levels)[None,:,None]
                sc=torch.sqrt(x.var(1,unbiased=True)+model.module.scaler.minimum_scale)
                loss=(torch.maximum(tau*err,(tau-1.)*err)/sc[:,None,None]).mean()
            return v[:,4],loss
    else:
        from peft import get_peft_model,LoraConfig
        state=torch.load(a.adapter,map_location='cpu',weights_only=True)
        if a.method=='Chronos-2':
            from chronos import Chronos2Pipeline
            pipe=Chronos2Pipeline.from_pretrained(str(a.base),torch_dtype=torch.float32,local_files_only=True)
            model=get_peft_model(pipe.model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,
                target_modules=['self_attention.q','self_attention.v','self_attention.k','self_attention.o','output_patch_embedding.output_layer']))
            pipe.model=model
            def func(x,y):
                patch=model.chronos_config.output_patch_size
                n=math.ceil(24/patch)
                q=model(context=x,context_mask=torch.ones_like(x,dtype=torch.bool),
                        group_ids=torch.arange(len(x)),num_output_patches=n,future_target=y)
                return q.quantile_preds[:,pipe.quantiles.index(.5),:24],(None if y is None else q.loss*(n*patch/24))
        else:
            from transformers import TimesFm2_5ModelForPrediction
            m=TimesFm2_5ModelForPrediction.from_pretrained(str(a.base),torch_dtype=torch.float32,local_files_only=True)
            model=get_peft_model(m,LoraConfig(r=4,lora_alpha=8,lora_dropout=.05,target_modules='all-linear'))
            def func(x,y):
                q=model(past_values=list(x),future_values=y,forecast_context_len=96,truncate_negative=False,force_flip_invariance=False)
                return q.mean_predictions[:,:24],q.loss
    model.cpu()
    params={k:v for k,v in model.named_parameters() if v.requires_grad}
    assert set(params)==set(state) and sum(w.numel()for w in params.values())==PARAMS[a.method]
    return model,func,params,state

def job(a,m,func,params,initial,task,seed):
    path=a.out/a.method/task.replace('/','__')/f's{seed}'
    path.mkdir(parents=True,exist_ok=True)
    if (path/'summary.json').exists():
        assert json.loads((path/'summary.json').read_text())['source_sha256']==sha(a.adapter)
        return
    train.seed_all(seed)
    t0=time.monotonic()
    fit,val,test=task_data(a.data,task,a.input)
    def restore(s):
        with torch.no_grad():
            for k,v in params.items():v.copy_(s[k]);v.grad=None
    restore(initial)
    rate=RATES[a.method]
    opt=torch.optim.AdamW(list(params.values()),lr=rate,weight_decay=.01)
    @torch.no_grad()
    def predict(x):
        m.eval()
        p=np.concatenate([func(torch.tensor(x[j:j+BATCH],dtype=torch.float32),None)[0].double().numpy() for j in range(0,len(x),BATCH)])
        assert p.shape==(len(x),24)and np.isfinite(p).all()
        return p
    best=float('inf')
    saved=None
    at=0;traces=[];vals=[];count=0
    orders=schedule(seed)
    for ep in range(EPOCHS+1):
        losses=[]
        if ep:
            m.train()
            for batch in orders[ep-1].reshape(-1,BATCH):
                opt.zero_grad(set_to_none=True)
                count+=1
                fac=count/WARM if count<=WARM else .5*(1+math.cos(math.pi*(count-WARM)/(STEPS-WARM)))
                opt.param_groups[0]['lr']=rate*max(.05,fac)
                x=torch.tensor(fit['x'][batch],dtype=torch.float32)
                y=torch.tensor(fit['y'][batch],dtype=torch.float32)
                loss=func(x,y)[1]
                assert torch.isfinite(loss)
                loss.backward()
                norm=nn.utils.clip_grad_norm_(list(params.values()),1.)
                assert torch.isfinite(norm)
                opt.step()
                losses.append(float(loss.detach()))
        q=predict(val['x']);vals.append(q)
        value=score(q,val)
        traces.append(dict(epoch=ep,step=count,val_mase=value,training_loss=float(np.mean(losses))if losses else None))
        if value<best:
            saved={k:v.detach().clone()for k,v in params.items()}
            best=value;at=ep
        print(a.method,task,seed,'epoch',ep,round(value,6),'sec',round(time.monotonic()-t0,1),flush=True)
    restore(saved)
    assert count==STEPS
    torch.save(saved,path/'chosen.pt')
    np.savez_compressed(path/'prediction.npz',w=test['w'],p=predict(test['x']),validation=vals,vid=val['w'])
    save_report(path,a.adapter,task,seed,a.method,fit,val,test,t0,traces,at,sha(path/'chosen.pt'),PARAMS[a.method],
                dict(rates=[rate],torch=str(torch.__version__)))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method',choices=tuple(RATES),required=True)
    for f in ('base','adapter','data','input','out'):ap.add_argument('--'+f,type=Path,required=True)
    ap.add_argument('--seeds',type=int,nargs='+',default=[11,29,47])
    ap.add_argument('--threads',type=int,default=4)
    a=ap.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    train.seed_all(11)
    meta=json.loads((a.data/'external_prefix/attributes.json').read_text())
    trip=load(a)
    for seed in a.seeds:
        for task in sorted({v['task']for v in meta.values()}):
            job(a,*trip,task,seed)
            gc.collect()
    print('Finished',flush=True)
