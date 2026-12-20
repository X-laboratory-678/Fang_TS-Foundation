"""Frozen 48-hour forecasts using a 24-hour model twice, or a native 48-hour model.

Use the model's own 24 forecasts to form the history for day two. No data from
the test outcome archive enter this module. The individual starting checkpoints,
training orders and selected checkpoints are kept separate across methods.
"""
from pathlib import Path
import argparse
import hashlib
import gc
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from adapt import Forecaster, BATCH, sha, train

DEDICATED=('Chronos-2','Moirai-2','TimesFM-2.5')


def read(p):
    return json.loads(p.read_text())


def npz(f):
    with np.load(f,allow_pickle=False)as z:
        return {k:z[k]for k in z.files}


def taskrows(data,task):
    ix=data['task']==task
    return {k:data[k][ix]for k in ('x','w','d','sid')}


def updater(a,meta):
    if a.method in ('TSF','Small'):
        model=Forecaster(24,'llama'if a.method=='TSF'else 'small')
        def set_state(p):
            model.load(p)
        def pred(v):
            pack=model.prepare(v['x'],v['sid'],v['d'],meta)
            return model.predict(pack)[0][:,:,2]
        return set_state,pred
    import native_update
    m,func,params,initial=native_update.load(a)
    m.eval()
    @torch.no_grad()
    def restore(p):
        s=initial if p==a.adapter else torch.load(p,map_location='cpu',weights_only=True)
        assert set(params)==set(s)
        for n,v in params.items():v.copy_(s[n])
        m.eval()
    @torch.no_grad()
    def predict(v):
        x=v['x']
        return np.concatenate([func(torch.tensor(x[j:j+BATCH],dtype=torch.float32),None)[0].double().cpu().numpy()
                                for j in range(0,len(x),BATCH)])
    return restore,predict


def native(a):
    """Unmodified 48-step forecast from each pretrained dedicated forecaster."""
    if a.method=='Chronos-2':
        from chronos import Chronos2Pipeline
        pipe=Chronos2Pipeline.from_pretrained(str(a.base),torch_dtype=torch.float32,local_files_only=True)
        pipe.model.cpu().eval()
        def call(x):
            q=pipe.predict(x.unsqueeze(1),prediction_length=48,context_length=96,cross_learning=False,batch_size=32)
            return torch.cat(q,dim=0)[:,pipe.quantiles.index(.5),:]
    elif a.method=='TimesFM-2.5':
        from transformers import TimesFm2_5ModelForPrediction
        model=TimesFm2_5ModelForPrediction.from_pretrained(str(a.base),torch_dtype=torch.float32,local_files_only=True)
        model.cpu().eval()
        def call(x):
            return model(past_values=list(x),forecast_context_len=96).mean_predictions[:,:48]
    elif a.method=='Moirai-2':
        from uni2ts.model.moirai2 import Moirai2Forecast,Moirai2Module
        from safetensors.torch import load_file
        module=Moirai2Module(**read(a.base/'config.json'))
        module.load_state_dict(load_file(a.base/'model.safetensors',device='cpu'),strict=True)
        model=Moirai2Forecast(prediction_length=48,target_dim=1,feat_dynamic_real_dim=0,
                              past_feat_dynamic_real_dim=0,context_length=96,module=module)
        model.cpu().eval()
        median=list(module.quantile_levels).index(.5)
        def call(x):
            task=x.unsqueeze(-1)
            return model(past_target=task,past_observed_target=torch.ones_like(task,dtype=torch.bool),
                         past_is_pad=torch.zeros_like(x,dtype=torch.bool))[:,median,:]
    else:
        raise ValueError(a.method)
    @torch.no_grad()
    def predict(v):
        x=v['x']
        return np.concatenate([call(torch.tensor(x[i:i+32],dtype=torch.float32)).double().cpu().numpy()
                               for i in range(0,len(x),32)])
    return predict


def day2(pred,sequence,day1):
    assert day1.shape==(len(sequence['x']),24) and np.isfinite(day1).all()
    rolled=np.column_stack([sequence['x'][:,24:],day1])
    assert rolled.shape==sequence['x'].shape and np.array_equal(rolled[:,-24:],day1)
    return pred({**sequence,'x':rolled})


def block(a,method,path,task,forecast,source,root,calibration):
    folder=path/task.replace('/','__')
    folder.mkdir(parents=True,exist_ok=True)
    out=folder/f'{method}.npz'
    meta=out.with_suffix('.json')
    if meta.exists():
        locked=read(meta)
        assert locked['points']==sha(out)and locked['source']==source and locked['task']==task
        return
    t0=time.monotonic()
    g=taskrows(root,task)
    data=dict(w=g['w'])
    if method=='Native':
        data['p']=forecast(g)
    elif method=='Shared':
        first=forecast(g)
        data['p']=np.column_stack([first,day2(forecast,g,first)])
    else:
        assert method=='Adapted'
        v=taskrows(calibration,task)
        md=a.fit/a.method/task.replace('/','__')/f's{a.seed}'
        rec=read(md/'summary.json')
        assert rec['source_sha256']==sha(a.adapter) and rec['selected_sha256']==source
        saved=npz(md/'prediction.npz')
        np.testing.assert_array_equal(saved['w'],g['w'])
        np.testing.assert_array_equal(saved['vid'],v['w'])
        first=saved['p']
        data['p']=np.column_stack([first,day2(forecast,g,first)])
        vf=saved['validation'][rec['selected_epoch']]
        data['v']=np.column_stack([vf,day2(forecast,v,vf)])
        data['vid']=v['w']
    for k,idkey in [('p','w'),('v','vid')]:
        if k not in data:continue
        p=data[k]
        assert p.shape==(len(data[idkey]),48)and np.isfinite(p).all()
    sec=time.monotonic()-t0
    np.savez_compressed(out,**data)
    meta.write_text(json.dumps(dict(method=a.method,mode=method,task=task,n=len(g['w']),seed=a.seed,
                                   points=sha(out),source=source,seconds=sec,torch=str(torch.__version__)),indent=2)+'\n')
    print(a.method,a.seed,task,method,len(g['w']),round(sec,2),flush=True)


def main(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    train.seed_all(a.seed or 11)
    root=npz(a.data/'histories.npz')
    assert set(root)=={'task','sid','d','origin','w','x'} and len(set(root['w']))==len(root['w'])
    tasks=sorted(set(root['task']))
    if a.mode=='Native':
        assert a.seed is None and a.method in DEDICATED
        path=a.out/a.method/'pretrained'
        pred=native(a)
        source=hashlib.sha256((''.join(sha(x)for x in sorted(a.base.glob('*.safetensors')))+sha(a.base/'config.json')).encode()).hexdigest()
        for t in tasks:block(a,'Native',path,t,pred,source,root,None)
        return
    assert a.seed in (11,29,47) and a.adapter is not None
    path=a.out/a.method/f's{a.seed}'
    prep=a.data/'external_prefix'
    meta=read(prep/'attributes.json')
    restore,pred=updater(a,meta)
    if a.mode in ('Shared','Both'):
        restore(a.adapter)
        source=sha(a.adapter)
        for t in tasks:block(a,'Shared',path,t,pred,source,root,None)
    if a.mode in ('Adapted','Both'):
        cal=npz(prep/'validation.npz')
        for t in tasks:
            ckpt=a.fit/a.method/t.replace('/','__')/f's{a.seed}'/'chosen.pt'
            restore(ckpt)
            block(a,'Adapted',path,t,pred,sha(ckpt),root,cal)
            gc.collect()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--method',choices=('TSF','Small')+DEDICATED,required=True)
    cli.add_argument('--threads',type=int,default=5)
    cli.add_argument('--mode',choices=('Native','Shared','Adapted','Both'),required=True)
    cli.add_argument('--seed',type=int,choices=(11,29,47))
    for k in ('data','out','fit','adapter','base'):cli.add_argument('--'+k,type=Path,required=k in ('data','out'))
    main(cli.parse_args())
    print('Finished',flush=True)
