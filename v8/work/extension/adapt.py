"""Equal-example target updates from the shared TSF or compact initialization.

No external test labels are accepted. Fit on predefined earlier support, select within
the later calibration block, then forecast all test histories of that task once.
"""
from pathlib import Path
import argparse, numpy as np, json, sys, time, hashlib, math, gc, os
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'tsfoundation_v25'))
from forecast import Forecaster,train
BATCH=16
EPOCHS=4
COUNT=512
STEPS=COUNT//BATCH*EPOCHS
WARM=int(.08*STEPS)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def split(path,k,cols):
    with np.load(path,allow_pickle=False)as a:
        m=a['task']==k
        return {col:a[col][m]for col in cols}
def ids(t):
    return hashlib.sha256(('\n'.join(t)+'\n').encode()).hexdigest()
def schedule(seed):
    rng=np.random.default_rng(seed)
    return [rng.permutation(COUNT)for _ in range(EPOCHS)]
def score(p,assess):
    assert np.isfinite(p).all()and p.shape==assess['y'].shape
    loss=np.abs(p.astype(float)-assess['y']).mean(1)/assess['sm']
    return float(np.mean([loss[assess['sid']==s].mean()for s in sorted(set(assess['sid']))]))
def task_data(root,key,history):
    fitfile=root/'support'/(key.replace('/','__')+'.npz')
    with np.load(fitfile,allow_pickle=False)as a:f={k:a[k]for k in a.files}
    val=split(root/'external_prefix/validation.npz',key,('w','sid','d','sm','origin','x','y'))
    test=split(history,key,('w','sid','d','x'))
    assert len(set(f['w']))==COUNT and len(val['w']) and len(test['w'])
    for sid in set(val['sid'])&set(f['sid']):
        assert f['origin'][f['sid']==sid].max()+24<=val['origin'][val['sid']==sid].min()
    assert not (set(f['w']) | set(val['w']))&set(test['w'])
    return f,val,test
def save_report(path,source,task,seed,method,fit,val,test,t0,traces,epoch,model_hash,params,extra):
    log=dict(task=task,seed=seed,method=method,source_sha256=sha(source),support=ids(fit['w']),
             calibration=ids(val['w']),future=ids(test['w']),order=hashlib.sha256(np.stack(schedule(seed)).astype('<i8').tobytes()).hexdigest(),
             train=len(fit['w']),validation=len(val['w']),test=len(test['w']),batch=BATCH,steps=STEPS,
             selected_epoch=epoch,selected_sha256=model_hash,trainable=params,trace=traces,sec=time.monotonic()-t0,**extra)
    assert epoch==int(np.argmin([q['val_mase']for q in traces]))
    (path/'summary.json').write_text(json.dumps(log,indent=2,allow_nan=False)+'\n')
    print(method,task,seed,'chosen',epoch,'pre',round(traces[0]['val_mase'],4),'selected',round(traces[epoch]['val_mase'],4),
          'sec',round(log['sec'],2),flush=True)

def run_job(a,m,ckpt,seed,task,meta):
    method='TSF'if a.arch=='llama'else 'Small'
    path=a.out/method/task.replace('/','__')/f's{seed}'
    path.mkdir(parents=True,exist_ok=True)
    if (path/'summary.json').exists():
        r=json.loads((path/'summary.json').read_text())
        assert r['source_sha256']==sha(ckpt)and (path/'prediction.npz').is_file()
        return
    t0=time.monotonic()
    train.seed_all(seed)
    fit,val,test=task_data(a.data,task,a.input)
    m.load(ckpt)
    buf={k:m.prepare(v['x'],v['sid'],v['d'],meta)for k,v in [('fit',fit),('val',val),('test',test)]}
    net=m.model
    named_lora=[(n,p)for n,p in net.named_parameters()if p.requires_grad and 'backbone.'in n]
    named_head=[(n,p)for n,p in net.named_parameters()if p.requires_grad and 'backbone.'not in n]
    size=sum(p.numel()for n,p in named_lora+named_head)
    rates=(.0002,.00002)if named_lora else (.0003,)
    params=[dict(params=[p for n,p in items],lr=rate,weight_decay=.01) for rate,items in zip(rates,(named_head,named_lora))]
    opt=torch.optim.AdamW(params)
    feat,(pi,pm,px)=buf['fit']
    y=((fit['y']-feat['win_mean'])/feat['scale']).astype('float32')
    best=float('inf');at=0;traces=[];step=0
    target=path/'chosen.pt'
    orders=schedule(seed)
    vals=[]
    for ep in range(EPOCHS+1):
        loss=None
        if ep:
            step,loss=train.train_epoch_anchored(net,opt,named_lora,named_head,m.device,BATCH,feat,y,pi,pm,px,orders[ep-1],
                                                   step,STEPS,WARM,rates)
            assert np.isfinite(loss)
        point=m.predict(buf['val'])[0][:,:,2]
        vals.append(point.copy())
        value=score(point,val)
        traces.append(dict(epoch=ep,step=step,val_mase=value,training_loss=loss))
        if value<best:
            best=value;at=ep
            train.save_trainable_state(net,target)
        print(method,task,seed,'calibration',ep,round(value,6),'time',round(time.monotonic()-t0,1),flush=True)
    assert step==STEPS
    m.load(target)
    out=m.predict(buf['test'])[0][:,:,2]
    assert np.isfinite(out).all()
    np.savez_compressed(path/'prediction.npz',w=test['w'],p=out,validation=vals,vid=val['w'])
    save_report(path,ckpt,task,seed,method,fit,val,test,t0,traces,at,sha(target),size,dict(rates=rates,torch=str(torch.__version__)))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arch',choices=('small','llama'),required=True)
    ap.add_argument('--data',type=Path,required=True,help='Directory with support and external_prefix')
    ap.add_argument('--checkpoint',type=Path,nargs='+',required=True)
    ap.add_argument('--input',type=Path,required=True,help='Original external histories.npz')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    torch.set_num_interop_threads(1)
    train.seed_all(11)
    forecaster=Forecaster(24,a.arch)
    meta=json.loads((a.data/'external_prefix/attributes.json').read_text())
    for ckpt in a.checkpoint:
        seed=int(ckpt.parent.name.split('_s')[-1])
        assert ckpt.parent.name==f'{a.arch}_v25_h24_s{seed}'
        for task in sorted({row['task']for row in meta.values()}):
            run_job(a,forecaster,ckpt,seed,task,meta)
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
