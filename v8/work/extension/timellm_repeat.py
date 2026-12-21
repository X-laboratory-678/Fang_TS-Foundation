"""Repeat the selected Time-LLM configuration with an explicit training budget.

Requires the original author-side implementation with its frozen data, a local
pretrained language-backbone license and the Time-LLM code. This program never requests test outcomes.
For public score replay none of these inputs is required.
"""
import argparse, os, sys, hashlib, json, time, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
def read(p):return json.loads(p.read_text())
def save(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(a):
    h,seed=a.h,a.seed
    root=a.project.resolve()
    camp=root/'experiments/minimal_campaign_20261211'
    sys.path.insert(0,str(camp))
    import timellm_train_v2 as tm
    assert tm.ROOT==root and torch.cuda.device_count()==1
    plan=read(camp/'plan.json')
    assert tm.verify_freeze(root)['cohort_sha256']==plan['cohort_sha256']
    reg=read(camp/'timellm_registration_v2.json')
    assert (reg['effective_batch'],reg['max_updates'],reg['patience'],reg['validate_every'])==(16,5000,8,200)
    chosen=read(a.choice)
    assert chosen['seed']==11 and chosen['horizon']==h and chosen['learning_rate']==.001 and not chosen['test_scored']
    frame=pd.read_parquet(root/'data/processed/cohorts.parquet')
    train=frame[(frame.phase=='sft')&(frame.horizon==h)]
    ids=sum([plan['validation_ids'][str(h)][d] for d in plan['domains']],[])
    sel=frame.set_index('window_id').loc[ids].reset_index()
    assert len(train)=={3:15792,24:15385}[h] and len(ids)=={3:384,24:368}[h]
    assert sel.phase.eq('validation').all() and sel.horizon.eq(h).all()
    store=tm.WindowStore(root)
    rows=sel.to_dict('records')
    dst=a.output;dst.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    model,_=tm.construct(h,seed)
    params={n:p for n,p in model.named_parameters()if p.requires_grad}
    total=sum(p.numel()for p in params.values())
    assert total=={3:140885995,24:140918272}[h]
    optim=torch.optim.AdamW(params.values(),lr=chosen['learning_rate'],weight_decay=.01)
    sample=tm.balanced_sampler(train,random.Random(seed))
    seen=set();trace=[];best=float('inf');stale=0; best_step=None
    dest=dst/'selected_trainable.pt'
    if a.limit % reg['validate_every'] or not 0 < a.limit <= reg['max_updates']:
        raise ValueError('Use a positive multiple of 200 through 5000.')
    for step in range(1,a.limit+1):
        optim.zero_grad(set_to_none=True);model.train();losses=[]
        for _ in range(reg['effective_batch']):
            row=next(sample);x,values=tm.batch(store,[row]);_,y,meta=values[0]
            pred=tm.predict(model,x,meta)
            loss=((pred-torch.tensor(y,device='cuda',dtype=torch.float32))/meta['sft_std']).square().mean()
            assert torch.isfinite(loss)
            (loss/reg['effective_batch']).backward()
            losses.append(float(loss.detach()));seen.add(row['window_id'])
        norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
        assert torch.isfinite(norm)
        optim.step()
        if step==1 or step%20==0:
            progress=dict(h=h,seed=seed,step=step,training_loss=np.mean(losses),
                          seconds=time.monotonic()-start,seen=len(seen),best_step=best_step)
            save(dst/'progress.json',progress)
            print(step,round(float(np.mean(losses)),6),len(seen),'elapsed',round(time.monotonic()-start,1),flush=True)
        if step%reg['validate_every']:continue
        key=tm.validation(model,store,rows,dst/f'validation_step{step}')['equal_domain_normalized_mae']
        assert np.isfinite(key)
        trace.append(dict(step=step,score=key))
        if key<best:
            best=key;stale=0;best_step=step
            torch.save({n:v.detach().cpu()for n,v in model.state_dict().items()if n in params},dst/'next.pt')
            (dst/'next.pt').replace(dest)
        else:stale+=1
        save(dst/'validation.json',trace)
        print('validation',step,key,'best',best_step,'stale',stale,flush=True)
        if stale>=reg['patience']:break
    assert best_step==min(trace,key=lambda x:x['score'])['step']
    rec=dict(name='Time-LLM',seed=seed,h=h,steps=best_step,executed=step,sha=sha(dest),n=len(ids),
             trainable=total,training_origins=len(train),cfg=dict(learning_rate=chosen['learning_rate']),
             train_sha=sha(Path(__file__)),selection=sha(a.choice),implementation=sha(Path(tm.__file__)),
             trace=trace,sec=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),
             test_scored=False,torch=str(torch.__version__))
    save(dst/'fit.json',rec)
    print('Complete',seed,h,best_step,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['project','output','choice']:parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--h',type=int,choices=(3,24),required=True)
    parser.add_argument('--seed',type=int,choices=(29,47),required=True)
    parser.add_argument('--limit',type=int,default=2200,help='Retained budget for the two additional runs per horizon')
    run(parser.parse_args())
