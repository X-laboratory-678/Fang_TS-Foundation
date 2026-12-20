"""Out-of-domain point forecasts under distinct information budgets.

The transformation rule observes only 96 measurements and no held-out continuation.
The separate calibrated readout uses an auxiliary trained on earlier target histories,
and is evaluated only on the seven original tasks.
"""
import numpy as np
from pathlib import Path
import sys, json, itertools, argparse, io,zipfile
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from history_views import VIEWS, CUTS, context
from primary import ARCHIVE, aligned, cached, PEERS, FOUNDATION, WORK, SEEDS, load, read, write, simple, join
from readout import origin_weights
BASES=('TSF','Small',*FOUNDATION)
BRANCHES=('base','local','last','phase','median','drift')
def alignment(v,w):
    k='w'if 'w'in v else ('ids'if 'ids'in v else 'window_id')
    x='pred'if 'pred'in v else 'preds'
    assert len(set(v[k]))==len(w)and set(v[k])==set(w)
    index={z:i for i,z in enumerate(v[k])}
    return np.ascontiguousarray(v[x][[index[z]for z in w]],dtype='float64')
def original(a):
    base={}
    for name,arch in [('TSF','llama'),('Small','small')]:
        v=[]
        for s in SEEDS:
            file=WORK/'inputs/predictions'/f'{arch}_v25_h24_s{s}'/'gift_stage1.npz'
            with np.load(file,allow_pickle=False)as f:v.append(alignment(f,a['w']))
        base[name]=join(v)
    with zipfile.ZipFile(ARCHIVE/'benchmark_controls_evidence.zip') as z:
        for k in PEERS:
            cat=k if k in FOUNDATION+('Time-LLM',) else ('classic'if k in ('LightGBM','Ridge')else 'neural')
            with np.load(io.BytesIO(z.read(f'wave2/gift_eval/peer_models/{cat}/h24/{k}_h24.npz')),allow_pickle=False)as f:
                base[k]=alignment(f,a['w'])
    return base
def trajectory(root,k,cut,w):
    if k in FOUNDATION:
        paths=[root/k]
    else:
        arch={'TSF':'llama','Small':'small'}[k]
        paths=[root/f'{arch}_v25_h24_s{seed}' for seed in SEEDS]
    return np.stack([join([aligned(f/f'{cut}_{v}.npz',['p'],w)[0]for f in paths])for v in VIEWS],axis=2)
def anchors(x,period):
    n=len(x)
    lag=np.stack([a[-p:][np.arange(24)%p]for a,p in zip(x,period)])
    med=np.empty_like(lag)
    for p in set(period):
        ii=period==p
        m=x[ii,-p*(96//p):].reshape(-1,96//p,p)
        med[ii]=np.median(m,axis=1)[:,np.arange(24)%p]
    last=np.broadcast_to(x[:,-1:],(n,24))
    inc=np.diff(x,axis=1)
    countlike=((inc>=0).mean(1)>=.97)&(x[:,-1]>x[:,0])&(x.min(1)>=0)
    # A short, damped extrapolation of recent changes. It is not allowed to extrapolate
    # a long run of zeros from a positive slope earlier in the history.
    change=np.median(np.diff(x[:,-24:].reshape(-1,4,6).mean(2),axis=1),axis=1)/6.
    drift=x[:,-1:]+change[:,None]*np.cumsum(.93**np.arange(24))[None,:]
    dr=.65*np.maximum(inc[:,-7:],0).mean(1)+.35*np.maximum(inc[:,-21:],0).mean(1)
    drift[countlike]=(last+dr[:,None]*np.cumsum(.975**np.arange(24))[None,:])[countlike]
    return np.stack((last,lag,med,drift),2),countlike
def history_only(a,period,path,k):
    x=a['x']
    # Prequential comparisons on three prefixes, with a common 24-step loss.
    loss=[]
    for cut in CUTS:
        past=context(x,cut)
        net=trajectory(path,k,cut,a['w'])
        candidates,cumulative=anchors(past,period)
        bank=np.concatenate([net,candidates],axis=2)
        if cut==96:break
        error=np.abs(bank-x[:,cut:cut+24,None]).mean(1)
        ref=np.maximum(np.median(error,axis=1),1e-12)
        loss.append(np.minimum(error/ref[:,None],4.))
    mean=(loss[0]+loss[1]+2*loss[2])*.25
    # Priors for level, root, log, increment, detrend, and de-seasonalized input.
    initial=np.tile(np.array([.45,.10,.09,.08,.08,.20]),(len(x),1))
    initial[period==96,5]=.02
    initial[cumulative]=np.array([.30,.06,.05,.36,.19,.04])
    def blend(weights,loss):
        raw=weights*np.exp(-3*loss)
        return raw/raw.sum(1,keepdims=True)
    alpha=blend(initial,mean[:,:6])
    beta=blend(np.array([.25,.16,.39,.20]),mean[:,6:])
    beta[cumulative]=np.array([.15,0.,0.,.85])
    nerr=(alpha*mean[:,:6]).sum(1)
    aerr=(beta*mean[:,6:]).sum(1)
    mass=np.clip(.18+.28*(nerr-aerr),.08,.35)
    mass[cumulative]=.35
    # Cap inversion outliers using the observed range. Collapse a constant input to its level.
    span=np.ptp(x,axis=1)[:,None,None]
    safe=np.clip(net,x.min(1)[:,None,None]-1.5*span,x.max(1)[:,None,None]+1.5*span)
    full=(1-mass[:,None])*(alpha[:,None,:]*safe).sum(2)+mass[:,None]*(beta[:,None,:]*candidates).sum(2)
    nn=x.min(1)>=0
    full[nn]=np.maximum(0,full[nn])
    flat=np.ptp(x,axis=1)==0
    full[flat]=x[flat,-1:]
    assert np.isfinite(full).all()
    return full,dict(net=alpha,empirical=beta,mass=mass,flat=flat,cumulative=cumulative,pseudo=mean)
def valid_data(r):
    a=load(r.runs/'external_prefix/validation.npz',('x','d','sid','w','sm','task','y'))
    meta=read(r.runs/'external_prefix/attributes.json')
    per=np.array([meta[s]['period']for s in a['sid']])
    models={k:aligned(r.cache/f'prefix_peers/{k}_h24.npz',['pred'],a['w'])[0] for k in FOUNDATION}
    for name,arch in [('TSF','llama'),('Small','small')]:
        models[name]=aligned(r.cache/f'prefix_{arch}/prediction.npz',['y_q'],a['w'])[0][:,:,2]
    aux=np.full_like(a['y'],np.nan)
    for task in sorted(set(a['task'])):
        sel=a['task']==task
        base=r.runs/'transfer'/task.replace('/','__')
        aux[sel]=join([aligned(base/f's{s}/validation.npz',['p'],a['w'][sel])[0] for s in SEEDS])
    assert np.isfinite(aux).all()
    return a,per,models,aux
def grid():
    out=[]
    for part in range(5):
        for subset in itertools.combinations_with_replacement(range(1,len(BRANCHES)),part):
            if len(set(subset))>2:continue
            weights=np.bincount(subset,minlength=len(BRANCHES)).astype(float)/8.
            weights[0]=1-weights.sum()
            out.append(weights)
    return np.stack(out)
def branch(x,period,model,aux):
    local=anchors(x,period)[0]
    bank=np.concatenate([model[:,:,None],aux[:,:,None],local],axis=2)
    assert bank.shape==(len(x),24,len(BRANCHES)) and np.isfinite(bank).all()
    return bank
def fit(r):
    a,per,models,aux=valid_data(r)
    opt=grid()
    params={};traces={}
    for name,v in models.items():
        bank=branch(a['x'],per,v,aux)
        for t in sorted(set(a['task'])):
            ii=a['task']==t
            scale=origin_weights(a['sid'][ii],a['sm'][ii])
            preds=bank[ii]@opt.T
            loss=(np.abs(preds-a['y'][ii,:,None]).mean(1)*scale[:,None]).sum(0)
            func=loss+.01*loss[0]*(1-opt[:,0])**2
            key=name+'|'+t
            traces[key]=loss
            params[key]=opt[int(func.argmin())].tolist()
    return params,traces
def run(r):
    r.out.mkdir(exist_ok=False,parents=True)
    params,traces=fit(r)
    write(r.out/'external_weights.json',params)
    np.savez_compressed(r.out/'external_validation_loss.npz',**traces)
    for label,root in [('external',r.input),('extra',r.extra/'external')]:
        a=load(root/'histories.npz',('x','d','sid','w','task'))
        meta=read(root/'attributes.json')
        per=np.array([meta[k]['period']for k in a['sid']])
        base=original(a)if label=='external'else cached(a,24,r.cache/'base/reserve_external',r.peers/'external',PEERS)
        simple(a,base,24,per)
        paths={}
        for k in BASES:
            q,z=history_only(a,per,r.cache/'coordinates'/label,k)
            base[k+' History']=q
            for key,v in z.items():paths[k+'|'+key]=v
        np.savez_compressed(r.out/(label+'_decisions.npz'),w=a['w'],task=a['task'],**paths)
        if label=='external':
            import torch,transfer
            torch.set_num_interop_threads(1)
            tags=read(r.runs/'external_prefix/channel.json')
            tag=np.array([tags[k]for k in a['sid']])
            local=transfer.apply(r.runs/'transfer',a['x'],a['task'],tag)
            base['Prefix only']=local
            for name in BASES:
                z=branch(a['x'],per,base[name],local)
                w=np.array([params[name+'|'+k]for k in a['task']])
                base[name+' Prefix']=(z*w[:,None,:]).sum(2)
        assert all(v.shape==(len(a['x']),24) and np.isfinite(v).all()for v in base.values())
        np.savez_compressed(r.out/(label+'_fixed.npz'),w=a['w'],task=a['task'],sid=a['sid'],**base)
        print(label,len(a['w']),len(base),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('input','extra','cache','runs','peers','out'):
        p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
