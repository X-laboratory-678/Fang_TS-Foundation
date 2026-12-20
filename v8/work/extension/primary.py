"""Data adapters and model selection for the optional point-forecast experiment.

Run fit on validation only. Predict accepts histories, same-origin base predictions
and trained auxiliaries. It never loads new outcomes. See ASSESSMENT.md for the cache layout.
"""
from pathlib import Path
import numpy as np
import json,hashlib,sys,zipfile,io,argparse
HERE=Path(__file__).resolve().parent
WORK=HERE.parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(WORK))
from protocol import DOMS, SEEDS
import readout
PEERS=('Chronos-2','Moirai-2','TimesFM-2.5','Time-LLM','LightGBM','LSTM','Transformer','Ridge','DLinear','PatchTST')
FOUNDATION=PEERS[:3]
PANEL=PEERS+('Small','Persistence','Seasonal')
TIERS=('limited','extended')
TAGS={'limited':'Capped','extended':'Expanded'}
ARCHIVE=next((d/'evidence' for d in WORK.parents if (d/'evidence/direct_predictions_evidence.zip').is_file()),None)
def aligned(p,keys,w):
    with np.load(p,allow_pickle=False) as z:
        ids=z['w']if 'w' in z.files else z['ids']
        if not np.array_equal(ids,w):raise ValueError(f'Wrong origin order for {p}')
        r=[z[k]for k in keys]
        if not all(np.isfinite(a).all()for a in r):raise ValueError(f'Invalid value in {p}')
        return r
def join(pairs):
    return np.mean(pairs,0,dtype=np.float64)
def read(p):return json.loads(p.read_text())
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
def load(p,keys):
    with np.load(p,allow_pickle=False)as z:
        return {k:z[k] for k in keys}
def arrays(items):
    return {k:np.concatenate([i[k]for i in items])for k in items[0]}
def signature(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def original(h,targets=False):
    obs=[]
    with zipfile.ZipFile(ARCHIVE/'direct_predictions_evidence.zip')as z:
        scales=json.loads(z.read('causal_scales.json'))['scales']
        for d in DOMS:
            with np.load(io.BytesIO(z.read(f'joined/{d}_h{h}.npz')),allow_pickle=False)as m:
                v=dict(x=m['history'],sid=m['series'],w=m['ids'],unit=m['unit'],
                       d=np.full(len(m['ids']),d),sm=np.array([scales[k]['sm']for k in m['series']]))
                if targets:v['y']=m['truth']
                v.update({k:m[k].astype(float)for k in PEERS})
                obs.append(v)
    a=arrays(obs)
    base={k:a.pop(k)for k in PEERS}
    for name,arch in [('TSF','llama'),('Small','small')]:
        net=[WORK/'inputs/predictions'/f'{arch}_v25_h{h}_s{seed}'/'test_stage1.npz'for seed in SEEDS]
        base[name]=join([aligned(p,['y_q'],a['w'])[0][:,:,2]for p in net])
    return a,base

def simple(a,base,h,period=None):
    x=a['x']
    base['Persistence']=np.broadcast_to(x[:,-1:],(len(x),h))
    if period is None:period=np.array([readout.PERIODS[d]for d in a['d']])
    base['Seasonal']=np.stack([r[-p:][np.arange(h)%p]for r,p in zip(x,period)])

def cached(a,h,base,peers,names):
    m={k:aligned(peers/f'{k}_h{h}.npz',['pred'],a['w'])[0].astype(float)for k in names}
    for name,arch in [('TSF','llama'),('Small','small')]:
        m[name]=join([aligned(base/f'{arch}_v25_h{h}_s{s}.npz',['y_q'],a['w'])[0][:,:,2] for s in SEEDS])
    return m

def early(r,phase,h):
    a=load(r.early/f'{phase}_h{h}.npz',('x','y','sid','d','w'))
    with zipfile.ZipFile(ARCHIVE/'direct_predictions_evidence.zip')as z:
        scales=json.loads(z.read('causal_scales.json'))['scales']
    a['sm']=np.array([scales[k]['sm']for k in a['sid']])
    base=cached(a,h,r.cache/'base'/phase,r.peers/'validation',FOUNDATION if phase=='validation'else ())
    simple(a,base,h)
    aux={}
    for style in ('conv','dense','delta'):
        aux[style]=join([aligned(r.runs/'local'/f'{style}_h{h}_s{seed}'/f'{phase}.npz',['p'],a['w'])[0]for seed in SEEDS])
    for kind in ('tree_level','tree_deviation'):
        aux[kind]=aligned(r.cache/kind/f'{phase}_h{h}.npz',[kind],a['w'])[0]
    aux['temporal']=join([aligned(r.runs/'temporal'/f'{style}_s{seed}'/f'{phase}_h{h}.npz',['p'],a['w'])[0]
                          for style in ('joint','convolution','mixer')for seed in SEEDS])
    st=np.zeros_like(a['y'])
    for d in ('environment','industrial'):
        m=a['d']==d
        st[m]=np.column_stack([aligned(r.runs/'state'/d/f'{phase}_h{h}_{j:02d}.npz',['p'],a['w'][m])[0]for j in range(h)])
    aux['state']=st
    return a,base,aux

def fit(r):
    if r.out.exists():raise FileExistsError(r.out)
    r.out.mkdir(parents=True)
    settings={}; log={}
    for h in (3,24):
        a,models,aux=early(r,'validation',h)
        for tier in TIERS:
            for name in readout.MODELS:
                token=f'h{h}|{tier}|{name}'
                trace={}
                settings[token],rec=readout.fit(a['x'],a['d'],a['sid'],a['y'],a['sm'],models[name],aux,tier=tier,trace=trace)
                if name=='TSF':
                    print(token, {i['domain']:i['weights']for i in rec},flush=True)
                for d,v in trace.items():
                    log[token+'|'+d]=v['loss']
    np.savez_compressed(r.out/'validation_loss.npz',**log)
    write(r.out/'weights.json',settings)
    check_fit(r.out)

def check_fit(path):
    parameters=read(path/'weights.json')
    table=[]
    with np.load(path/'validation_loss.npz',allow_pickle=False)as f:
        assert len(f.files)==2*2*len(readout.MODELS)*len(DOMS)
        for key in f.files:
            h,tier,name,d=key.split('|')
            cand=readout.grid(d,tier)
            loss=f[key]
            assert len(loss)==len(cand)and np.isfinite(loss).all()and loss.min()>=0
            score=loss+.01*loss[0]*(1-cand[:,0])**2
            idx=int(score.argmin())
            weights=parameters[f'{h}|{tier}|{name}'][d]
            assert np.array_equal(cand[idx],weights)
            table.append(dict(h=int(h[1:]),tier=tier,base_model=name,d=d,trials=len(cand),choice=idx,
                    before=loss[0],after=loss[idx],**dict(zip(readout.BASIS,weights))))
    return table

def histories(r,group,h):
    if group=='original':
        return original(h)
    f=r.extra/f'h{h}'
    a=load(f/'histories.npz',('x','w','sid','d'))
    metadata=read(r.extra/'attributes.json')
    a['sm']=np.array([metadata[k]['scale']for k in a['sid']])
    a['unit']=np.array([metadata[k]['units']for k in a['sid']])
    return a,cached(a,h,r.cache/'base/reserve',r.peers/f'h{h}',PEERS)

def infer(r,mode):
    if mode=='torch':
        import torch,local,temporal
        torch.set_num_interop_threads(1)
    elif mode=='tree':
        import state,transitions
        from dense_data import code
    for group in ('original','additional'):
        for h in (3,24):
            a,_=histories(r,group,h);x,d,sid=a['x'],a['d'],a['sid']
            item={}
            if mode=='torch':
                for style in ('conv','dense','delta'):
                    item[style]=local.apply([r.runs/'local'/f'{style}_h{h}_s{s}'for s in SEEDS],x,d,h)
                item['temporal']=temporal.apply([r.runs/'temporal'/f'{st}_s{s}'for st in ('joint','convolution','mixer')for s in SEEDS],x,d,sid,h)
            else:
                item=transitions.predict(x,d,h,r.runs/'trees'/f'h{h}')
                state_pred=np.zeros((len(x),h))
                for dom in state.SCOPE:
                    ii=d==dom
                    if ii.any():
                        tags=np.array([code(dom,k)for k in sid[ii]])
                        state_pred[ii]=state.apply(r.runs/'state',x[ii],tags,dom,h)
                item['state']=state_pred
            r.aux.mkdir(parents=True,exist_ok=True)
            dest=r.aux/f'{group}_{mode}_h{h}.npz'
            if dest.exists():raise FileExistsError(dest)
            np.savez_compressed(dest,w=a['w'],**item)
            print('Completed',group,h,mode,len(x),flush=True)

def forecast(r):
    check_fit(r.fit)
    settings=read(r.fit/'weights.json')
    r.out.mkdir(exist_ok=False,parents=True)
    for group in ('original','additional'):
        for h in (3,24):
            a,base=histories(r,group,h)
            simple(a,base,h)
            aux={}
            for mode,keys in [('torch',['conv','dense','delta','temporal']),('tree',['tree_level','tree_deviation','state'])]:
                aux.update(dict(zip(keys,aligned(r.aux/f'{group}_{mode}_h{h}.npz',keys,a['w']))))
            full=dict(base)
            full['Context only']=.5*(aux['dense']+aux['conv'])
            full['Temporal only']=aux['temporal']
            # A standalone control using the two state estimates where available.
            full['Local only']=np.where(np.isin(a['d'],['environment','industrial'])[:,None],aux['state'],aux['temporal'])
            for tier in TIERS:
                for name in readout.MODELS:
                    theta=settings[f'h{h}|{tier}|{name}']
                    full[name+' '+TAGS[tier]]=readout.forecast(a['x'],a['d'],h,base[name],aux,theta)
            assert all(f.shape==(len(a['w']),h)and np.isfinite(f).all()for f in full.values())
            np.savez_compressed(r.out/f'{group}_h{h}.npz',**{k:a[k]for k in ('w','sid','d','sm','unit')},**full)
            print('Forecasts',group,h,len(full),len(a['w']))

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['fit','torch','tree','forecast'])
    for k in ('early','extra','runs','cache','peers','aux','out','fit'):
        p.add_argument('--'+k,type=Path,help=f'See ASSESSMENT.md for the {k} directory layout.')
    return p

if __name__=='__main__':
    r=parser().parse_args()
    if r.mode=='fit':fit(r)
    elif r.mode=='forecast':forecast(r)
    else:infer(r,r.mode)
