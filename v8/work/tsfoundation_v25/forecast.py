"""Read a Stage-1 checkpoint and forecast from raw 96-point histories, or replay the test cohort.

Use local, trusted checkpoints saved by train_v25.py. The base model is obtained separately.
No evaluation labels are needed for the forward pass.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import train_v25 as train


class Forecaster:
    """One architecture and horizon. Subsequent checkpoints can reuse the initialized model."""

    def __init__(self, horizon, arch='llama', active_basis_k=12, generic=False, device=None):
        if horizon not in (3,24) or active_basis_k not in (6,12):
            raise ValueError('Expected horizon 3 or 24 with six or twelve gates')
        if arch not in ('llama','small'):
            raise ValueError(arch)
        self.horizon = horizon
        self.device = torch.device(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
        self.generic = generic
        self.tokenizer = None
        self.loaded = False
        if arch=='small':
            self.model = train.MatchedTransformerForecasterv25(horizon,active_basis_k=active_basis_k).to(self.device)
        else:
            if self.device.type!='cuda' or not train.LLAMA_DIR.is_dir():
                raise RuntimeError('Choose one CUDA device and set TSF_LLAMA to a local Llama-3-8B-Instruct folder.')
            backbone,self.tokenizer = train.load_llama_4bit(str(train.LLAMA_DIR))
            m = train.SpectralBasisGatedLLMv25(backbone,horizon,active_basis_k=active_basis_k)
            for mod in (m.coarse_proj,m.fine_proj,m.recent_proj,m.stats_proj,m.query_proj,m.soft_norm,m.out_norm,m.head):
                mod.to(device=self.device,dtype=torch.float32)
            m.step_emb.data = m.step_emb.data.to(device=self.device,dtype=torch.float32)
            self.model=m

    def load(self, path):
        self.loaded=False
        train.load_trainable_state(self.model,Path(path))
        self.model.eval()
        self.loaded=True
        return self

    def prepare(self, x, series, domains, meta):
        x=np.asarray(x,dtype='float64')
        if x.ndim!=2 or x.shape[1]!=96 or len(x)==0 or not np.isfinite(x).all():
            raise ValueError('Provide a finite N by 96 history matrix')
        if len(series)!=len(x) or len(domains)!=len(x):
            raise ValueError('Provide one series ID and domain for every row')
        f=train.extract_causal_features_v25(x,self.horizon)
        if self.tokenizer is not None:
            text=train.make_real_prompts(series,domains,f,self.horizon,meta,blank=self.generic)
            tok=train.tokenize_prompts_dedup(text,self.tokenizer)
        else:
            tok=(torch.zeros((1,1),dtype=torch.long),torch.ones((1,1),dtype=torch.long),np.zeros(len(x),dtype=np.int64))
        return f,tok

    def predict(self, prepared, batch_size=64):
        if not self.loaded:
            raise ValueError('Load a Stage-1 checkpoint first')
        if batch_size<1:
            raise ValueError('Use a positive batch size')
        feats,tokens=prepared
        return train.predict_v25(self.model,feats,*tokens,self.device,batch_size=batch_size,return_gates=True)


def benchmark_input(horizon):
    names=('history','series','ids')
    with zipfile.ZipFile(train.REPO/'evidence/direct_predictions_evidence.zip') as z:
        table=[]
        for d in train.DOMAINS:
            import io
            with np.load(io.BytesIO(z.read(f'joined/{d}_h{horizon}.npz')), allow_pickle=False) as a:
                table.append({k:a[k] for k in names})
    x,sid,ids=[np.concatenate([a[k] for a in table]) for k in names]
    d=np.concatenate([np.full(len(a['ids']),domain) for domain,a in zip(train.DOMAINS,table)])
    return x,sid,d,ids


def reference_check(path, ids, yq, gates, domains):
    with np.load(path/'test_stage1.npz',allow_pickle=False) as record:
        if not np.array_equal(record['ids'],ids):
            raise ValueError('Reference window order differs')
        diff=np.abs(yq.astype(float)-record['y_q'])
    weights=json.loads((path/'test_stage1_gates.json').read_text())
    gdiff=max(abs(gates[domains==d,:,k].mean()-weights[d][name]) for d in train.DOMAINS
              for k,name in enumerate(train.BASIS_NAMES_V25))
    return dict(max_abs=float(diff.max()),elements=int(diff.size),changed=int((diff>0).sum()),
                mean_abs=float(diff.mean()),max_abs_mean_gate=float(gdiff))


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon',type=int,choices=(3,24),required=True)
    parser.add_argument('--arch',choices=['small','llama'],default='llama')
    parser.add_argument('--active_basis_k',type=int,choices=[6,12],default=12)
    parser.add_argument('--generic',action='store_true')
    parser.add_argument('--checkpoint',type=Path,nargs='+',required=True)
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--metadata',type=Path,default=train.SERIES_META_PATH)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input',type=Path,help='NPZ with x, sid, d and unique ids arrays')
    group.add_argument('--benchmark',action='store_true')
    parser.add_argument('--check',action='store_true', help='Compare main benchmark run(s) to packaged outputs')
    parser.add_argument('--rescale',action='store_true', help='Repeat after multiplying histories by 0.01 and 100, keeping text tokens fixed')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output directory')
    if args.check and not args.benchmark:
        parser.error('--check requires --benchmark')
    if len(set(p.parent.name for p in args.checkpoint))!=len(args.checkpoint):
        parser.error('Each checkpoint must have its own run directory')
    args.out.mkdir(parents=True)
    if args.benchmark:
        x,sid,d,ids=benchmark_input(args.horizon)
    else:
        with np.load(args.input,allow_pickle=False) as a:
            x,sid,d,ids=(a[k] for k in ('x','sid','d','ids'))
    if len(ids)!=len(x) or len(set(ids))!=len(x):
        raise ValueError('Each history must have a distinct ID')
    meta=json.loads(args.metadata.read_text())
    train.seed_all(11)
    t0=time.perf_counter()
    estimator=Forecaster(args.horizon,args.arch,args.active_basis_k,args.generic)
    cuda=estimator.device.type=='cuda'
    def barrier():
        if cuda:
            torch.cuda.synchronize()
    barrier()
    start_load=time.perf_counter()-t0
    begin=time.perf_counter()
    features=estimator.prepare(x,sid,d,meta)
    prep=time.perf_counter()-begin
    stats=dict(arch=args.arch,h=args.horizon,device=torch.cuda.get_device_name(0) if cuda else 'CPU',
               torch=str(torch.__version__),numpy=np.__version__,batch=args.batch,origins=len(x),
               init_sec=start_load,prepare_sec=prep,runs=[])
    collection=[]
    for checkpoint in args.checkpoint:
        name=checkpoint.parent.name
        t0=time.perf_counter()
        estimator.load(checkpoint)
        barrier()
        ckpt_time=time.perf_counter()-t0
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0=time.perf_counter()
        q,g=estimator.predict(features,args.batch)
        barrier()
        dt=time.perf_counter()-t0
        assert np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
        assert np.all(q[x.min(1)>=0]>=0)
        st=dict(run=name,load_sec=ckpt_time,forward_sec=dt,ms_per_origin=1000*dt/len(x),
                peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30 if cuda else None)
        if args.check:
            path=HERE.parent/'inputs/predictions'/name
            st['reference']=reference_check(path,ids,q,g,d)
        collection.append(q)
        np.savez_compressed(args.out/(name+'.npz'),y_q=q,d=d,sid=sid,ids=ids,gate=g)
        if args.rescale:
            st['changes']=[]
            for c in (.01,100.):
                ff=train.extract_causal_features_v25(x.astype('float64')*c,args.horizon)
                other,other_g=estimator.predict((ff,features[1]),args.batch)
                np.savez_compressed(args.out/f'{name}_scale{c:g}.npz',ids=ids,y_q=other)
                dif=np.abs(other.astype('float64')/c-q)
                st['changes'].append(dict(multiplier=c,max_abs=float(dif.max()),
                    max_gate_diff=float(np.abs(other_g.astype(float)-g).max())))
        stats['runs'].append(st)
    np.savez_compressed(args.out/'prediction.npz',ids=ids,d=d,sid=sid,
                        y_q=np.mean(collection,axis=0,dtype=np.float64))
    (args.out/'forward.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    run()
