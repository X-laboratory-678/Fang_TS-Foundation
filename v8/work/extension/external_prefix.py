"""Reconstruct strictly earlier target data for the separate supervised transfer arm.
All selected series of a task get the same calendar cutoff, no later than the first
test origin of any series. M4 start dates are nominal. No added series are used.
"""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import math, json, argparse, datetime, sys, hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from prepare_inputs import TASK_SPECS, sha_file, sha_text

def load(folder,meta,name,period,freq):
    f=folder/'data-00000-of-00001.arrow'
    with pa.memory_map(str(f),'r') as s:
        try:t=ipc.open_stream(s).read_all()
        except Exception:s.seek(0);t=ipc.open_file(s).read_all()
    dt=datetime.timedelta(minutes={'1h':60,'1D':1440,'15min':15}[freq])
    rows=[]
    for item,start,raw in zip(*[t[k].to_pylist()for k in ('item_id','start','target')]):
        multi=isinstance(raw[0],list)
        for i,a in enumerate(raw if multi else [raw]):
            key='gift_'+name+'__'+str(item)+('_ch'+str(i) if multi else '')
            if key not in meta:continue
            n=len(a)
            origin=max(96+period,n-max(24,min(math.ceil(.1*n),960)))
            rows.append((key,start,start+origin*dt,origin,i if multi else 0,np.asarray(a,dtype=float)[:origin]))
    shared=min(r[2]for r in rows)
    # Reserve up to 14 contiguous, non-overlapping 24-step target blocks ending at the cutoff.
    counts=np.array([max(0,(shared-r[1])//dt)for r in rows])
    nblocks=min(14,max(1,int(np.median(counts)//(8*24))))
    return rows,counts,shared,nblocks,sha_file(f)

def build(raw,metadata,dest):
    full=json.loads(metadata.read_text())
    manifests=json.loads((HERE.parent/'inputs/index/gift_lock.json').read_text())
    past={r['task']:r for r in manifests['tasks']}
    assert len(full)==manifests['total_series']
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'training').mkdir()
    (dest/'inputs').mkdir()
    mapping={};val=[];report=[]; tags={}
    for task,d,label,freq,period,limit,no in TASK_SPECS:
        key=task.replace('/','__')
        p=raw/key if (raw/key).is_dir()else raw/task
        rows,cuts,shared,nblocks,sha=load(p,full,key,period,freq)
        assert sha==past[task]['arrow_sha256']and len(rows)==past[task]['selected_series']
        positions=[]; values=[];offset=0
        for rec,cut in zip(rows,cuts):
            sid,start,end,origin,tag,z=rec
            assert cut<=origin and end>=shared
            fit=max(0,cut-24*nblocks)
            x=z[:fit]
            ok=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(np.isfinite(x),120).all(1))if fit>=120 else np.array([],dtype=int)
            if len(ok):
                positions.append(np.column_stack([ok+offset,np.full(len(ok),tag),np.full(len(ok),len(values))]))
                assert ok[-1]+120<=fit
            values.append(np.nan_to_num(x))
            offset+=len(x)
            tags[sid]=tag
            # No target information in the descriptions. Scale uses only the training prefix.
            refs=x[np.isfinite(x)]
            scale=np.abs(x[period:]-x[:-period])
            scale=scale[np.isfinite(scale)]
            fallback=np.std(refs) if len(refs) else 1.
            scale=float(scale.mean())if len(scale) and scale.mean()>1e-8 else max(1.,float(fallback))
            r={k:full[sid][k]for k in ['domain','variable','frequency','units','task','period']}
            r.update(sft_mean=float(refs.mean())if len(refs)else 0.,sft_std=max(float(fallback),1e-8))
            mapping[sid]=r
            nval=0
            for i in range(fit,cut-23,24):
                if i<96 or not np.isfinite(z[i-96:i+24]).all():continue
                w=sha_text(f'prefix/{sid}/{i}/24')[:24]
                val.append(dict(x=z[i-96:i],y=z[i:i+24],w=w,sid=sid,d=d,sm=scale,tag=tag,task=task,origin=i))
                nval+=1
            report.append(dict(task=task,sid=sid,test_start=origin,common_end=int(cut),training_end=int(fit),
                       common_calendar_cut=shared.isoformat(),starts=len(ok),calibration=nval,period=period,tag=tag))
        idx=np.vstack(positions)
        np.savez_compressed(dest/'training'/(key+'.npz'),x=np.concatenate(values),idx=idx)
        print(task,len(rows),'earlier starts',len(idx),'calibration',sum(rec['task']==task for rec in val))
    assert set(full)==set(mapping)
    v={k:np.array([r[k]for r in val])for k in val[0]}
    assert len(set(v['w']))==len(val)
    np.savez_compressed(dest/'histories.npz',**{k:v[k]for k in ('x','sid','d','w','task')})
    np.savez_compressed(dest/'validation.npz',**v)
    mu,sd=[np.array([mapping[s][k]for s in v['sid']])for k in ('sft_mean','sft_std')]
    np.savez_compressed(dest/'inputs/h24.npz',histories=v['x'],series=v['sid'],ids=v['w'],mu=mu[:,None],sd=sd[:,None])
    pd.DataFrame(report).to_csv(dest/'cuts.csv',index=False)
    for k,a in [('attributes',mapping),('channel',tags)]:
        (dest/(k+'.json')).write_text(json.dumps(a,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    build(a.raw,a.metadata,a.out)
