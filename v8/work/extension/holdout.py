"""Construct additional series without using any forecast error for selection.

Run after prepare_inputs.py using the same source-recipe reconstruction and GIFT shards.
The resulting histories are separate from the outcome files until evaluation.
"""
import argparse,sys,json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import prepare_inputs as source

PLAN={'electricity':(12,96),'environment':(6,24),'retail':(12,7)}
def read(p):return json.loads(p.read_text())
def digest(p):return source.sha_file(p)
def save(p,t):p.write_text(json.dumps(t,sort_keys=True,indent=2)+'\n')
def primary(root,out):
    sys.path.insert(0,str(root/'scripts'))
    import prepare_data as raw
    excluded=set(read(HERE/'prior_exclusions.json'))|set(read(HERE.parent/'inputs/reference/series.json'))
    active={}
    pool={}
    for d,(limit,period)in PLAN.items():
        prepared=read(root/'manifests'/f'prepared_{d}.json')
        assert set(prepared['series']).issubset(excluded)
        ids=sorted((i for i in prepared['quality']if i['eligible'] and d+'__'+i['raw_id'] not in excluded),key=lambda i:i['selection_hash'])[:limit]
        assert len(ids)==limit
        ids={i['raw_id']:i for i in ids}
        for m,df in getattr(raw,d)():
            if m['raw_id']not in ids:continue
            info=ids[m['raw_id']]
            k=d+'__'+m['raw_id']
            assert info['selection_hash']==raw.stable_hash(d+':'+m['raw_id'])
            assert k not in excluded and k not in pool
            y=df.value.to_numpy('float64')
            x=df.value.ffill(limit=3).to_numpy('float64')
            cuts=raw.phase_boundaries(len(df),raw.PROTOCOL['split_fractions'])
            sc=y[:cuts['sft'][1]]
            dm=np.abs(sc[period:]-sc[:-period])
            scale=float(np.nanmean(dm))
            assert np.isfinite(scale)and scale>0
            active[k]={key:m[key]for key in ('frequency','domain','units','variable')}
            active[k].update(period=period,sft_mean=float(np.nanmean(sc)),sft_std=float(np.nanstd(sc)),
                             selection_hash=info['selection_hash'],scale=scale,
                             prefix_end=cuts['sft'][1],test_start=cuts['test'][0],length=len(df))
            pool[k]=(x,y,cuts)
        print('Eligible subset',d,len(ids))
    assert len(pool)==sum(a for a,b in PLAN.values())
    save(out/'attributes.json',active)
    for h in (3,24):
        t=out/f'h{h}'
        t.mkdir()
        (t/'inputs').mkdir()
        data=[]
        for d in PLAN:
            windows=[]
            for s,info in active.items():
                if info['domain']!=d:continue
                x,y,cuts=pool[s]
                start,end=cuts['test']
                for o in range(start,end-h+1,h):
                    if np.isfinite(x[o-96:o]).all() and np.isfinite(y[o:o+h]).all():
                        windows.append(dict(series_id=s,origin=o,window_id=raw.stable_hash(f'{d}|{s}|{o}|96|{h}')[:24]))
            rows=raw.balanced_cap(pd.DataFrame(windows),500)
            data.extend(rows.to_dict('records'))
        w,sid,o=[np.array([r[k]for r in data])for k in ('window_id','series_id','origin')]
        assert len(set(w))==len(w) and set(sid)==set(active)
        d=np.array([active[s]['domain']for s in sid])
        x=np.stack([pool[s][0][j-96:j]for s,j in zip(sid,o)])
        y=np.stack([pool[s][1][j:j+h]for s,j in zip(sid,o)])
        mu,sd,sm=[np.array([active[s][k]for s in sid])for k in ('sft_mean','sft_std','scale')]
        np.savez_compressed(t/'histories.npz',x=x,sid=sid,d=d,w=w)
        np.savez_compressed(t/'inputs'/f'h{h}.npz',histories=x,series=sid,ids=w,mu=mu[:,None],sd=sd[:,None])
        np.savez_compressed(t/'targets_sealed.npz',y=y,w=w,sid=sid,d=d,sm=sm,origin=o)
        print(h,len(w),len(set(sid)),dict(zip(*np.unique(d,return_counts=True))))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--prepared',type=Path,required=True)
    a.add_argument('--gift',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    if not __debug__ or args.out.exists():
        a.error('Keep assertions enabled and choose a fresh destination.')
    args.out.mkdir(parents=True)
    held=source.build_locked_cohort(args.gift,args.out/'external',next_block=True)
    old=read(HERE.parent/'inputs/index/gift_lock.json')
    for new,past in zip(held['tasks'],old['tasks']):
        for key in ('task','arrow_sha256','eligible_series'):
            assert new[key]==past[key]
    assert sum(g['windows']>0 for g in held['tasks'])==3
    primary(args.prepared,args.out)
    files={p.relative_to(args.out).as_posix():digest(p)for p in args.out.rglob('*') if p.is_file()}
    save(args.out/'inventory.json',files)
if __name__=='__main__':main()
