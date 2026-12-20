"""Build a separate, final product and meter panel after the 30-series check.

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

PLAN={'electricity':(120,96),'retail':(120,7)}
def read(p):return json.loads(p.read_text())
def digest(p):return source.sha_file(p)
def save(p,t):p.write_text(json.dumps(t,sort_keys=True,indent=2)+'\n')
def primary(root,out,earlier):
    sys.path.insert(0,str(root/'scripts'))
    import prepare_data as raw
    excluded=set(read(HERE/'prior_exclusions.json'))|set(read(HERE.parent/'inputs/reference/series.json'))
    excluded.update(read(earlier/'attributes.json'))
    active={}
    fit_ids=[];fit_y=[]
    pool={}
    for d,(limit,period)in PLAN.items():
        prepared=read(root/'manifests'/f'prepared_{d}.json')
        assert set(prepared['series']).issubset(excluded)
        candidates=sorted((i for i in prepared['quality']if i['eligible'] and d+'__'+i['raw_id'] not in excluded),key=lambda i:i['selection_hash'])
        ids=candidates[:limit]
        bank={k['raw_id']for k in candidates[limit:]}if d=='retail'else set()
        assert len(ids)==limit
        ids={i['raw_id']:i for i in ids}
        for m,df in getattr(raw,d)():
            if m['raw_id']in bank:
                k=d+'__'+m['raw_id']
                assert k not in excluded and m['raw_id'] not in ids
                fit_ids.append(k)
                stop=raw.phase_boundaries(len(df),raw.PROTOCOL['split_fractions'])['sft'][1]
                fit_y.append(df.value.to_numpy('float64')[:stop])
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
    assert len(set(fit_ids))==len(fit_ids)==1116 and not(set(fit_ids)&set(active))
    np.savez_compressed(out/'products.npz',sid=np.array(fit_ids),units=np.stack(fit_y))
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
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','earlier','out'):p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    primary(a.prepared,a.out,a.earlier)
    records={f.relative_to(a.out).as_posix():digest(f)for f in a.out.rglob('*') if f.is_file()}
    save(a.out/'inventory.json',records)
if __name__=='__main__':main()
