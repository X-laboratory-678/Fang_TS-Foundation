"""Use every admissible start inside the original SFT period for an added-budget control.
Writes training prefixes (one value per observation) and indices rather than duplicating
overlapping rows. No added-site data or original test outcomes enter the fitted models.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import json, argparse, hashlib

DOMAINS=('electricity','environment','finance','industrial','mobility','retail')
CATEGORIES=DOMAINS+('TP3','TP2','Motor_current','Oil_temperature')
def code(d,sid):
    if d=='industrial':
        key=sid.split('__',1)[-1]
        if key in CATEGORIES:return CATEGORIES.index(key)
    return DOMAINS.index(d)

def build(prepared,out):
    root=prepared/'data'/'processed'
    info=json.loads((Path(__file__).resolve().parents[1]/'inputs/reference/series.json').read_text())
    records=[]; samples=[]; vals=[]; offset=0
    for sid in sorted(info):
        d=info[sid]['domain']
        # Filter on the source phase before selecting numerical columns.
        t=pd.read_parquet(root/(sid+'.parquet'),columns=['phase','value','history_value'])
        k=t.phase.to_numpy()=='sft'
        assert k.sum()==len(t)//2 and np.all(k[:k.sum()])
        x=t.history_value.to_numpy(dtype='float64')[k]
        y=t.value.to_numpy(dtype='float64')[k]
        good=np.lib.stride_tricks.sliding_window_view(np.isfinite(x),96).all(1)[:-24]
        good&=np.lib.stride_tricks.sliding_window_view(np.isfinite(y),24).all(1)[96:]
        i=np.nonzero(good)[0]
        assert len(i) and i[-1]+120<=len(y) and np.array_equal(x[np.isfinite(y)],y[np.isfinite(y)])
        obs=np.full(len(i),code(d,sid),dtype=np.int64)
        samples.append(np.column_stack([i+offset,obs,np.full(len(i),DOMAINS.index(d))]))
        records.append(dict(sid=sid,domain=d,first=int(i[0]+96),last=int(i[-1]+96),prefix=len(x),
                            n=len(i),tag=int(obs[0]),training_digest=hashlib.sha256(np.nan_to_num(x).astype('<f8').tobytes()).hexdigest()))
        vals.append(np.nan_to_num(x))
        offset+=len(x)
    mat=np.vstack(samples)
    assert len(records)==42
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'train.npz',x=np.concatenate(vals),idx=mat)
    pd.DataFrame(records).to_csv(out/'prefix.csv',index=False)
    print('Admissible 96+24 starts',len(mat),pd.DataFrame(records).groupby('domain').n.sum().to_dict())
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opts=p.parse_args()
    build(opts.prepared,opts.out)
