"""Recover CPU-readable point/quantile checks from fresh forward passes.
Comparisons use unrounded targets. Unit changes hold text fixed and invert the factor.
"""
from pathlib import Path
import json, io, zipfile
import numpy as np
import pandas as pd
from protocol import SEEDS, DOMS

def audit(z, root):
    meta=json.loads(z.read('causal_scales.json'))['scales']
    rows,by_domain=[],[]
    for h in (3,24):
        base=root/'unit_checks'/f'h{h}'
        runlog=json.loads((base/'forward.json').read_text())
        assert runlog['h']==h
        obs=[]
        for domain in DOMS:
            with np.load(io.BytesIO(z.read(f'joined/{domain}_h{h}.npz')),allow_pickle=False) as t:
                obs.append({k:t[k]for k in ('series','history','ids','truth')})
        names,x,ids,y=[np.concatenate([a[k]for a in obs])for k in ('series','history','ids','truth')]
        d=np.concatenate([np.full(len(a['series']),k) for a,k in zip(obs,DOMS)])
        s=np.asarray([meta[k]['sm']for k in names])
        assert (s>0).all()
        def load(path):
            with np.load(path,allow_pickle=False)as r:
                assert np.array_equal(r['ids'],ids)
                p=r['y_q'].astype(float)
            assert p.shape==(len(names),h,5)and np.isfinite(p).all()
            assert (np.diff(p,axis=2)>=0).all()
            return p
        packs={}
        for i,seed in enumerate(SEEDS):
            run=f'llama_v25_h{h}_s{seed}'
            log=runlog['runs'][i]
            assert log['run']==run
            pack={'archive':load(root/'predictions'/run/'test_stage1.npz'),
                  'replay':load(base/f'{run}.npz')}
            for factor in (.01,100.):
                pack[f'x{factor:g}']=load(base/f'{run}_scale{factor:g}.npz')/factor
            assert np.count_nonzero(pack['archive']!=pack['replay'])==log['reference']['changed']
            packs[str(seed)]=pack
        packs['ensemble']={k:np.mean([p[k]for p in packs.values()],axis=0)for k in pack}
        def table(q):
            err=np.abs(q[:,:,2]-y).mean(1)/s
            return pd.DataFrame(dict(d=d,sid=names,err=err)).groupby(['d','sid']).mean().groupby(level=0).mean().err
        def score(q):
            return table(q).mean()
        for model,pack in packs.items():
            for comp,reference in [('replay','archive'),('x0.01','replay'),('x100','replay')]:
                a=pack[comp];b=pack[reference]
                ad=np.abs(a-b)
                ref=table(b);test=table(a)
                rows.append(dict(h=h,model=model,mode=comp,reference=reference,
                        reference_mase=ref.mean(),mase=test.mean(),change=test.mean()-ref.mean(),
                        max_quantile_difference=ad.max(),elements=a.size,different=int((ad>0).sum()),
                        mean_scaled_median_drift=np.mean(ad[:,:,2]/s[:,None]),
                        mae_worse_origins=int((np.abs(y-a[:,:,2]).mean(1)>np.abs(y-b[:,:,2]).mean(1)).sum())))
                for domain in DOMS:
                    m=d==domain
                    by_domain.append(dict(h=h,model=model,mode=comp,reference=reference,d=domain,
                        reference_mase=ref[domain],mase=test[domain],change=test[domain]-ref[domain],
                        flat_histories=int((np.ptp(x[m],axis=1)==0).sum()),origins=int(m.sum()),
                        maximum_quantile_drift=ad[m].max(),max_scaled_point_drift=(ad[m,:,2]/s[m,None]).max()))
    return pd.DataFrame(rows),pd.DataFrame(by_domain)

if __name__=='__main__':
    w=Path(__file__).resolve().parent
    archive=next(p/'evidence/direct_predictions_evidence.zip' for p in w.parents if (p/'evidence/direct_predictions_evidence.zip').is_file())
    with zipfile.ZipFile(archive)as z:
        rows,detail=audit(z,w/'inputs')
    print(rows[(rows.model=='ensemble')|(rows['mode']=='replay')].to_string(index=False))
