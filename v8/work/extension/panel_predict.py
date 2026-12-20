"""Apply the previously locked readouts and one count decision to a disjoint final block.

The original experiment and the 30-series check are immutable. Absent sales are
interpreted as zero recorded quantities. Availability is not a measured feature.
"""
import argparse,sys,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from primary import aligned, read, write, signature, check_fit, histories, simple, TAGS, TIERS, PANEL, load
import occurrence,readout

def shift(p,beta):
    q=np.clip(p,1e-9,1-1e-9)
    return 1/(1+np.exp(-beta)*(1-q)/q)
def calibrate(p,y):
    # Penalized logistic intercept. Scores give each origin the same weight.
    beta=0.
    for k in range(24):
        q=shift(p,beta)
        beta-=float((np.mean(q-y)+.10*beta)/(np.mean(q*(1-q))+.10))
    return beta

def run(r):
    check_fit(r.fit)
    params=read(r.fit/'weights.json')
    r.out.mkdir(parents=True,exist_ok=False)
    for h in (3,24):
        a,base=histories(r,'additional',h)
        simple(a,base,h)
        assert len(a['x'])==1000 and len(set(a['sid']))==240
        aux={}
        for mode,keys in [('torch',['conv','dense','delta','temporal']),('tree',['tree_level','tree_deviation','state'])]:
            aux.update(dict(zip(keys,aligned(r.aux/f'additional_{mode}_h{h}.npz',keys,a['w']))))
        x=a['x']
        full=dict(base)
        for tier in TIERS:
            for name in readout.MODELS:
                full[name+' '+TAGS[tier]]=readout.forecast(x,a['d'],h,base[name],aux,params[f'h{h}|{tier}|{name}'])
        full['Context only']=.5*(aux['dense']+aux['conv'])
        full['Temporal only']=aux['temporal']
        sale=a['d']=='retail'
        val=load(r.early/f'validation_h{h}.npz',('d','sid','w','x','y'))
        valid=val['d']=='retail'
        assert not set(val['sid'])&set(a['sid'])
        f=r.occurrence/'occurrence.txt'
        assert signature(f)==read(r.occurrence/'summary.json')['model_sha']
        z=occurrence.infer(f,val['x'][valid],h)
        y=(val['y'][valid]>0).astype('float64')
        correction=calibrate(z,y)
        p=shift(occurrence.infer(f,x[sale],h),correction)
        q=occurrence.positive_quantile(x[sale],p)
        for name,v in list(full.items()):
            b=v.copy()
            b[sale]=occurrence.apply(p,q,v[sale])
            assert np.isfinite(b).all()and np.array_equal(b[~sale],v[~sale])
            full[name+' Count']=b
        naive=full['Temporal only'].copy()
        naive[sale]=q
        full['Count only']=naive
        np.savez_compressed(r.out/f'block_h{h}.npz',**{k:a[k]for k in ('w','sid','d','sm','unit')},**full)
        np.savez_compressed(r.out/f'intercept_h{h}.npz',validation=z,outcome=y,w=val['w'][valid],
                      beta=correction,calibrated=p,product_ids=a['w'][sale])
        print(h,'validation probability',z.mean(),'observed',y.mean(),'correction',correction,
              'windows',len(x),'methods',len(full),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('early','peers','aux','fit','extra','cache','out','occurrence'):
        ap.add_argument('--'+name,required=True,type=Path)
    run(ap.parse_args())
