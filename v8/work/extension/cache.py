"""Generate forecasts for earlier periods and held-out series without reading their outcomes."""
from pathlib import Path
import sys, argparse, os, json, time
import numpy as np

W=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(W/'tsfoundation_v25'))
from forecast import Forecaster, train

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,nargs='+',required=True)
    p.add_argument('--horizon',type=int,required=True,choices=[3,24])
    p.add_argument('--early',type=Path,help='Directory with preference_train_h* and validation_h*')
    p.add_argument('--heldout',type=Path)
    p.add_argument('--arch',choices=['small','llama'],default='llama')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch',type=int,default=64)
    args=p.parse_args()
    h=args.horizon
    packs=[]
    if args.early:
        for phase in ('validation','preference_train'):
            packs.append((phase,args.early/f'{phase}_h{h}.npz',train.SERIES_META_PATH))
    if args.heldout:
        packs.append(('reserve',args.heldout/f'h{h}/histories.npz',args.heldout/'attributes.json'))
        if h==24:
            packs.append(('reserve_external',args.heldout/'external/histories.npz',args.heldout/'external/attributes.json'))
    if not packs: p.error('Specify --early or --heldout')
    train.seed_all(11)
    estimator=Forecaster(h,args.arch)
    for label,path,meta in packs:
        with np.load(path,allow_pickle=False) as z:
            x,sid,d,ids=[z[key]for key in ('x','sid','d','w')]
        assert len(x)==len(np.unique(ids))
        print('Preparing',label,'h',h,len(x),flush=True)
        bundle=estimator.prepare(x,sid,d,json.loads(meta.read_text()))
        outdir=args.out/label
        outdir.mkdir(parents=True,exist_ok=True)
        for ck in args.checkpoint:
            name=ck.parent.name
            dt=time.monotonic()
            output=outdir/f'{name}.npz'
            if output.exists():
                with np.load(output,allow_pickle=False) as z:
                    assert np.array_equal(ids,z['ids'])and z['y_q'].shape==(len(x),h,5)
                continue
            estimator.load(ck)
            q,g=estimator.predict(bundle,args.batch)
            assert q.shape==(len(x),h,5)and np.isfinite(q).all()and (np.diff(q,axis=-1)>=0).all()
            assert (q[x.min(1)>=0]>=0).all()
            tmp=output.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,ids=ids,y_q=q,gate=g)
            tmp.replace(output)
            print('Completed',label,name,round(time.monotonic()-dt,1),'s',flush=True)

if __name__=='__main__':main()
