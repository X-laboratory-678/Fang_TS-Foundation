"""Take 512 distinct earlier windows per task from the pre-calibration prefix."""
from pathlib import Path
import numpy as np
import argparse, json, csv, hashlib
def make(root,out):
    out.mkdir(parents=True,exist_ok=False)
    table=list(csv.DictReader((root/'cuts.csv').open()))
    for t in sorted({r['task']for r in table}):
        key=t.replace('/','__')
        rows=[r for r in table if r['task']==t]
        with np.load(root/'training'/(key+'.npz'))as z:
            idx=z['idx'];values=z['x']
        assert len(idx)>=512
        counts=np.bincount(idx[:,2],minlength=len(rows))
        n=np.zeros(len(rows),int)
        while n.sum()<512:
            for j in np.flatnonzero(n<counts):
                n[j]+=1
                if n.sum()==512:break
        ids=[];series=[];anchors=[];origins=[]
        shift=0
        for j,(r,num)in enumerate(zip(rows,n)):
            size=int(r['training_end'])
            use=idx[idx[:,2]==j,0]
            assert len(use)==int(r['starts'])
            if num:
                q=use[np.round(np.linspace(0,len(use)-1,num)).astype(int)]
                offset=q-shift+96
                assert (offset>=96).all()and (offset+24<=size).all()
                anchors.extend(q.tolist())
                origins.extend(offset.tolist())
                ids.extend([hashlib.sha256(f"earlier/{r['sid']}/{o}/24".encode()).hexdigest()[:24]for o in offset])
                series.extend([r['sid']]*num)
            shift+=size
        assert len(set(ids))==len(ids)==512
        part=values[np.array(anchors)[:,None]+np.arange(120)]
        assert np.isfinite(part).all()
        attrs=json.loads((root/'attributes.json').read_text())
        d=np.array([attrs[k]['domain']for k in series])
        np.savez_compressed(out/(key+'.npz'),w=np.array(ids),x=part[:,:96],y=part[:,96:],sid=np.array(series),d=d,origin=origins)
        print(t,len(set(series)),len(ids))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    make(args.prefix,args.out)
