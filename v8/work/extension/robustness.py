"""Additional checks on the symmetric ensemble comparison.

The moving-block calculation targets uncertainty across forecast origins within
the single bicycle series. The remaining five domains resample whole series.
Post hoc decompositions use fixed domain-level competitors throughout.
"""
import io,zipfile
import numpy as np
import pandas as pd


def aligned_support(archive,dom,h,w):
    pairs=[]
    with zipfile.ZipFile(archive/'direct_predictions_evidence.zip')as z:
        for d in dom:
            with np.load(io.BytesIO(z.read(f'joined/{d}_h{h}.npz')),allow_pickle=False)as f:
                pairs.append({k:f[k] for k in ('ids','origin','history_inside')})
    merged={k:np.concatenate([a[k] for a in pairs])for k in pairs[0]}
    np.testing.assert_array_equal(merged['ids'],w)
    return merged['origin'],merged['history_inside'].astype(bool)


def blocks(a,errors,series,h,origin):
    ix=np.flatnonzero(a['d']=='mobility')
    ix=ix[np.argsort(origin[ix])]
    n=len(ix)
    assert len(set(a['sid'][ix]))==1 and np.all(np.diff(origin[ix])>=h)
    g=series['Chronos-2']-series['TSF']
    z=(errors['Chronos-2'][ix]-errors['TSF'][ix]).mean(axis=1)
    scale=a['sm'][ix[0]]
    per=g.groupby(level=0).mean()
    assert np.isclose(z.mean()/scale,per['mobility'])
    for length in (7,14,28):
        b=30000
        rng=np.random.default_rng(20261219+h+length)
        boot=np.zeros(b)
        for i in range(0,b,1000):
            starts=rng.integers(0,n,(1000,(n+length-1)//length,1))
            sample=(starts+np.arange(length))%n
            boot[i:i+1000]=z[sample.reshape(1000,-1)[:,:n]].mean(axis=1)
        draw=boot/scale
        for d in sorted(set(a['d'])-{'mobility'}):
            v=g.loc[d].to_numpy()
            draw+=rng.choice(v,size=(b,len(v))).mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        bottom,top=np.quantile(draw/6.,[.025,.975])
        yield dict(h=h,block=length,n=n,draws=b,native_diff=z.mean(),low=lo,high=hi,
                   macro_diff=per.mean(),macro_low=bottom,macro_high=top,
                   bike_share=per['mobility']/per.sum())


def diagnosis(a,points,errors,levels,h,candidates):
    """Predefined summaries, with groups based on the observed targets for description."""
    domain=levels['domain']
    for d in domain.index:
        row=domain.loc[d]
        best=row[list(candidates)].idxmin()
        mask=a['d']==d
        y=a['y'][mask];x=a['x'][mask];sid=a['sid'][mask]
        sm=a['sm'][mask,None]
        motion=np.abs(y-x[:,-1:]).mean(1)/sm[:,0]
        tv=np.abs(np.diff(y,axis=1)).mean(1)/sm[:,0]
        n_series=len(set(sid))
        _,inverse,counts=np.unique(sid,return_inverse=True,return_counts=True)
        weights=1./(n_series*counts[inverse])
        groups={'all':np.ones(len(y),dtype=bool),'below_scale':motion<1.,'at_least_scale':motion>=1.,
                'no_change':np.ptp(y,axis=1)<1.e-8,'changing':np.ptp(y,axis=1)>=1.e-8,
                'all_zero':np.abs(y).max(axis=1)<1.e-8,'any_nonzero':np.abs(y).max(axis=1)>=1.e-8}
        for model in dict.fromkeys(['TSF','TSF Expanded',best,'Chronos-2','Small','Persistence']):
            err=(errors[model][mask]/sm).mean(axis=1)
            signed=((points[model][mask]-y)/sm).mean(axis=1)
            delta=np.abs(np.diff(points[model][mask],axis=1)-np.diff(y,axis=1)).mean(axis=1)/sm[:,0]
            ref=(errors[best][mask]/sm).mean(axis=1)
            forecast_tv=np.abs(np.diff(points[model][mask],axis=1)).mean(axis=1)/sm[:,0]
            assert np.isclose(weights@err,row[model])
            for k,group in groups.items():
                if not group.any():continue
                w=weights[group]
                def mean(v):return w@v[group]/w.sum()
                yield dict(h=h,d=d,model=model,reference=best,group=k,n=group.sum(),mass=w.sum(),mase=mean(err),
                           ref_mase=mean(ref),contribution=w@(err-ref)[group],signed_error=mean(signed),
                           diff_mae=mean(delta),observed_variation=mean(tv),forecast_variation=mean(forecast_tv),
                           above_reference=int((group & (err>ref+1.e-12)).sum()))


def audit(a,h,points,levels,errors,archive,domains,names,options):
    origin,inside=aligned_support(archive,domains,h,a['w'])
    results=[]
    for name in names:
        rows=pd.Series(errors[name][inside].mean(1)/a['sm'][inside]).groupby(
            [a['d'][inside],a['sid'][inside]]).mean()
        assert len(rows)==42
        v=rows.groupby(level=0).mean()
        results.append(dict(h=h,model=name,origins=inside.sum(),series=len(rows),macro=v.mean(),equal_series=rows.mean(),
                            without_bike=v.drop(index='mobility').mean()))
    return {'inside':results,'bike_blocks':list(blocks(a,errors,levels['series'],h,origin)),
            'bias':list(diagnosis(a,points,errors,levels,h,options))}
