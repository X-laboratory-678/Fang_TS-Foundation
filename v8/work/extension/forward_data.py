"""Create disjoint input and outcome archives for the 48-hour supplemental study.

Download the Arrow files in inputs/forward48/locked.sha256 at the revision in plan.md
and pass the root containing the task folders to --raw. No forecasting code needs the
outcome file. PyArrow is needed for this optional preparation step.
"""
from __future__ import annotations
import argparse
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import numpy as np

MANIFEST = Path(__file__).resolve().parents[1]/'inputs/forward48'
NAMES = {
    'LOOP_SEATTLE': ('transport','urban traffic measurement'),
    'M_DENSE': ('transport','urban traffic measurement'),
    'bitbrains_fast_storage': ('cloudops','virtual machine resource use'),
    'bitbrains_rnd': ('cloudops','virtual machine resource use'),
    'ett2': ('energy','transformer load and oil temperature'),
    'kdd_cup_2018_with_missing': ('nature','air quality measurement'),
    'solar': ('energy','solar power generation'),
}
STEP = datetime.timedelta(hours=1)


def digest(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def check_source(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:
            raise ValueError(f'Input identity differs for {path.name}')


def channels(path,key):
    import pyarrow as pa
    import pyarrow.ipc as ipc
    with pa.memory_map(str(path),'r')as stream:
        frame=ipc.open_stream(stream).read_all()
    arrays={}
    assert set(frame['freq'].to_pylist())=={'H'}
    for tag,dt,s in zip(frame['item_id'].to_pylist(),frame['start'].to_pylist(),frame['target']):
        values=np.asarray(s.as_py(),dtype=np.float64)
        assert values.ndim in (1,2)
        for j,x in enumerate(np.atleast_2d(values)):
            sid=f'hourly/{key}/{tag}/{j}'
            assert sid not in arrays
            arrays[sid]=(dt,x)
    return arrays


def scale(x,limit):
    z=x[:limit]
    finite=z[np.isfinite(z)]
    if len(finite)<20 or np.std(finite)<=1.e-8:
        return None
    for lag in (24,1):
        y=np.abs(z[lag:]-z[:-lag])
        y=y[np.isfinite(y)]
        if len(y)and y.mean()>1.e-8:
            return float(y.mean())
    return float(np.std(finite))


def write_table(path,items):
    with path.open('w',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        wr.writeheader()
        wr.writerows(items)


def pack(records):
    return {k:np.asarray([r[k]for r in records])for k in records[0]}


def record(tag,task,sid,d,origin,x,sm=None):
    length=24 if tag=='fit'else 48
    assert origin>=96 and origin+length<=len(x)
    assert np.isfinite(x[origin-96:origin+length]).all()
    row=dict(task=task,sid=sid,d=d,origin=int(origin),x=x[origin-96:origin],
             w=digest(f'forward48/{tag}/{sid}/{origin}')[:24],y=x[origin:origin+length])
    if sm is not None:row['sm']=sm
    return row


def candidates(x,end):
    complete=np.isfinite(x[:end]).astype(np.int64)
    sums=np.r_[0,np.cumsum(complete)]
    return np.flatnonzero(sums[120:]-sums[:-120]==120)+96


def earlier(rows,boundaries,d,task):
    names=sorted(rows,key=lambda s:digest('fit48/'+s))
    choices={s:candidates(rows[s][1],boundaries[s]['fit_end'])for s in names}
    allocated={s:0 for s in names}
    count=0
    assert sum(map(len,choices.values()))>=512
    while count<512:
        for s in names:
            if len(choices[s])>allocated[s]:
                allocated[s]+=1
                count+=1
            if count==512:break
    fit=[];val=[]
    for s in names:
        x=rows[s][1];r=boundaries[s]
        n=allocated[s]
        r['training_starts']=len(choices[s])
        r['fit_used']=n
        if n:
            idx=np.floor((np.arange(n)+.5)*len(choices[s])/n).astype(int)
            for t in choices[s][idx]:
                assert t+24<=r['fit_end']
                fit.append(record('fit',task,s,d,t,x))
        sm=scale(x,r['fit_end'])
        if sm is None:sm=1.
        for t in range(r['fit_end'],r['selection_end'],48):
            if t>=96 and np.isfinite(x[t-96:t+48]).all():
                val.append(record('selection',task,s,d,t,x,sm))
    val=sorted(val,key=lambda v:v['w'])[:256]
    assert len(fit)==512 and val
    for s,r in boundaries.items():
        r['selection_used']=sum(v['sid']==s for v in val)
    return fit,val


def prepare(raw,out,outcome):
    expected={k:v for v,k in (line.split('  ',1)for line in (MANIFEST/'locked.sha256').read_text().splitlines())}
    check_source(MANIFEST/'plan.md',expected.pop('plan.md'))
    assert set(NAMES)=={s.split('/')[1]for s in expected}
    assert not outcome.exists()
    out.mkdir(parents=True,exist_ok=False)
    (out/'support').mkdir()
    pre=out/'external_prefix';pre.mkdir()
    timeline=[];scores=[];summaries=[];selections=[];attrs={};trains=[]
    for key,(d,desc)in NAMES.items():
        task=key+'/H'
        source=task+'/data-00000-of-00001.arrow'
        check_source(raw/source,expected['raw/'+source])
        rows=channels(raw/source,key)
        windows=min(20,max(1,math.ceil(.1*min(len(x)for _,x in rows.values())/48)))
        tails={s:len(x)-48*windows for s,(dt,x)in rows.items()}
        end=min(dt+STEP*tails[s]for s,(dt,x)in rows.items())
        prefix={s:int((end-dt)//STEP)for s,(dt,x)in rows.items()}
        blocks=min(7,max(1,int(np.median(list(prefix.values()))//384)))
        boundaries={}
        for s,(dt,x)in rows.items():
            cut=prefix[s]
            assert cut<=tails[s] and cut-48*blocks>=120 and dt+STEP*cut==end
            boundaries[s]=dict(task=task,sid=s,start=dt.isoformat(),length=len(x),
                  fit_end=cut-48*blocks,selection_end=cut,first_test=tails[s],
                  cutoff=end.isoformat(),test_time=(dt+STEP*tails[s]).isoformat(),scheduled=windows)
            attrs[s]=dict(task=task,domain=d,frequency='1h',variable=desc,period=24,units='source units')
        fit,val=earlier(rows,boundaries,d,task)
        np.savez_compressed(out/'support'/(task.replace('/','__')+'.npz'),**pack(fit))
        trains.extend(fit)
        selections.extend(val)
        good=[];flat=0;missing=0
        for s in sorted(rows):
            x=rows[s][1];first=tails[s];sm=scale(x,first)
            b=boundaries[s];b['scale_valid']=int(sm is not None);b['test_used']=0
            if sm is None:
                flat+=1
                continue
            for t in range(first,len(x),48):
                if not np.isfinite(x[t-96:t+48]).all():
                    missing+=1
                    continue
                good.append(record('test',task,s,d,t,x,sm))
                b['test_used']+=1
        assert len(good)+missing+windows*flat==len(rows)*windows and good
        timeline.extend(boundaries.values())
        scores.extend(good)
        info=dict(task=task,channels=len(rows),scheduled=len(rows)*windows,windows=windows,
             excluded_prefix_series=flat,excluded_prefix_windows=windows*flat,excluded_missing=missing,
             test_series=len({r['sid']for r in good}),test=len(good),fit_series=len({r['sid']for r in fit}),
             selection_series=len({r['sid']for r in val}),selection=len(val),fit=len(fit),cutoff=end.isoformat())
        summaries.append(info)
        print(task,len(rows),info['test_series'],len(good),'selection',len(val),flush=True)
    assert len({q['w']for q in trains+selections+scores})==len(trains)+len(selections)+len(scores)
    (pre/'attributes.json').write_text(json.dumps(attrs,indent=2,sort_keys=True)+'\n')
    check=pack(selections)
    np.savez_compressed(pre/'validation.npz',**{**check,'y':check['y'][:,:24]})
    np.savez_compressed(pre/'second.npz',**{**check,'y':check['y'][:,24:]})
    future=pack(scores)
    np.savez_compressed(out/'histories.npz',**{k:y for k,y in future.items()if k not in ('y','sm')})
    np.savez_compressed(outcome,**{k:y for k,y in future.items()if k not in ('x','d')})
    write_table(out/'boundaries.csv',timeline)
    write_table(out/'counts.csv',summaries)
    for name,rows in [('training',trains),('selection',selections)]:
        write_table(out/(name+'.csv'),[{k:v[k] for k in ('w','task','sid','origin')}for v in rows])
    print('Selected',sum(p['test_series']for p in summaries),'series',len(scores),'forecasts')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for f in ['raw','out','outcome']:parser.add_argument('--'+f,type=Path,required=True)
    args=parser.parse_args()
    prepare(args.raw,args.out,args.outcome)
