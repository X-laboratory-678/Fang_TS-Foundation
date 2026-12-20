"""Verify and seal the 48-hour experiment. Selection never opens the test targets.

Run 'lock' on the complete output of forward_predict.py. Only the 'score' command
accepts --outcome. Published files contain signed forecast errors divided by
a pretest scale. The frozen score replay does not require this optional step.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forward_score as fs
from forward_score import (MODELS, SEEDS, BASES, read, npz, scaled, references, pool,
                           split_audit, check_run, mean_by_series, select)


def sha(p):
    with p.open('rb')as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def put(f,value):
    text=json.dumps(value,ensure_ascii=False,indent=1,allow_nan=False)+'\n'
    if f.exists():
        assert read(f)==value,f
    else:f.write_text(text)


def save(f,arrays):
    if f.exists():
        now=npz(f)
        assert set(arrays)==set(now)
        for k,v in arrays.items():np.testing.assert_array_equal(now[k],v)
        return
    f.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(f,**arrays)


def block(z,task):
    return {k:v[z['task']==task]for k,v in z.items()}


def output(a,m,s,task,kind,w):
    folder=a.points/m/('pretrained'if s is None else f's{s}')/task.replace('/','__')
    file=folder/(kind+'.npz')
    record=read(file.with_suffix('.json'))
    assert record['task']==task and record['n']==len(w)
    assert record['method']==m and record['mode']==kind and record['seed']==s
    assert record['points']==sha(file)
    z=npz(file)
    np.testing.assert_array_equal(z['w'],w)
    assert (len(w),48)==z['p'].shape and np.isfinite(z['p']).all()
    return z,record


def layout(data,out):
    out.mkdir(exist_ok=True,parents=True)
    for name in ('training','selection','boundaries','counts'):
        f=data/(name+'.csv')
        dest=out/f.name
        if dest.exists():assert sha(dest)==sha(f)
        else:shutil.copyfile(f,dest)
    for name in ('plan.md','locked.sha256'):
        f=fs.ROOT/name
        if (out/name).exists():assert sha(f)==sha(out/name)
        else:shutil.copyfile(f,out/name)
    x=npz(data/'histories.npz')
    assert set(x)=={'x','w','sid','task','origin','d'}
    future=pd.DataFrame({k:x[k]for k in ('w','task','sid','origin')})
    path=out/'future.csv'
    if path.exists():pd.testing.assert_frame_equal(future,pd.read_csv(path))
    else:future.to_csv(path,index=False)
    return split_audit(out)


def lock(a):
    counts,index=layout(a.data,a.dest)
    cal=a.data/'external_prefix'
    day1=npz(cal/'validation.npz')
    day2=npz(cal/'second.npz')
    for k in day1:
        if k!='y':np.testing.assert_array_equal(day1[k],day2[k])
    options={};science=[];fit_records=[]
    for t in counts.index:
        key=t.replace('/','__')
        original=block(day1,t)
        v=block(day2,t)
        w=index['future'].query('task==@t').w.to_numpy()
        candidates=references(v['x'])
        control={name:scaled(x,v['y'],v['sm'])for name,x in candidates.items()}
        stored=dict(vid=v['w'],sid=v['sid'],**control)
        stored['w']=stored.pop('vid')
        options[t]={}
        for m in MODELS:
            forecasts=[];carry=[]
            for s in SEEDS:
                d=a.fit/m/key/f's{s}'
                info=read(d/'summary.json')
                assert info['selected_sha256']==sha(d/'chosen.pt')
                history=npz(d/'prediction.npz')
                np.testing.assert_array_equal(history['vid'],v['w'])
                np.testing.assert_array_equal(history['w'],w)
                err1=(history['validation'].astype(float)-original['y'])/original['sm'][None,:,None]
                check_run(info,t,s,m,index,err1,v['sid'])
                index_key=m+'|'+str(s)
                stored['first|'+index_key]=err1
                fit_records.append(info)
                shared,shared_info=output(a,m,s,t,'Shared',w)
                updated,adapt_info=output(a,m,s,t,'Adapted',w)
                assert shared_info['source']==info['source_sha256'] and adapt_info['source']==info['selected_sha256']
                assert np.array_equal(updated['p'][:,:24],history['p'])
                assert np.array_equal(updated['vid'],v['w'])
                assert np.array_equal(updated['v'][:,:24],history['validation'][info['selected_epoch']])
                science.extend([shared_info,adapt_info])
                forecasts.append(scaled(updated['v'][:,24:],v['y'],v['sm']))
                carry.append(scaled(updated['v'][:,:24],v['y'],v['sm']))
                stored['second|'+index_key]=forecasts[-1]
                stored['carry|'+index_key]=carry[-1]
            options[t][m]=select(pool(forecasts),{**control,BASES[0]:pool(carry)},v['sid'])
        for m in MODELS[2:]:
            z,info=output(a,m,None,t,'Native',w)
            science.append(info)
        save(a.dest/'selection'/f'{key}.npz',stored)
        print('Validation and forecast hashes checked',t,flush=True)
    assert len(fit_records)==105 and len(science)==231
    put(a.dest/'training.json',fit_records)
    put(a.dest/'forecast_hashes.json',science)
    put(a.dest/'options.json',options)
    put(a.dest/'lock.json',{k:sha(a.dest/k)for k in ['options.json','forecast_hashes.json','training.json','future.csv','training.csv','selection.csv','boundaries.csv','counts.csv','plan.md','locked.sha256']})
    print('All forecast hashes and correction choices frozen without test scores.')


def score(a):
    fs.verify_files(a.dest)
    assert a.outcome is not None
    counts,index=split_audit(a.dest)
    records=read(a.dest/'forecast_hashes.json')
    previous={(q['task'],q['method'],q['seed'],q['mode']):q for q in records}
    assert len(previous)==231
    x=npz(a.data/'histories.npz')
    z=npz(a.outcome)
    for k in ('task','sid','w','origin'):np.testing.assert_array_equal(x[k],z[k])
    np.testing.assert_array_equal(z['w'],index['future'].w.to_numpy())
    assert np.isfinite(z['sm']).all()and z['sm'].min()>0
    assert np.isfinite(z['y']).all()
    locked=read(a.dest/'options.json')
    for t in counts.index:
        label=t.replace('/','__')
        data=block(z,t)
        w=data['w'];sid=data['sid'];y=data['y'];sm=data['sm']
        options=references(block(x,t)['x'])
        record={'w':w,'sid':sid}
        for name,ref in options.items():
            record[name]=scaled(np.tile(ref,(1,2)),y,sm)
        def get(method,s,kind):
            points,meta=output(a,method,s,t,kind,w)
            assert previous[t,method,s,kind]==meta
            return points['p']
        for m in MODELS[2:]:
            record['Native|'+m]=scaled(get(m,None,'Native'),y,sm)
        for m in MODELS:
            rows={}
            for s in SEEDS:
                for k in ['Shared','Adapted']:
                    p=get(m,s,k)
                    record[f'{k}|{m}|{s}']=scaled(p,y,sm)
                    if k=='Adapted':rows[s]=p
            forecast=pool(list(rows.values()))
            record['carry|'+m]=scaled(np.tile(forecast[:,:24],(1,2)),y,sm)
            rule=locked[t][m];weight=rule['weight']
            k=rule['candidate']
            reference=forecast[:,:24] if k==BASES[0] else options[k]
            trial=(1-weight)*forecast[:,24:]+weight*reference
            original=pool([record[f'Adapted|{m}|{s}']for s in SEEDS])
            target=record['carry|'+m] if k==BASES[0]else record[k]
            derived=(1-weight)*original[:,24:]+weight*target[:,24:]
            np.testing.assert_allclose(mean_by_series(scaled(trial,y[:,24:],sm),sid),mean_by_series(derived,sid),
                                       rtol=1e-10,atol=1e-10)
        keys=sorted(k for k in record if k not in ('w','sid'))
        for ix in range(3):
            part={'w':w,'sid':sid,**{k:record[k]for k in keys[ix::3]}}
            save(a.dest/'residuals'/f'{label}_{ix}.npz',part)
        print('Sealed point errors',t,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='action',required=True)
    for action in ('lock','score'):
        p=sub.add_parser(action)
        for k in ['data','points','dest','fit'if action=='lock'else'outcome']:
            p.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args()
    if not __debug__:raise SystemExit('Run with assertions enabled.')
    if a.action=='lock':lock(a)
    else:score(a)


if __name__=='__main__':main()
