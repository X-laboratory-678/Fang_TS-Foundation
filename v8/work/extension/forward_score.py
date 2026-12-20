"""Delayed scoring for a separate two-day hourly panel.

Only block-one forecasts enter the recursive block-two inputs. The calibration
archive determines the optional correction. Frozen per-origin signed scaled
residuals permit checks of every comparison without the original Arrow files.
"""
from pathlib import Path
import datetime as dt
import hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]/'inputs/forward48'
SEEDS=(11,29,47)
MODELS=('TSF','Small','Chronos-2','Moirai-2','TimesFM-2.5')
BASES=('Previous forecast','Latest day','Daily profile','Last value','Recent median')
EPS=1.e-12
SPLITS={'full':slice(None),'first':slice(None,24),'second':slice(24,None)}


def read(f):
    return json.loads(f.read_text())


def npz(f):
    with np.load(f,allow_pickle=False)as z:
        return {k:z[k]for k in z.files}


def fingerprint(x):
    return hashlib.sha256(('\n'.join(x)+'\n').encode()).hexdigest()


def pool(x,axis=0):
    return np.mean(np.asarray(x,dtype=np.float64),axis=axis)


def geometric(x):
    assert np.all(x>0)
    return float(np.exp(np.log(x).mean()))


def scaled(p,y,scale):
    x=(np.asarray(p,dtype=np.float64)-y)/scale[:,None]
    assert np.isfinite(x).all()
    return x


def references(x):
    z=np.asarray(x,dtype=np.float64)
    assert z.ndim==2 and z.shape[1]==96
    return {'Latest day':z[:,-24:],
            'Daily profile':np.median(z.reshape(len(z),4,24),axis=1),
            'Last value':np.repeat(z[:,-1:],24,axis=1),
            'Recent median':np.repeat(np.median(z[:,-24:],axis=1)[:,None],24,axis=1)}


def mean_by_series(err,sid):
    """Equal weights per channel, also when some channels have fewer origins."""
    k,ix=np.unique(sid,return_inverse=True)
    rows=np.abs(err).mean(axis=-1)
    return np.bincount(ix,weights=rows,minlength=len(k))/np.bincount(ix,minlength=len(k))


def select(q,alternatives,sid):
    """Only second-day validation errors enter this search. q is the base residual."""
    unchanged=mean_by_series(q,sid).mean()
    options=[]
    for i in range(5):
        w=i/8.
        for name in BASES[:1] if i==0 else BASES:
            err=(1.-w)*q+w*alternatives[name]
            value=mean_by_series(err,sid).mean()
            options.append((value+.02*unchanged*w*w,name,w,value))
    criterion,name,w,val=min(options,key=lambda v:v[0])
    return dict(candidate=name,weight=w,original=unchanged,selected=val,penalized=criterion,n=len(options))


def split_audit(root):
    timeline=pd.read_csv(root/'boundaries.csv').set_index('sid',verify_integrity=True)
    counts=pd.read_csv(root/'counts.csv').set_index('task',verify_integrity=True)
    assert len(counts)==7 and len(timeline)==counts.channels.sum()
    assert (timeline.selection_end<=timeline.first_test).all()
    for sid,r in timeline.iterrows():
        origin=dt.datetime.fromisoformat(r.start)
        cut=dt.datetime.fromisoformat(r.cutoff)
        assert origin+dt.timedelta(hours=int(r.first_test))==dt.datetime.fromisoformat(r.test_time)>=cut
        assert origin+dt.timedelta(hours=int(r.selection_end))==cut
        assert (r.selection_end-r.fit_end)%48==0 and r.fit_end<r.selection_end
        assert r.first_test+r.scheduled*48==r.length
    for t,g in timeline.groupby('task'):
        assert g.test_time.min()==g.cutoff.iloc[0] and g.cutoff.nunique()==1
        assert g.scheduled.nunique()==1 and g.scheduled.iloc[0]==min(20,max(1,int(np.ceil(.1*g.length.min()/48))))
        assert ((g.selection_end-g.fit_end)==48*min(7,max(1,int(g.selection_end.median()//384)))).all()
        s=counts.loc[t]
        assert s.test+s.excluded_prefix_windows+s.excluded_missing==s.scheduled==g.scheduled.sum()
        assert s.excluded_prefix_series==g.scale_valid.eq(0).sum()
        assert (g.test_used>0).sum()==s.test_series and g.test_used.sum()==s.test
        assert s.fit==g.fit_used.sum()==512 and s.selection==g.selection_used.sum()<=256
        assert s.fit_series==g.fit_used.gt(0).sum() and s.selection_series==g.selection_used.gt(0).sum()
    chosen={}
    for k,tag,lo,hi,h,field in [('training','fit',None,'fit_end',24,'fit_used'),
                                ('selection','selection','fit_end','selection_end',48,'selection_used'),
                                ('future','test','first_test','length',48,'test_used')]:
        tab=pd.read_csv(root/(k+'.csv'))
        assert tab.w.is_unique and not tab.duplicated(['sid','origin']).any()
        assert set(tab.sid)<=set(timeline.index)
        idx=timeline.loc[tab.sid].reset_index()
        assert (idx.task==tab.task).all()and (tab.origin>=96).all()and (tab.origin+h<=idx[hi]).all()
        if lo:
            assert (tab.origin>=idx[lo]).all() and ((tab.origin-idx[lo])%48==0).all()
        assert (tab.groupby('sid').size().reindex(timeline.index,fill_value=0)==timeline[field]).all()
        assert all(hashlib.sha256(f'forward48/{tag}/{r.sid}/{r.origin}'.encode()).hexdigest()[:24]==r.w for r in tab.itertuples())
        chosen[k]=tab
    assert len(set().union(*(set(g.w)for g in chosen.values())))==sum(map(len,chosen.values()))
    return counts,chosen


def check_run(rec,task,seed,model,index,first,sid):
    assert (rec['method'],rec['seed'],rec['task'])==(model,seed,task)
    for name,field in [('training','support'),('selection','calibration'),('future','future')]:
        g=index[name];ordered=g.loc[g.task==task,'w']
        assert fingerprint(ordered)==rec[field]
        assert len(ordered)==rec[{'training':'train','selection':'validation','future':'test'}[name]]
    rand=np.random.default_rng(seed)
    order=np.stack([rand.permutation(512)for _ in range(4)]).astype('<i8')
    assert hashlib.sha256(order.tobytes()).hexdigest()==rec['order']
    assert rec['train']==512 and rec['steps']==128 and rec['batch']==16
    assert [r['step']for r in rec['trace']]==list(range(0,129,32))
    scores=[mean_by_series(x,sid).mean()for x in first]
    np.testing.assert_allclose(scores,[q['val_mase']for q in rec['trace']],rtol=3e-13,atol=1e-14)
    assert rec['selected_epoch']==int(np.argmin(scores))
    for k in ('source_sha256','selected_sha256'):
        assert len(rec[k])==64 and int(rec[k],16)>0
    return dict(model=model,task=task,seed=seed,before=scores[0],after=scores[rec['selected_epoch']],
                epoch=rec['selected_epoch'],training=rec['train'],validation=rec['validation'],steps=rec['steps'],
                parameters=rec['trainable'],seconds=rec['sec'],checkpoint=rec['selected_sha256'])


def assemble(task,root,index,registry,selected,records):
    key=task.replace('/','__')
    validation=npz(root/'selection'/f'{key}.npz')
    future={}
    for i in range(3):
        part=npz(root/'residuals'/f'{key}_{i}.npz')
        for k,v in part.items():
            if k in future:
                assert k in ('w','sid') and np.array_equal(v,future[k])
            else:future[k]=v
    assert len(future)==44
    for arrays,role in [(validation,'selection'),(future,'future')]:
        x=index[role]
        np.testing.assert_array_equal(arrays['w'],x.loc[x.task==task,'w'].to_numpy())
        np.testing.assert_array_equal(arrays['sid'],x.loc[x.task==task,'sid'].to_numpy())
        for k,a in arrays.items():
            if k in ('w','sid'):continue
            assert np.isfinite(a).all()
            if role=='future':assert a.shape==(len(arrays['w']),48)
    err={}
    vs=validation['sid']
    for m in MODELS:
        members=[]
        for s in SEEDS:
            key=m+'|'+str(s)
            rec=registry[(task,m,s)]
            first=validation['first|'+key]
            assert first.shape==(5,len(vs),24)
            records.append(check_run(rec,task,s,m,index,first,vs))
            members.append(validation['second|'+key])
        check=pool(members)
        opts={k:validation[k]for k in BASES[1:]}
        opts[BASES[0]]=pool([validation['carry|'+m+'|'+str(s)]for s in SEEDS])
        pick=select(check,opts,vs)
        locked=read(root/'options.json')[task][m]
        assert pick['candidate']==locked['candidate'] and pick['weight']==locked['weight']
        for name in ('original','selected','penalized'):
            np.testing.assert_allclose(pick[name],locked[name],rtol=1e-12,atol=1e-13)
        selected.append(dict(task=task,model=m,**pick))
        for phase in ['Shared','Adapted']:
            series=[future[f'{phase}|{m}|{s}']for s in SEEDS]
            err[phase+' '+m]=pool(series)
        weight=pick['weight']
        other=future['carry|'+m] if pick['candidate']==BASES[0] else future[pick['candidate']]
        corr=err['Adapted '+m].copy()
        corr[:,24:]=(1-weight)*corr[:,24:]+weight*other[:,24:]
        err['Corrected '+m]=corr
    for m in MODELS[2:]:err['Native '+m]=future['Native|'+m]
    err['Persistence']=future['Last value']
    err['Seasonal']=future['Latest day']
    return future,err


def contrasts(tasks):
    pairs=[];drops=[]
    for k in ['Adapted','Corrected','Shared']:
        method=k+' TSF'
        others=[k+' '+m for m in MODELS[1:]]+['Persistence','Seasonal']+['Native '+m for m in MODELS[2:]]
        if k=='Adapted':others+=['Shared TSF']
        if k=='Corrected':others+=['Adapted TSF']
        for ref in others:
            z=tasks[[method,ref]]
            for kind,func in [('geometric',geometric),('mean',np.mean),('median',np.median)]:
                def difference(t):
                    return func(t[ref].to_numpy())-func(t[method].to_numpy())
                d=[difference(z.drop(t))for t in tasks.index]
                pairs.append(dict(model=method,reference=ref,statistic=kind,delta=difference(z),
                                  leave_min=min(d),leave_max=max(d)))
                for task,val in zip(tasks.index,d):
                    drops.append(dict(model=method,reference=ref,statistic=kind,omitted=task,delta=val))
    return pairs,drops


def verify_files(root):
    hashes=read(root/'lock.json')
    assert len(hashes)==10
    for k,v in hashes.items():
        assert Path(k).name==k
        with (root/k).open('rb')as fh:
            assert hashlib.file_digest(fh,'sha256').hexdigest()==v,k
    traces=read(root/'forecast_hashes.json')
    assert len(traces)==231
    expected=set()
    for r in traces:
        key=(r['task'],r['method'],r['seed'],r['mode'])
        assert key not in expected and len(r['points'])==64 and len(r['source'])==64
        expected.add(key)
    return traces


def build(save,root=ROOT):
    traces=verify_files(root)
    counts,index=split_audit(root)
    reports=read(root/'training.json')
    reg={(r['task'],r['method'],r['seed']):r for r in reports}
    assert len(reports)==len(reg)==105
    for r in traces:
        assert r['n']==counts.loc[r['task'],'test']
        if r['mode']=='Native':
            assert r['method'] in MODELS[2:] and r['seed'] is None
        else:
            field={'Shared':'source_sha256','Adapted':'selected_sha256'}[r['mode']]
            assert reg[(r['task'],r['method'],r['seed'])][field]==r['source']
    for m in MODELS:
        for s in SEEDS:
            assert len({reg[t,m,s]['source_sha256']for t in counts.index})==1
    for m in MODELS:
        assert len({reg[t,m,s]['source_sha256']for t in counts.index for s in SEEDS})==3
    selected=[];runs=[];members=[];lead_rows=[];parts={k:[]for k in SPLITS}
    for t in counts.index:
        raw,errs=assemble(t,root,index,reg,selected,runs)
        sid=raw['sid']
        names=sorted(set(sid))
        for block,b in SPLITS.items():
            a=pd.DataFrame({k:mean_by_series(x[:,b],sid)for k,x in errs.items()},index=names)
            a.index.name='sid';a.insert(0,'task',t)
            parts[block].append(a.reset_index())
            for m in MODELS:
                for phase in ['Shared','Adapted']:
                    for s in SEEDS:
                        point=raw[f'{phase}|{m}|{s}'][:,b]
                        members.append(dict(task=t,period=block,model=m,mode=phase,seed=s,
                                            mase=mean_by_series(point,sid).mean()))
        _,inverse=np.unique(sid,return_inverse=True)
        weights=1./(len(names)*np.bincount(inverse)[inverse])
        assert np.isclose(weights.sum(),1.)
        leads={k:np.sum(np.abs(x)*weights[:,None],axis=0) for k,x in errs.items()}
        lead_rows.extend(dict(task=t,lead=j+1,**{k:v[j]for k,v in leads.items()})for j in range(48))
    lead=pd.DataFrame(lead_rows)
    save(lead,'forward_leads')
    save(pd.DataFrame(runs),'forward_runs')
    save(pd.DataFrame(selected),'forward_selection')
    save(pd.DataFrame(members),'forward_member_scores')
    save(counts.reset_index(),'forward_counts')
    totals=[];grouped=[];ranks=[];pairs=[];differences=[]
    for block,frames in parts.items():
        series=pd.concat(frames).set_index(['task','sid'])
        tasks=series.groupby(level='task').mean()
        assert series.shape==(4031,20) and len(tasks)==7 and len(index['future'])==17561
        if block=='full':
            save(series.reset_index(),'forward_series')
            np.testing.assert_allclose(lead.groupby('task').mean()[tasks.columns],tasks,rtol=2e-12,atol=1e-12)
            compare,leave=contrasts(tasks)
            save(pd.DataFrame(compare),'forward_contrasts')
            save(pd.DataFrame(leave),'forward_omissions')
        grouped.append(tasks.reset_index().assign(period=block))
        for name in tasks:
            task_loss=tasks[name].to_numpy()
            totals.append(dict(period=block,model=name,mean=task_loss.mean(),median=np.median(task_loss),
                              geometric=geometric(task_loss)))
        for kind,table in [('task',tasks),('series',series)]:
            for mode in ['Shared','Adapted','Corrected']:
                name=mode+' TSF'
                peers=[mode+' '+m for m in MODELS[1:]]
                native=['Native '+m for m in MODELS[2:]]
                for label,cand in [('three',peers[1:]),('four',peers),('native',native),
                                   ('all',peers+native+['Persistence','Seasonal'])]:
                    x=table[cand].min(axis=1)-table[name]
                    ranks.append(dict(period=block,level=kind,model=name,comparison=label,n=len(x),
                                      win=(x>EPS).sum(),tie=(x.abs()<=EPS).sum(),loss=(x<-EPS).sum()))
                targets=[(name,ref)for ref in peers+native+['Persistence','Seasonal']]
                if mode!='Shared':
                    prev='Adapted' if mode=='Corrected' else 'Shared'
                    targets.extend((mode+' '+m,prev+' '+m)for m in MODELS)
                for actual,ref in targets:
                    x=table[ref]-table[actual]
                    pairs.append(dict(period=block,level=kind,model=actual,reference=ref,n=len(x),
                                      win=(x>EPS).sum(),tie=(x.abs()<=EPS).sum(),loss=(x<-EPS).sum()))
                    if kind=='task':
                        differences.extend(dict(period=block,task=t,model=actual,reference=ref,delta=v)
                                           for t,v in x.items())
    flat=pd.concat(grouped)
    pivot=flat.set_index(['period','task'])
    np.testing.assert_allclose(pivot.loc['full'],.5*(pivot.loc['first']+pivot.loc['second']),rtol=1e-12)
    assert np.allclose(pivot.loc['first'][['Adapted '+m for m in MODELS]],
                       pivot.loc['first'][['Corrected '+m for m in MODELS]])
    save(flat,'forward_tasks')
    save(pd.DataFrame(totals),'forward_overall')
    save(pd.DataFrame(ranks),'forward_ranks')
    save(pd.DataFrame(pairs),'forward_pairs')
    save(pd.DataFrame(differences),'forward_differences')
