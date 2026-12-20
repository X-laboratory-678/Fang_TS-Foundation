"""Recalculate all supplementary ranks and effect sizes from retained forecast records.

The public records for extra series contain per-origin absolute errors, not provider
histories. For the primary tasks, read the original outcomes in the evidence archive.
Unrounded absolute errors are averaged over origins, then series, then domains.
"""
from pathlib import Path
import sys,io,zipfile,hashlib,json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from primary import WORK, ARCHIVE, FOUNDATION, PANEL, PEERS, DOMS, SEEDS, TAGS, original, simple, check_fit
EXT=WORK/'inputs/extension'
TOL=1e-12
AGGREGATIONS=('domain','series','unit','lead','domain_lead')
PLANS=('TSF','TSF Capped','TSF Expanded')
def opponents(model):
    sets={'three':FOUNDATION,'all13':PANEL}
    if model!='TSF':
        tier=model.split()[-1]
        adj=tuple(k+' '+tier for k in FOUNDATION+('Small','Persistence'))
        sets.update(matched3=adj[:3],matched5=adj,expanded_panel=PANEL+adj,
                    plus_auxiliaries=PANEL+adj+('Temporal only','Context only','Local only'))
    return sets

def summarize(p,levels,names,models,sets):
    # Every grouping is evaluated separately. Ties contribute to the denominator.
    wins=[];pairs=[];desc=[]
    for level in levels:
        df=levels[level]
        for k in models:
            for group,keys in sets(k).items():
                assert len(set(keys))==len(keys) and k not in keys and set(keys)<=set(df)
                m=df.loc[:,list(keys)]
                assert np.isfinite(m.to_numpy()).all()
                opponent=m.min(axis=1)
                v=opponent-df[k]
                wins.append(dict(**p,level=level,model=k,comparison=group,n=len(v),win=int((v>TOL).sum()),
                            tie=int((np.abs(v)<=TOL).sum()),loss=int((v< -TOL).sum()),
                            mean_rank=1+float(m.lt(df[k]-TOL,axis=0).sum(1).mean())))
                if group in ('all13','matched5','matched4','three'):
                    for key,c,b,who in zip(v.index,df[k],opponent,m.idxmin(1)):
                        desc.append(dict(**p,level=level,model=k,comparison=group,
                            cell='|'.join(str(z)for z in key)if isinstance(key,tuple)else str(key),
                            value=c,best=who,best_error=b,margin=b-c,outcome='win'if b-c>TOL else 'loss'if c-b>TOL else 'tie'))
            for cmp in names:
                if cmp==k:continue
                v=df[cmp]-df[k]
                pairs.append(dict(**p,level=level,model=k,comparator=cmp,n=len(v),
                      win=int((v>TOL).sum()),tie=int((np.abs(v)<=TOL).sum()),loss=int((v< -TOL).sum())))
    return wins,pairs,desc

def read_errors(group,h,source):
    meta=('w','sid','d','sm','unit')
    with np.load(source,allow_pickle=False)as z:
        a={k:z[k]for k in meta}
        pred={k:z[k]for k in z.files if k not in meta}
    if group=='original':
        q,base=original(h,targets=True)
        simple(q,base,h)
        assert all(np.array_equal(q[k],a[k]) for k in meta)
        for name,value in base.items():
            if name in pred:assert np.allclose(pred[name],value,rtol=0,atol=1e-12)
            pred[name]=value
        pred={k:np.abs(value-q['y'])for k,value in pred.items()}
    assert len(set(a['w']))==len(a['sid']) and np.all(a['sm']>0)
    assert all(np.isfinite(v).all()and (v>=0).all() and v.shape==(len(a['w']),h) for v in pred.values())
    assert len(a['w'])=={('original',3):3000,('original',24):2093,('additional',3):1500,('additional',24):1072}[group,h]
    return a,pred

def aggregate_primary(a,errors):
    nd,si,unit=a['d'],a['sid'],a['unit']
    rows=[];leads=[];groups=sorted(set(nd))
    names=sorted(errors)
    stack=np.stack([errors[k]for k in names],axis=2)
    for d in groups:
        lead=[]
        for sid in sorted(set(si[nd==d])):
            ii=si==sid
            assert len(set(nd[ii]))==1 and len(set(unit[ii]))==1 and len(set(a['sm'][ii]))==1
            scale=float(a['sm'][ii][0])
            native=stack[ii].mean(0)
            lead.append(native/scale)
            rows.append(dict(d=d,unit=unit[ii][0],sid=sid,n=int(ii.sum()),scale=scale,**dict(zip(names,native.mean(0)))))
        leads.extend(dict(d=d,lead=j+1,**dict(zip(names,r)))for j,r in enumerate(np.mean(lead,0)))
    t=pd.DataFrame(rows)
    series=t.set_index(['d','sid'])[names].div(t.scale.to_numpy(),axis='index')
    lad=pd.DataFrame(leads).set_index(['d','lead'])
    levels=dict(domain=series.groupby(level='d').mean(),series=series,
             unit=t.groupby(['d','unit'])[names].mean(),lead=lad.groupby(level='lead').mean(),domain_lead=lad)
    assert np.allclose(levels['lead'].mean(),levels['domain'].mean(),atol=1e-12,rtol=0)
    return levels,names

def intervals(v,groups,primary='TSF Expanded',seed=20261217,b=10000):
    # Resample whole series within each domain. Reuse indices for every paired comparison.
    names=[k for k in v if k!=primary]
    diff=v[names].sub(v[primary],axis=0)
    rng=np.random.default_rng(seed)
    draws=np.zeros((b,len(names)))
    for d in groups:
        z=diff.loc[d].to_numpy()
        n=len(z)
        choices=rng.integers(0,n,(b,n))
        sample_counts=np.bincount((choices+n*np.arange(b)[:,None]).ravel(),minlength=b*n).reshape(b,n)
        draws+=(sample_counts@z)/n/len(groups)
    point=diff.groupby(level=0).mean().mean()
    low,high=np.quantile(draws,[.025,.975],axis=0)
    return [dict(model=primary,comparator=k,delta=point[k],low=low[j],high=high[j])for j,k in enumerate(names)]

def add_summary(tables,save):
    for name,tt in tables.items():
        df=pd.concat(tt,ignore_index=True)
        if name in ('ranks','pairs'):
            assert (df.win+df.loss+df.tie==df.n).all()
            grouping=[k for k in df.columns if k not in ('h','n','win','loss','tie','mean_rank')]
            totals=df.groupby(grouping,as_index=False)[['n','win','tie','loss']].sum()
            totals['h']=0
            if 'mean_rank' in df:
                r=df.assign(total=df.mean_rank*df.n).groupby(grouping,as_index=False).total.sum()
                totals['mean_rank']=r.total/totals.n
            df=pd.concat([df,totals],ignore_index=True)
        save(df,'extension_'+name)

def primary_tables(save,root=EXT,groups=('original','additional')):
    tables={name:[]for name in ('ranks','pairs','margins','overall','intervals',*AGGREGATIONS)}
    save(pd.DataFrame(check_fit(root/'fit')),'extension_weights')
    tested={}
    for group in groups:
        for h in (3,24):
            a,err=read_errors(group,h,root/f'{group}_h{h}.npz')
            ids=set(a['sid'])
            assert len(ids)==(42 if group=='original'else 30)
            if h==3:tested[group]=ids
            assert ids==tested[group]
            levels,names=aggregate_primary(a,err)
            p=dict(cohort=group,h=h)
            counts=(6,42,14,h,6*h)if group=='original'else(3,30,3,h,3*h)
            assert tuple(len(levels[k]) for k in AGGREGATIONS)==counts
            for l,frame in levels.items():
                tables[l].append(frame.reset_index().assign(**p))
            for k,items in zip(('ranks','pairs','margins'),summarize(p,levels,names,PLANS,opponents)):
                tables[k].append(pd.DataFrame(items))
            d=levels['domain'];v=levels['series']
            f=pd.DataFrame({'macro':d.mean(),'equal_series':v.mean(),'mean_without_bike':d.drop(index='mobility',errors='ignore').mean()})
            tables['overall'].append(f.rename_axis('model').reset_index().assign(**p))
            for base in PLANS:
                for excluded in (['none','mobility']if group=='original'else ['none']):
                    z=v.drop(index=excluded,level=0,errors='ignore')
                    order=sorted(set(z.index.get_level_values(0)))
                    t=pd.DataFrame(intervals(z,order,base))
                    tables['intervals'].append(t.assign(excluded=excluded,**p))
    if len(tested)>1:assert not tested['original']&tested['additional']
    add_summary(tables,save)

def final_panel(save,root=EXT):
    """Separate, forward-locked 120-product experiment and 120-meter check."""
    from panel_predict import shift
    from panel_predict import calibrate
    estimates=[];record=[];cells=[];pairs=[];examples=[];summary=[]
    for h in (3,24):
        with np.load(root/f'block_h{h}.npz',allow_pickle=False)as v:
            k0=('w','sid','d','sm','unit','zero')
            a={k:v[k]for k in k0}
            errors={k:v[k]for k in v.files if k not in k0}
        assert len(set(a['w']))==1000 and len(set(a['sid']))==240 and len(errors)==57
        assert all(v.shape==(1000,h) and np.isfinite(v).all() and (v>=0).all()for v in errors.values())
        m=a['d']=='retail'
        with np.load(root/f'intercept_h{h}.npz',allow_pickle=False)as v:
            beta=calibrate(v['validation'],v['outcome'])
            assert abs(beta-float(v['beta']))<1e-10 and np.array_equal(v['product_ids'],a['w'][m])
            p=v['calibrated']
            assert p.shape==(m.sum(),h) and ((p>=0)&(p<=1)).all()
            estimates.append(dict(h=h,validation_origins=len(v['w']),beta=beta,positive_fraction=float(v['outcome'].mean()),
                validation_pre=float(v['validation'].mean()),validation_post=float(shift(v['validation'],beta).mean()),
                positive_predictions=int((p>.5).sum()),points=p.size,test_zero_fraction=float(a['zero'][m].mean()),
                all_zero_series=sum(a['zero'][a['sid']==k].all()for k in sorted(set(a['sid'][m]))),
                all_zero_origins=int(a['zero'][m].all(1).sum())))
        # The power results are unmodified by the retail correction.
        assert np.array_equal(errors['TSF Expanded'][~m],errors['TSF Expanded Count'][~m])
        for d in ('electricity','retail'):
            mask=a['d']==d
            assert int(mask.sum())==500 and len(set(a['sid'][mask]))==120
            err={k:v[mask]for k,v in errors.items()if d=='retail' or (' Count'not in k and k!='Count only')}
            level,names=aggregate_primary({k:v[mask]for k,v in a.items()},err)
            level={n:v for n,v in level.items() if n in ('series','lead','domain')}
            models=PLANS+(('TSF Expanded Count',)if d=='retail' else ())
            def groups(name):
                g=opponents(name.removesuffix(' Count'))
                g.pop('plus_auxiliaries',None)
                if name.endswith(' Count'):
                    g.update(count13=tuple(k+' Count' for k in PANEL),
                             matched_count=tuple(k+' Expanded Count'for k in FOUNDATION+('Small','Persistence')))
                return g
            key=dict(h=h,d=d)
            t,u,w=summarize(key,level,names,models,groups)
            record.extend(t);pairs.extend(u);examples.extend(w)
            for label,v in level.items():
                cells.append(v.reset_index().assign(h=h,d=d,level=label))
            for label in models:
                for r in intervals(level['series'],[d],label):
                    summary.append(dict(**key,**r,model_mase=level['domain'].loc[d,label],
                                        peer_mase=level['domain'].loc[d,r['comparator']]))
    save(pd.DataFrame(estimates),'product_occurrence')
    save(pd.DataFrame(summary),'product_intervals')
    save(pd.DataFrame(record),'product_ranks')
    save(pd.DataFrame(pairs),'product_pairs')
    save(pd.DataFrame(examples),'product_margins')
    save(pd.concat(cells,ignore_index=True),'product_cells')

def adaptive_points(root,w,task,save):
    """Verify update-budget records, selection, identity and alignment before evaluating."""
    expected=['TSF','Small',*FOUNDATION]
    hashes=json.loads((root/'target_fit.json').read_text())
    assert len(hashes)==len(expected)*len(SEEDS)*7
    out={};result=[];vis=[]
    with np.load(root/'target_512.npz',allow_pickle=False)as z:
        assert np.array_equal(z['w'],w)
        for name in expected:
            group=[]
            for seed in SEEDS:
                q=z[f'{name}|{seed}'].astype(float)
                assert q.shape==(len(w),24)and np.isfinite(q).all()
                group.append(q)
                out[f'{name} seed {seed}']=q
            out[name+' 512']=np.mean(group,axis=0)
    for rec in hashes:
        r=rec.copy()
        traces=r.pop('trace')
        key=r['task']
        seed=r['seed'];method=r['method']
        assert seed in SEEDS and method in expected and r['train']==512 and r['steps']==128 and r['batch']==16
        assert r['test']==sum(task==key)
        assert r['future']==hashlib.sha256(('\n'.join(w[task==key])+'\n').encode()).hexdigest()
        assert len(traces)==5 and [z['step']for z in traces]==[0,32,64,96,128]
        a=[v['val_mase']for v in traces]
        j=int(np.argmin(a))
        assert j==r['selected_epoch']
        for v in traces:vis.append(dict(method=method,task=key,seed=seed,**v))
        result.append(dict(**r,before=a[0],after=a[j]))
    table=pd.DataFrame(result)
    assert not table.duplicated(['method','task','seed']).any()
    assert table.groupby('task')[['support','calibration','future']].nunique().eq(1).all().all()
    assert table.groupby('seed').order.nunique().eq(1).all()
    save(table,'target_update_runs')
    save(pd.DataFrame(vis),'target_epochs')
    return out

def external_tables(save,root=EXT,include_adapt=True):
    import external
    grid=external.grid()
    weights=json.loads((root/'external_weights.json').read_text())
    rows=[]
    with np.load(root/'external_validation_loss.npz',allow_pickle=False)as rec:
        assert len(weights)==len(rec.files)==35
        for key,v in sorted(weights.items()):
            name,task=key.split('|')
            err=rec[key]
            assert err.shape==(len(grid),)and np.isfinite(err).all()
            j=int(np.argmin(err+.01*err[0]*(1-grid[:,0])**2))
            assert np.array_equal(grid[j],v)
            rows.append(dict(task=task,method=name,initial=err[0],best=err[j],trials=len(grid),**dict(zip(external.BRANCHES,v))))
    save(pd.DataFrame(rows),'target_weights')
    ranks=[];pairs=[];margins=[];detail=[];tables=[];overall=[];decisions=[];known=set()
    for cohort,n,s in [('external',1078,262),('extra',531,195)]:
        with np.load(root/f'{cohort}_fixed.npz',allow_pickle=False)as z:
            w,sid,task,sm=(z[k]for k in ('w','sid','task','sm'))
            pred={k:z[k]for k in z.files if k not in ('w','sid','task','sm')}
        assert len(set(sid))==s and len(set(w))==len(w)==n and not known&set(sid)
        assert np.isfinite(sm).all()and (sm>0).all()
        known.update(sid)
        if cohort=='external':
            with zipfile.ZipFile(ARCHIVE/'benchmark_controls_evidence.zip')as a:
                with np.load(io.BytesIO(a.read('wave2/gift_eval/targets_sealed.npz')),allow_pickle=False)as b:
                    for name,vec in zip(('w','sid','task','sm'),[w,sid,task,sm]):assert np.array_equal(b[name],vec)
                    y=b['y']
            if include_adapt:pred.update(adaptive_points(root,w,task,save))
            pred={k:np.abs(x-y)for k,x in pred.items()}
        assert all(x.shape==(n,24)and np.isfinite(x).all() and (x>=0).all() for x in pred.values())
        with np.load(root/f'{cohort}_decisions.npz',allow_pickle=False)as z:
            assert np.array_equal(z['w'],w)and np.array_equal(z['task'],task)
            for name in external.BASES:
                get=lambda suffix:z[name+'|'+suffix]
                alpha,beta,mass=get('net'),get('empirical'),get('mass')
                assert np.allclose(alpha.sum(1),1)and np.allclose(beta.sum(1),1)and (mass<=.35).all()
                for k in sorted(set(task)):
                    ix=task==k
                    decisions.append(dict(cohort=cohort,task=k,model=name,n=int(ix.sum()),constant=int(get('flat')[ix].sum()),
                         cumulative=int(get('cumulative')[ix].sum()),empirical_fraction=mass[ix].mean(),
                         **dict(zip(external.VIEWS,alpha[ix].mean(0)))))
        index=pd.DataFrame({k:v.mean(1)/sm for k,v in pred.items()})
        grp=index.groupby([task,sid]).mean().rename_axis(['task','sid'])
        per=grp.groupby(level=0).mean()
        for name,v in per.items():
            vals=v.to_numpy()
            overall.append(dict(cohort=cohort,model=name,n=len(vals),mean=vals.mean(),geometric=float(np.exp(np.log(vals).mean())),
                                median=np.median(vals),best_count=int((v<per[list(PANEL)].min(1)-TOL).sum())))
        targets=['TSF','TSF History']
        if cohort=='external':
            targets.append('TSF Prefix')
            if include_adapt:targets.append('TSF 512')
        def options(name):
            g={'all13':PANEL,'three':FOUNDATION}
            if name!='TSF':
                suffix=name.split(' ')[1]
                g['matched4']=tuple(k+' '+suffix for k in FOUNDATION+('Small',))
                g['matched3']=g['matched4'][:3]
            return g
        r,p,wins=summarize(dict(cohort=cohort),dict(task=per,series=grp),list(per),targets,options)
        ranks+=r;pairs+=p;margins+=wins
        tables.append(per.reset_index().assign(cohort=cohort))
        detail.append(grp.reset_index().assign(cohort=cohort))
    for name,table in [('tasks',pd.concat(tables,ignore_index=True)),('series',pd.concat(detail,ignore_index=True)),
                       ('ranks',pd.DataFrame(ranks)),('pairs',pd.DataFrame(pairs)),('margins',pd.DataFrame(margins)),
                       ('overall',pd.DataFrame(overall)),('decisions',pd.DataFrame(decisions))]:
        save(table,'target_'+name)
