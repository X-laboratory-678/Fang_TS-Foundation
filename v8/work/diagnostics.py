"""Independent window-first cross-checks, block sensitivity, chronology and selection diagnostics."""
import hashlib
import io
import itertools
import json
import math

import numpy as np
import pandas as pd

from dataclasses import asdict
from protocol import DOMS, SEEDS
from prepare_inputs import signature

D=list(DOMS)
NB=[x for x in D if x!='mobility']
F=['Chronos-2','Moirai-2','TimesFM-2.5']
C=F[0]
PEERS=F+['Time-LLM','PatchTST','DLinear','Ridge','LSTM','Transformer','LightGBM','full50','shared','persistence','seasonal']


def training_table(records,runs,inputs):
    """Verify selection from validation logs and reconstruct planned optimizer counts."""
    rows=[]
    count={}
    for h in [3,24]:
        with np.load(inputs/'index'/f'sft_h{h}.npz',allow_pickle=False) as z:
            count[h]={d:int((z['d']==d).sum()) for d in D}
    for r in runs:
        m=records[r.name]
        assert m['recipe']==asdict(r),r.name
        if r.stage0:
            assert m['stage0_sha256']==records[r.stage0]['stage0_sha256'] and len(m['stage0_sha256'])==64
        if r.kind!='prior':
            assert len(m['ckpt_sha256'])==64
        included=[d for d in D if d!=r.exclude_domain]
        rec=dict(variant=r.kind,run=r.name,arch=r.arch,h=r.horizon,seed=r.seed,epochs=r.stage1_epochs,
                 excluded=r.exclude_domain,selection_domains=','.join(included) if r.kind!='prior' else '',
                 prior_windows=r.stage0_samples,prior_source=r.stage0,stage0_ckpt_sha=m['stage0_sha256'],
                 params=m['trainable_params'],batch=r.batch_size)
        if r.kind=='prior':
            rec.update(epochs=1,best_ep=1,fit_s=m['stage0_wall_min']*60,stage0_updates=math.ceil(r.stage0_samples/r.batch_size))
            rows.append(rec)
            continue
        hist=m['history']
        expected=[np.mean([e['val_dom'][d]for d in included])for e in hist]
        check(expected,[e['val_select']for e in hist],r.name,1e-11)
        assert len(hist)==r.stage1_epochs and int(np.argmin(expected)+1)==m['best_ep']
        assert [e['epoch'] for e in hist]==list(range(1,1+r.stage1_epochs))
        copies=1 if r.no_cpsc else 3
        n=sum(min(4500,count[r.horizon][d]*copies)for d in included)
        replay=int(round(n*r.replay_frac/(1-r.replay_frac)))
        rec.update(best_ep=m['best_ep'],fit_s=m['wall_minutes']*60,
                   ckpt_sha=m['ckpt_sha256'],mase=np.mean(list(m['check_dom_mase'].values())),
                   real_per_epoch=n,replay_per_epoch=replay,anchor_head=r.anchor_head,anchor_lora=r.anchor_lora,
                   shifted=(not r.no_cpsc and r.kind!='repeated'),active_gates=r.active_basis_k,
                   generic_prompt=r.blank_prompt,updates_per_epoch=math.ceil((n+replay)/r.batch_size),
                   stage0_updates=math.ceil(r.stage0_samples/r.batch_size) if r.stage0==r.name else 0)
        rows.append(rec)
    return rows


def readjson(p):return json.loads(p.read_text())
def load(f):
    with np.load(f,allow_pickle=False)as z:return {k:z[k]for k in z.files}
def zget(z,p):return load(io.BytesIO(z.read(p)))
def check(a,b,name,tol=1e-8):
    err=np.max(np.abs(np.asarray(a)-np.asarray(b)))
    assert np.isfinite(err) and err<tol,(name,err);return err
def runname(kind,h,s):return f'{"llama" if kind=="direct" else kind}_v25_h{h}_s{s}'
def timestamps(sid,o,h):
    return set((a,int(b)+t)for a,b in zip(sid,o)for t in range(h))
def recompute_folds(sids,orig,indices,h):
    """Independent construction for regular 3-block folds in the data. Does not call the author's code."""
    for block in range(3):
        fit=[]; val=[]
        for sid0 in np.unique(sids[indices]):
            same=indices[sids[indices]==sid0]; same=same[np.argsort(orig[same],kind='stable')]
            if len(same)<3:
                fit.extend(same);continue
            a,b=[round(len(same)*v/3)for v in [block,block+1]]
            test=same[a:b]
            keep=same[(orig[same]+h<=orig[test].min())|(orig[same]>=orig[test].max()+h)]
            if len(keep):fit.extend(keep);val.extend(test)
        if len(fit)>=max(4,len(indices)//5) and len(val)>=2:
            yield block+1,np.array(fit),np.array(val)

def supplement(direct,scales,inputs,A,W,guard):
    """Compute all panels again using a separate, vectorized route from the same records."""
    def path(name):
        return inputs/'predictions'/name
    def src(name):
        return pd.read_csv(A/(name+'.csv'))
    def write(data,name):
        return pd.DataFrame(data).to_csv(A/(name+'.csv'),index=False,float_format='%.11g')
    archive=inputs/'index'
    index=json.loads((archive/'fingerprints.json').read_text())
    folds=[];separation=[];eff=[];diag=[];changes=[];ranks=[];small_signal=[]
    coverage=[];shape=[];bike=[];checkperiod=[];forecast_labels=[];leadall=[];units=[];strict_tests=[]
    selection_rows=[];time_grid=[]
    for h in (3,24):
        blocks=[zget(direct,f'joined/{d}_h{h}.npz')for d in D]
        def cat(k):return np.concatenate([b[k]for b in blocks])
        y=cat('truth');hist=cat('history');sid=cat('series');ids=cat('ids');orig=cat('origin');u=cat('unit')
        dom=np.concatenate([np.full(len(b['series']),d)for d,b in zip(D,blocks)])
        sm=np.array([scales[v]['sm']for v in sid])
        assert len(np.unique(ids))==len(y) and len(np.unique(sid))==42 and np.all(sm>0)
        def readq(file):
            z=load(file)
            assert np.array_equal(dom,z['d']) and np.array_equal(sid,z['sid']),file
            assert np.array_equal(ids,z['ids']) and np.array_equal(orig,z['origin'])
            q=z['y_q'].astype('float64')
            assert q.shape==(*y.shape,5)and np.isfinite(q).all()
            return q
        def series(loss,mask=None):
            if mask is None:mask=np.ones(len(y),bool)
            return pd.Series(loss[mask]).groupby([dom[mask],sid[mask]]).mean().rename_axis(['d','series'])
        def metric(p,mask=None):return series(abs(p-y).mean(1)/sm,mask)
        def macro(p):return metric(p).groupby(level=0).mean().mean()
        def scores(t):
            dd=t.groupby(level=0).mean()
            return dict(mase=dd.mean(),mase_nobike5=dd.loc[NB].mean(),eq42_mase=t.mean())
        q={}
        for kind in ['direct','small']:
            for s in SEEDS:
                rn=runname(kind,h,s);r=path(rn)
                q[f'{kind}_{s}']=readq(r/'test_stage1.npz')
            q['ensemble' if kind=='direct' else 'small_ensemble']=np.mean([q[f'{kind}_{s}']for s in SEEDS],axis=0)
        pred={k:v[:,:,2]for k,v in q.items()}
        pred.update({k:cat(k)for k in PEERS})
        assert all(np.isfinite(v).all() and v.shape==y.shape for v in pred.values())
        ser=pd.DataFrame({k:metric(p)for k,p in pred.items()})
        strict=pd.DataFrame({k:metric(p,cat('history_inside'))for k,p in pred.items()})
        for frame in [ser,strict]:
            for k in ['direct','small']:frame[k]=frame[[f'{k}_{s}'for s in SEEDS]].mean(axis=1)
        ds=ser.groupby(level=0).mean()
        table=src('overall').query('h == @h').set_index('method')
        for k in ser:
            data=scores(ser[k]);data['inside_mase']=scores(strict[k])['mase']
            for col,value in data.items():check(value,table.loc[k,col],(h,k,col))
        # Circular block bootstrap for the one-series bicycle domain, holding the trained models fixed.
        # Other domains resample whole series. This is a sensitivity analysis.
        ib=np.flatnonzero(dom=='mobility'); ib=ib[np.argsort(orig[ib])]
        scale=sm[ib[0]];assert len(np.unique(sid[ib]))==1
        bike_err=(np.abs(pred[C][ib]-y[ib])-np.abs(pred['ensemble'][ib]-y[ib])).mean(1)
        gain=ser[C]-ser.ensemble
        for block in [7,14,28]:
            rng=np.random.default_rng(20261219+block+h)
            ns=30000;n=len(ib)
            bb=np.zeros(ns)
            for start in range(0,ns,1000):
                inds=(rng.integers(0,n,(1000,(n+block-1)//block,1))+np.arange(block))%n
                bb[start:start+1000]=bike_err[inds.reshape(1000,-1)[:,:n]].mean(1)
            smp=bb/scale
            for d in NB:
                v=gain.loc[d].to_numpy();smp+=rng.choice(v,(ns,len(v)),replace=True).mean(1)
            lo,hi=np.quantile(smp/6,[.025,.975]);blo,bhi=np.quantile(bb,[.025,.975])
            bike.append(dict(h=h,block_origins=block,replicates=ns,bike_n=n,bike_MAE_difference=bike_err.mean(),bike_lo=blo,bike_hi=bhi,macro6_MASE_difference=gain.groupby(level=0).mean().mean(),macro6_lo=lo,macro6_hi=hi,
                 bike_share_of_net_macro_gain=gain.loc['mobility'].mean()/gain.groupby(level=0).mean().sum()))
        for group in ['six','nonbike','series42','strict']+['drop_'+d for d in D]:
            vals=ds.mean() if group=='six' else (ds.loc[NB].mean() if group=='nonbike' else (ser.mean() if group=='series42' else (strict.groupby(level=0).mean().mean() if group=='strict' else ds.drop(index=group[5:]).mean())))
            for k in ['ensemble','direct']+[f'direct_{s}'for s in SEEDS]:
                changes.append(dict(h=h,aggregation=group,model=k,score=vals[k],c2=vals[C],rel_drop_pct=100*(1-vals[k]/vals[C]),m2=vals[F[1]],tf=vals[F[2]]))
        for peer in F+['Time-LLM','PatchTST','small_ensemble','full50']:
            ranks.append(dict(h=h,peer=peer,domain_wins=int((ds.ensemble<ds[peer]).sum()),series_wins=int((ser.ensemble<ser[peer]).sum()),window_wins=int((abs(pred['ensemble']-y).mean(1)<abs(pred[peer]-y).mean(1)).sum()),window_n=len(y),direct_domain_wins=int((ds.direct<ds[peer]).sum()),direct_series_wins=int((ser.direct<ser[peer]).sum())))
        bylead={}
        for k in ['ensemble']+F+['Time-LLM','small_ensemble','full50']+[f'direct_{s}'for s in SEEDS]:
            t=pd.DataFrame(abs(pred[k]-y)/sm[:,None]).groupby([dom,sid]).mean().groupby(level=0).mean()
            bylead[k]=t.mean().values
            leadall.extend(dict(h=h,lead=j+1,model=k,six=t[j].mean(),nonbike=t[j].loc[NB].mean(),**t[j].to_dict())for j in range(h))
        lead=pd.DataFrame(bylead)
        for k in ['ensemble',*F]:
            check(lead[k].mean(),ds[k].mean(),k)
        unitm=pd.DataFrame({k:pd.Series(abs(pred[k]-y).mean(1)).groupby([dom,u,sid]).mean().groupby(level=[0,1]).mean() for k in ['ensemble']+F+['Time-LLM','small_ensemble']}).rename_axis(['d','unit'])
        unitm['win_vs_3']=unitm.ensemble<unitm[F].min(axis=1)
        unitm['win_vs_C2']=unitm.ensemble<unitm[C]
        unitm['margin_to_best_peer']=unitm[F].min(axis=1)-unitm.ensemble
        units.append(unitm.reset_index().assign(h=h))
        varying=np.ptp(y,axis=1)>=1e-8
        nn=hist.min(1)>=0
        for k in ['ensemble','direct_11','direct_29','direct_47',C,'full50','shared']:
            p=pred[k];flat=np.ptp(p,axis=1)<1e-8
            for label,idx in [('all',dom!=''),('non_retail',dom!='retail')]+[(d,dom==d)for d in D]:
                m=idx&varying;nq=q.get(k)
                row=dict(h=h,group=label,method=k,n=idx.sum(),varying=m.sum(),flat_on_varying=(flat&m).sum(),flat_zero_on_varying=(m&flat&(np.abs(p).max(1)<1e-8)).sum(),nonneg_history=nn[idx].sum(),negative_medians=(p[idx]<0).sum(),neg_median_nonneg_hist=(p[idx&nn]<0).sum(),flat_all=(flat&idx).sum(),point_n=y[idx].size)
                tvp=np.abs(np.diff(p,axis=1)).sum(1)
                tvy=np.abs(np.diff(y,axis=1)).sum(1)
                low=m & (tvp<=0.1*tvy)
                shape.append(dict(h=h,method=k,group=label,n_vary=m.sum(),n_flat=(flat&m).sum(),n_low=low.sum(),median_tv_fraction=np.median(tvp[m]/tvy[m])))
                if nq is not None:
                    row.update(crossings=(np.diff(nq[idx],axis=2)<0).any(2).sum(),ties=(np.diff(nq[idx],axis=2)==0).any(2).sum(),negQ10=(nq[idx,:,0]<0).sum(),negQ10_nonneg_hist=(nq[idx&nn,:,0]<0).sum(),coverage=((y[idx]>=nq[idx,:,0])&(y[idx]<=nq[idx,:,4])).mean())
                diag.append(row)
        for kind,keys in [('ensemble',['ensemble']),('single_run_mean',[f'direct_{s}' for s in SEEDS])]:
            tmp=pd.DataFrame(diag)
            domcov=tmp[(tmp.h==h)&(tmp.method.isin(keys))&(tmp.group.isin(D))].groupby('group').coverage.mean()
            pcov=tmp[(tmp.h==h)&(tmp.method.isin(keys))&(tmp.group=='all')].coverage.mean()
            coverage.append(dict(h=h,method=kind,domain_macro=domcov.mean(),all_points=pcov,**domcov.to_dict()))
        for idxname,sub in [('ensemble',['ensemble']),('singles',[f'direct_{s}'for s in SEEDS])]:
            for d in D:
                for j in np.unique(u[dom==d]):
                    ii=(dom==d)&(u==j)
                    forecast_labels.append(dict(h=h,group=idxname,d=d,unit=j,n=ii.sum(),n_nonneg=nn[ii].sum(),n_negative_targets=(y[ii]<0).sum(),n_negative_medians=sum((pred[k][ii]<0).sum() for k in sub)))
        if h==24:
            m=varying&(dom=='retail')&(np.ptp(pred['ensemble'],axis=1)<1e-8)
            for j in np.flatnonzero(m):
                small_signal.append(dict(id=ids[j],n0=(y[j]==0).sum(),median_truth=np.median(y[j]),max_truth=y[j].max(),forecast=pred['ensemble'][j,0],mae=abs(pred['ensemble'][j]-y[j]).mean(),c2=abs(pred[C][j]-y[j]).mean()))
        # Audit temporal labels (unshifted calendar). Test labels are zero-based forecast origins.
        phase={p:load(archive/f'{p}_h{h}.npz')for p in ['sft','preference_train','validation']}
        for phase_name,bb in phase.items():
            for k in ('sid','d','w','o'):
                assert signature(bb[k]) == index[f'{phase_name}_h{h}.npz'][k]
        phase['test']=dict(sid=sid,d=dom,w=ids,o=orig)
        for s0 in sorted(set(sid)):
            prev=-1
            for phase_name,g in phase.items():
                points=np.sort(g['o'][g['sid']==s0])
                assert len(points)>0 and len(set(points))==len(points)
                assert points.min()>=prev
                prev=points.max()+h
                time_grid.append(dict(h=h,sid=s0,phase=phase_name,origins=len(points),
                                  first=int(points.min()),last=int(points.max()),end_exclusive=int(prev),
                                  min_gap=int(np.diff(points).min()) if len(points)>1 else None))
            i=sid==s0
            assert np.diff(np.sort(orig[i])).min()>=h
        phsets={}
        for p,z in phase.items():
            phsets[p]=timestamps(z['sid'],z['o'],h)
            for dn in D:
                ix=z['d']==dn
                if p=='sft':
                    n=ix.sum();eff.append(dict(h=h,d=dn,sft=n,no_cpsc_real=min(4500,n),cpsc_real=min(4500,n*3)))
        phase_orig=phase['sft']
        shifted=phsets['sft'].copy()
        for step in [1,2]:
            shifted.update(timestamps(phase_orig['sid'],phase_orig['o']-step,h))
        for p in ['preference_train','validation','test']:
            inter=len(shifted & phsets[p])
            checkperiod.append(dict(h=h,earlier='sft_incl_shifts',later=p,common_targets=inter))
            assert not inter
        for a,b in itertools.combinations(phsets,2):
            i=phsets[a]&phsets[b]
            separation.append(dict(h=h,earlier=a,later=b,earlier_targets=len(phsets[a]),later_targets=len(phsets[b]),earlier_windows=len(phase[a]['sid']),later_windows=len(phase[b]['sid']),common_targets=len(i)))
            assert not i
        pref=phase['preference_train']
        s2=W/'stage2_v25'/f'h{h}'; summary=readjson(s2/f'stage2_v25_h{h}_summary.json')
        for s in SEEDS:
            for K in [50,512]:
                for d in D:
                    selection=np.array(sorted(np.flatnonzero(pref['d']==d),key=lambda j:hashlib.sha256(f'{s}/{pref["w"][j]}'.encode()).hexdigest())[:K])
                    assert len(selection)==K
                    selection_rows.extend(dict(h=h,seed=s,K=K,d=d,rank=rank,window=pref['w'][i])for rank,i in enumerate(selection,1))
                    cv=list(recompute_folds(pref['sid'],pref['o'],selection,h))
                    a=summary['runs'][runname('direct',h,s)]['arms']
                    for mode in ['sft','igatpa']:
                        assert a[f'k{K}_{mode}']['domains'][d]['n_folds']==len(cv)>0
                    for fi,tr,va in cv:
                        fit_ts=timestamps(pref['sid'][tr],pref['o'][tr],h)
                        val_ts=timestamps(pref['sid'][va],pref['o'][va],h)
                        use_later=any((pref['o'][tr][pref['sid'][tr]==i]>pref['o'][va][pref['sid'][va]==i].max()).any() for i in set(pref['sid'][va]))
                        folds.append(dict(h=h,seed=s,K=K,d=d,fold=fi,n_fit=len(tr),n_val=len(va),target_overlap=len(fit_ts&val_ts),future_fit_within_series=use_later,repeated_validation_target_slots=len(va)*h-len(val_ts)))
                        assert not fit_ts&val_ts
    summary=pd.DataFrame(folds)
    assert len(summary)==213 and summary.target_overlap.sum()==0
    assert len(guard)==144
    folds_per_group=summary.groupby(['h','seed','K','d']).size()
    for entry in guard:
        key=(entry['h'],entry['seed'],entry['n_total'],entry['d'])
        assert folds_per_group[key]==entry['n_valid_folds'] and entry['shared_target_ts']==0
    for name,rows in [
        ('bike_block_sensitivity',bike), ('output_sign',forecast_labels),
        ('coverage_weighting',coverage), ('shape_audit',shape),
        ('augmented_separation',checkperiod), ('unit_table',pd.concat(units)),
        ('interval_dynamics',diag), ('rank_counts',ranks), ('summary_sensitivity',changes),
        ('cv_replay',folds), ('cv_support',selection_rows), ('temporal_overlap',separation),
        ('training_windows',eff), ('varying_retail_constant_predictions',small_signal),
        ('audit_leads',leadall), ('phase_boundaries',time_grid)
    ]:
        write(rows,name)
