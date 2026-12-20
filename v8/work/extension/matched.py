"""Re-evaluate point ensembles with symmetric replication across the neural baselines.

Each architecture contributes the arithmetic mean of three forecasts on identical
origins. Per-run averages and the error of a forecast average remain separate.
Run selection information and prediction hashes are checked before aggregation.
No models are fit here. Auxiliary weights are reconstructed from validation losses.
"""
import hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from primary import (WORK, ARCHIVE, FOUNDATION, DOMS, SEEDS, PANEL, TIERS,
                     TAGS, aligned, join, original, read, simple)
import readout
from report import (EXT, PLANS, TOL, AGGREGATIONS, add_summary, summarize, opponents,
                    aggregate_primary, adaptive_points, intervals)

MATCHED = WORK / 'inputs/matched'
REPEATS = FOUNDATION + ('DLinear', 'PatchTST', 'Transformer', 'LSTM')
POINT_MODELS = ('TSF', 'Small') + REPEATS + ('Time-LLM',)
ADAPTED = ('TSF', 'Small') + FOUNDATION


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def checkpoint_records(root, include_language):
    records = read(root / 'models.json')
    if include_language:
        records += read(root / 'language_runs.json')
    expected = set(POINT_MODELS[2:] if include_language else REPEATS)
    seen = set()
    runs, traces = [], []
    for rec in records:
        name, h, seed = rec['name'], rec['h'], rec['seed']
        ck = rec['sha']
        assert len(ck) == 64 and ck not in seen and int(ck, 16) > 0
        seen.add(ck)
        assert name in expected and h in (3, 24) and seed in SEEDS
        cfg = json.dumps(rec['cfg'], sort_keys=True)
        row = dict(model=name, h=h, seed=seed, config=cfg, selected=rec['steps'],
                   source_selection=rec['selection'], checkpoint=ck)
        if name == 'Time-LLM':
            assert not rec['test_scored'] and rec['n'] == {3: 384, 24: 368}[h]
            assert rec['trainable'] == {3: 140885995, 24: 140918272}[h]
            trace = rec['trace']
            assert [r['step'] for r in trace] == list(range(200, rec['executed'] + 1, 200))
            assert rec['steps'] == min(trace, key=lambda r: r['score'])['step']
            assert rec['executed'] == (min(5000, rec['steps'] + 1600) if seed==11 else 2200)
            assert rec['cfg']['learning_rate'] == .001
            row.update(seconds=rec['sec'], executed=rec['executed'], validation_origins=rec['n'])
            for result in trace:
                traces.append(dict(h=h, seed=seed, **result))
        runs.append(row)
    table = pd.DataFrame(runs)
    assert len(table) == len(expected)*6
    assert not table.duplicated(['model', 'h', 'seed']).any()
    assert table.groupby(['model', 'h']).config.nunique().eq(1).all()
    return table, pd.DataFrame(traces)


def select(root):
    """Replay the same movement penalty for candidate validation MAEs on each base."""
    weights = read(root / 'weights.json')
    rows = []
    with np.load(root / 'validation_loss.npz', allow_pickle=False) as f:
        assert len(f.files) == len(FOUNDATION)*len(TIERS)*2*len(DOMS)
        for key in sorted(f.files):
            h, tier, name, d = key.split('|')
            assert name in FOUNDATION and d in DOMS
            grid = readout.grid(d, tier)
            values = f[key]
            assert np.isfinite(values).all() and values.min() >= 0 and len(grid) == len(values)
            j = (values + .01*values[0]*(1-grid[:, 0])**2).argmin()
            assert np.array_equal(weights[f'{h}|{tier}|{name}'][d], grid[j])
            rows.append(dict(h=int(h[1:]), model=name, tier=tier, d=d,
                             before=values[0], after=values[j], n=len(grid), choice=j,
                             **dict(zip(readout.BASIS, grid[j]))))
    return weights, pd.DataFrame(rows)


def replace_peers(root, cohort, h, w, base, include_language):
    records = read_npz(root/f'{cohort}_h{h}.npz')
    assert np.array_equal(records.pop('w'), w)
    assert len(records) == len(REPEATS)*3
    if include_language:
        extra = read_npz(root/f'language_{cohort}_h{h}.npz')
        assert np.array_equal(extra.pop('w'), w) and len(extra) == 3
        records.update(extra)
    else:
        base.pop('Time-LLM', None)
    for name in REPEATS + (('Time-LLM',) if include_language else ()):
        pred = [records[f'{name}|{s}'] for s in SEEDS]
        assert all(p.shape == (len(w), h) and np.isfinite(p).all() for p in pred)
        np.testing.assert_array_equal(pred[0], base[name])
        base[name] = join(pred)
    return records


def main_points(root, h, weights, include_language):
    a, base = original(h, targets=True)
    simple(a, base, h)
    parts = replace_peers(root, 'original', h, a['w'], base, include_language)
    for model, architecture in [('TSF', 'llama'), ('Small', 'small')]:
        for s in SEEDS:
            p = WORK/'inputs/predictions'/f'{architecture}_v25_h{h}_s{s}'/'test_stage1.npz'
            parts[f'{model}|{s}'] = aligned(p, ['y_q'], a['w'])[0][:, :, 2]
        np.testing.assert_array_equal(join([parts[f'{model}|{s}'] for s in SEEDS]), base[model])
    aux = read_npz(root/f'branches_h{h}.npz')
    assert np.array_equal(aux.pop('w'), a['w'])
    retained = read_npz(EXT/f'original_h{h}.npz')
    for col in ['w', 'sid', 'sm', 'unit', 'd']:
        assert np.array_equal(retained[col], a[col])
    fixed = read(EXT/'fit/weights.json')
    # Recreate even the original control combinations, to check ancillary arrays.
    for tier in TIERS:
        for name in readout.MODELS:
            key = f'h{h}|{tier}|{name}'
            point = name+' '+TAGS[tier]
            seed11 = parts[f'{name}|11'] if name in FOUNDATION else base[name]
            rebuilt = readout.forecast(a['x'], a['d'], h, seed11, aux, fixed[key])
            np.testing.assert_allclose(rebuilt, retained[point], atol=1.e-9, rtol=1.e-12)
            if name in FOUNDATION:
                base[point] = readout.forecast(a['x'], a['d'], h, base[name], aux, weights[key])
            else:
                base[point] = retained[point]
    base['Context only'] = .5*(aux['dense']+aux['conv'])
    base['Temporal only'] = aux['temporal']
    base['Local only'] = np.where(np.isin(a['d'], ['environment','industrial'])[:,None],
                                  aux['state'], aux['temporal'])
    for label in ('Context only', 'Temporal only', 'Local only'):
        np.testing.assert_array_equal(base[label], retained[label])
    return a, base, parts


def aggregate_members(a, parts, h):
    result, _ = aggregate_primary(a, {k: np.abs(x.astype(float)-a['y']) for k,x in parts.items()})
    series = result['series'].reset_index().melt(id_vars=['d','sid'], var_name='run', value_name='mase')
    series[['model','seed']] = series.run.str.split('|', expand=True, regex=False)
    series['seed'] = series.seed.astype(int)
    series['h'] = h
    return series.drop(columns='run')


def summarize_members(frame, save):
    df = pd.concat(frame, ignore_index=True)
    save(df, 'matched_member_series')
    domain = df.groupby(['model', 'h', 'seed', 'd'], as_index=False).mase.mean()
    save(domain, 'matched_member_domain')
    macro = domain.groupby(['model', 'h', 'seed'], as_index=False).mase.mean()
    save(macro, 'matched_member_macro')
    parts = []
    for label, f, idx in [('macro', macro, ['h']), ('domain', domain, ['h', 'd']),
                          ('series', df, ['h', 'd', 'sid'])]:
        val = f.groupby([*idx, 'model']).mase.agg(['mean', 'std', 'count'])
        assert val['count'].eq(3).all()
        save(val.reset_index(), 'matched_run_mean_'+label)
        m = val['mean'].unstack('model')
        for h in (3,24):
            subset = m.loc[[h]]
            for name in m:
                if name == 'TSF': continue
                delta = subset[name]-subset['TSF']
                parts.append(dict(h=h, level=label, comparator=name, n=len(delta),
                                  win=int((delta>TOL).sum()), tie=int((delta.abs()<=TOL).sum()),
                                  loss=int((delta< -TOL).sum())))
    save(pd.DataFrame(parts), 'matched_run_mean_wins')


def primary_tables(save, root=MATCHED, include_language=True):
    weights, grid = select(root)
    save(grid, 'matched_weights')
    runs, traces = checkpoint_records(root, include_language)
    save(runs, 'matched_checkpoints')
    if len(traces): save(traces, 'matched_language_epochs')
    tables = {name:[] for name in ('ranks','pairs','margins','overall','intervals',*AGGREGATIONS)}
    robust = {}
    members, sensitivity, profile, slices, differences, shapes, paths = [], [], [], [], [], [], []
    def sets(name):
        options = opponents(name)
        if not include_language:
            options = {k:v for k,v in options.items() if 'Time-LLM' not in v}
        return options
    for h in (3,24):
        a, points, parts = main_points(root, h, weights, include_language)
        assert len(points) == (29 if include_language else 28)
        members.append(aggregate_members(a, parts, h))
        errors = {k:np.abs(z-a['y']) for k,z in points.items()}
        levels, names = aggregate_primary(a, errors)
        assert tuple(len(levels[k]) for k in AGGREGATIONS) == (6,42,14,h,h*6)
        from robustness import audit
        for key,rows in audit(a,h,points,levels,errors,ARCHIVE,DOMS,names,[m for m in PANEL if m in points]).items():
            robust.setdefault(key,[]).extend(rows)
        for level, frame in levels.items():
            tables[level].append(frame.reset_index().assign(h=h))
        rows = summarize(dict(h=h), levels, names, PLANS, sets)
        for k, block in zip(('ranks','pairs','margins'), rows):
            tables[k].append(pd.DataFrame(block))
        domains, series = levels['domain'], levels['series']
        overall = pd.DataFrame(dict(macro=domains.mean(), equal_series=series.mean(),
                                     without_bike=domains.drop(index='mobility').mean()))
        tables['overall'].append(overall.rename_axis('model').reset_index().assign(h=h))
        for name in PLANS:
            for excluded in ('none','mobility'):
                z = series.drop(index=excluded, level=0, errors='ignore')
                order = sorted(set(z.index.get_level_values(0)))
                rows = pd.DataFrame(intervals(z, order, name))
                tables['intervals'].append(rows.assign(h=h, excluded=excluded))
        for key in ['none',*DOMS]:
            rem = domains.drop(index=key, errors='ignore').mean()
            sensitivity.append(dict(h=h, excluded=key, tsf=rem['TSF'], chronos=rem['Chronos-2'],
                                    relative=100*(1-rem['TSF']/rem['Chronos-2'])))
        for k in points:
            p = points[k]
            if h==24:
                z = levels['lead'][k].to_numpy()
                slices.append(dict(model=k, first=z[:12].mean(), last=z[12:].mean(),
                                   lead_wins=int((z>levels['lead']['TSF'].to_numpy()+TOL).sum())))
            for group in ('all','non_retail',*DOMS):
                sample = (a['d']!='') if group=='all' else (a['d']!='retail') if group=='non_retail' else a['d']==group
                m = sample & (np.ptp(a['y'],axis=1)>=1.e-8)
                nonnegative = sample & (a['x'].min(1)>=0)
                flat = np.ptp(p,axis=1)<1.e-8
                tv = np.abs(np.diff(p,axis=1)).sum(1)
                obs = np.abs(np.diff(a['y'],axis=1)).sum(1)
                shapes.append(dict(h=h,model=k,group=group,n=int(sample.sum()),n_vary=int(m.sum()),
                        n_flat=int((flat&m).sum()),n_low=int((m&(tv<=.1*obs)).sum()),
                        n_zero=int((m&flat&(np.abs(p).max(1)<1e-8)).sum()),n_nn=int(nonnegative.sum()),
                        neg_nn=int((p[nonnegative]<0).sum()),neg=int((p[sample]<0).sum())))
            for d in DOMS:
                mask = a['d']==d
                varying = np.ptp(a['y'],axis=1)>=1e-8
                seq = a['sid'][mask]
                delta = np.abs(np.diff(p,axis=1)-np.diff(a['y'],axis=1)).mean(1)
                if d in ('mobility','electricity','environment','retail'):
                    mae = np.mean([errors[k][a['sid']==s].mean() for s in sorted(set(seq))])
                    change = np.mean([delta[a['sid']==s].mean() for s in sorted(set(seq))])
                else:
                    mae = change = np.nan
                margin = errors[k].mean(1)-errors['TSF'].mean(1)
                profile.append(dict(model=k,h=h,d=d,n=int(mask.sum()),mae=mae,delta_mae=change,
                                    tsf_lower=int((margin[mask]>TOL).sum()),
                                    tied=int((np.abs(margin[mask])<=TOL).sum()),
                                    varied=int((mask & varying).sum()),
                                    flat=int((mask & varying & (np.ptp(p,axis=1)<1e-8)).sum())))
        if h==24:
            # Fixed v7 illustrations. Never select a new origin by comparing the new forecasts.
            for d, j in [('electricity',261),('environment',338),('industrial',449),('mobility',123)]:
                i=np.flatnonzero(a['d']==d)[j]
                for step in range(h):
                    paths.append(dict(d=d,window=a['w'][i],sid=a['sid'][i],lead=step+1,
                            truth=a['y'][i,step],tsf=points['TSF'][i,step],peer=points['Chronos-2'][i,step]))
            for s in sorted(set(a['sid'])):
                ix = a['sid']==s
                for k in FOUNDATION:
                    margins = errors[k][ix].mean(1)-errors['TSF'][ix].mean(1)
                    differences.append(dict(sid=s, model=k, n=int(ix.sum()),
                                            lower=int((margins>TOL).sum()), tie=int((np.abs(margins)<=TOL).sum()),
                                            tsf=errors['TSF'][ix].mean(), peer=errors[k][ix].mean()))
    add_summary(tables, lambda df,k:save(df,k.replace('extension_','matched_')))
    for key,records in robust.items():save(pd.DataFrame(records),'matched_'+key)
    summarize_members(members,save)
    for f,rows in [('sensitivity',sensitivity),('profile',profile),('halves',slices),
                   ('examples',differences),('shapes',shapes),('paths',paths)]:
        save(pd.DataFrame(rows), 'matched_'+f)


def verify_earlier(root, w, task, save):
    """Compare support identifiers with the first experiment and the source checkpoints."""
    t = pd.read_csv(root/'target_boundaries.csv')
    assert len(t)==t.sid.nunique()==262
    assert (t.training_end<=t.common_end).all() and (t.common_end<=t.test_start).all()
    assert t.groupby('task').common_calendar_cut.nunique().eq(1).all()
    assert len(t.task.unique())==7 and t.calibration.sum()==1102
    t['usable'] = t.starts>0
    t['validation_series'] = t.calibration>0
    tasks = t.groupby('task').agg(series=('sid','size'), cutoff=('common_calendar_cut','first'),
            eligible=('usable','sum'), starts=('starts','sum'), calibration=('calibration','sum'),
            calibration_series=('validation_series','sum'), period=('period','first'))
    tasks['origins'] = pd.Series(task).value_counts()
    tasks['support'] = 512
    assert tasks.starts.ge(512).all() and tasks.origins.sum()==len(w)
    save(tasks.reset_index(), 'matched_earlier_data')
    old = {(r['task'], r['seed'], r['method']):r for r in read(EXT/'target_fit.json')}
    src = {(x['name'], x['seed']):x['sha'] for x in read(root/'models.json') if x['h']==24}
    training = read(WORK/'inputs/index/training.json')
    for s in SEEDS:
        for name,arch in [('TSF','llama'),('Small','small')]:
            src[name,s] = training[f'{arch}_v25_h24_s{s}']['ckpt_sha256']
    fixed, fresh = read_npz(EXT/'target_512.npz'), read_npz(root/'target_512.npz')
    reused = set()
    for r in read(root/'target_fit.json'):
        method, seed, key = r['method'], r['seed'], r['task']
        assert r['source_sha256']==src[method,seed]
        other = old[key,seed,method]
        assert all(r[t]==other[t] for t in ['support','calibration','future','order','train','validation',
                                           'test','batch','steps','trainable','rates'])
        assert r['validation']==tasks.loc[key,'calibration']
        if method in ('TSF','Small') or seed==11:
            assert r==other
            reused.add(f'{method}|{seed}')
        else:
            assert r['source_sha256']!=other['source_sha256']==src[method,11]
    assert len(reused)==9
    for name in reused:
        np.testing.assert_array_equal(fresh[name], fixed[name])
    return adaptive_points(root, w, task, lambda t,k:save(t,'matched_'+k))


def external_intervals(series, names, draws=10000):
    """Fixed task set. Resample whole series within tasks, keeping forecasts paired."""
    rng = np.random.default_rng(20261217)
    simulations, observed = [], []
    for task in sorted(set(series.index.get_level_values(0))):
        block = series.loc[task, names].to_numpy()
        n = len(block)
        idx = rng.integers(0,n,(draws,n)) + n*np.arange(draws)[:,None]
        counts = np.bincount(idx.ravel(),minlength=draws*n).reshape(draws,n)
        simulations.append((counts@block)/n)
        observed.append(block.mean(0))
    sample = np.stack(simulations,axis=1)
    means = np.array(observed)[None,:,:]
    assert np.all(sample>0) and np.all(means>0)
    scores = {'mean':lambda a:a.mean(1), 'median':lambda a:np.median(a,axis=1),
              'geometric':lambda a:np.exp(np.log(a).mean(1))}
    pairs = [(name+' 512', name) for name in ADAPTED]
    pairs += [('TSF 512', name+' 512') for name in ADAPTED[1:]]
    pairs += [('TSF', name) for name in ADAPTED[1:]]
    for key,fn in scores.items():
        value, sim = fn(means)[0], fn(sample)
        dropped = np.array([fn(np.delete(means,j,axis=1))[0] for j in range(7)])
        for model,reference in pairs:
            i,j = names.index(model),names.index(reference)
            diff = sim[:,j]-sim[:,i]
            low,high = np.quantile(diff,[.025,.975])
            loo = dropped[:,j]-dropped[:,i]
            yield dict(summary=key,model=model,reference=reference,delta=value[j]-value[i],
                       low=low,high=high,leave_min=loo.min(),leave_max=loo.max())


def external_tables(save,root=MATCHED,include_language=True):
    """Do not pool the no-target-update and supervised-transfer arms in a ranking."""
    import external
    with zipfile.ZipFile(ARCHIVE/'benchmark_controls_evidence.zip') as arc:
        with np.load(io.BytesIO(arc.read('wave2/gift_eval/targets_sealed.npz')), allow_pickle=False) as z:
            w,sid,task,sm,y = (z[k] for k in ('w','sid','task','sm','y'))
    assert len(w)==len(set(w))==1078 and len(set(sid))==262
    assert len(set(task))==7 and (sm>0).all()
    points = external.original({'w':w})
    fixed = read_npz(EXT/'external_fixed.npz')
    for key,vec in list(points.items())+[('w',w),('sid',sid),('task',task),('sm',sm)]:
        np.testing.assert_array_equal(fixed[key],vec)
    for key in ('Persistence','Seasonal'):points[key]=fixed[key]
    parts = replace_peers(root, 'external', 24, w, points, include_language)
    for name,arch in [('TSF','llama'),('Small','small')]:
        for s in SEEDS:
            with np.load(WORK/'inputs/predictions'/f'{arch}_v25_h24_s{s}'/'gift_stage1.npz') as v:
                parts[f'{name}|{s}'] = external.alignment(v,w)
    updated = verify_earlier(root, w, task, save)
    for name in ADAPTED:
        points[name+' 512'] = updated[name+' 512']
        for s in SEEDS:parts[f'{name} 512|{s}']=updated[f'{name} seed {s}']
    for name in {k.split('|')[0] for k in parts}:
        np.testing.assert_array_equal(points[name],join([parts[f'{name}|{s}'] for s in SEEDS]))
    def errors(block):
        assert all(z.shape==y.shape and np.isfinite(z).all() for z in block.values())
        table=pd.DataFrame({k:np.abs(p-y).mean(1)/sm for k,p in block.items()})
        return table.groupby([task,sid]).mean().rename_axis(['task','sid'])
    members = errors(parts).groupby(level=0).mean()
    raw = members.reset_index().melt(id_vars='task',var_name='member',value_name='mase')
    raw[['model','seed']]=raw.member.str.split('|',expand=True,regex=False)
    save(raw.drop(columns='member'), 'matched_external_members')
    series = errors(points)
    tasks = series.groupby(level=0).mean()
    allrows = []
    for name in tasks:
        vals = tasks[name]
        reference = name.removesuffix(' 512')
        if name.endswith(' 512'):
            strict = sum((vals+TOL)<tasks[reference])
            improved = sum((series[name]+TOL)<series[reference])
        else:strict=improved=np.nan
        allrows.append(dict(model=name,mean=vals.mean(),median=vals.median(),
                            geometric=np.exp(np.log(vals).mean()),
                            better_tasks=strict,better_series=improved))
    save(pd.DataFrame(allrows), 'matched_external_overall')
    save(series.reset_index(), 'matched_external_series')
    save(tasks.reset_index(), 'matched_external_tasks')
    intervals_table = pd.DataFrame(external_intervals(series,list(tasks)))
    save(intervals_table, 'matched_external_intervals')
    # Model comparisons use only competitors with the same type of target access.
    for supervised in (False,True):
        suffix = ' 512' if supervised else ''
        current = 'TSF'+suffix
        refs = list(ADAPTED[1:]) if supervised else [x for x in PANEL if x in tasks]
        head = 'adapt' if supervised else 'fixed'
        members = [x+suffix for x in refs]
        def candidates(_):
            options = {'three':tuple(x+suffix for x in FOUNDATION)}
            if supervised:options['four']=tuple(members)
            elif include_language:options['all13']=tuple(members)
            return options
        a,b,c = summarize({}, {'task':tasks,'series':series}, [current]+members, [current],candidates)
        for k,rows in [('ranks',a),('pairs',b),('margins',c)]:
            save(pd.DataFrame(rows),'matched_external_'+head+'_'+k)


def build(save):
    primary_tables(save)
    external_tables(save)
