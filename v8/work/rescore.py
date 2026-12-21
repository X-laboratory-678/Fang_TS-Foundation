"""Reproduce v8 tables from per-origin outputs. Requires Python 3.10+, NumPy and pandas.

The default output is a new directory outside the frozen tables. Run reproduce.py for a
full verification of the distributed scores. No models are downloaded or trained here.
"""
import argparse
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError('Do not disable verification checks with -O.')
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / 'tsfoundation_v25'))
from protocol import RUNS, BASIS, SEEDS, DOMS, ACTIVATIONS
from features_v25 import extract_causal_features_v25
from diagnostics import supplement, training_table

BASES_12 = list(BASIS)
DOMS = list(DOMS)
SEEDS = list(SEEDS)
INPUTS = WORK / 'inputs'
PRED = INPUTS / 'predictions'
REF = INPUTS / 'reference'
DST = WORK / 'scores_rebuilt'
ARCHIVES = next((path for path in (WORK.parent/'evidence', WORK.parent.parent/'evidence')
                 if (path/'direct_predictions_evidence.zip').is_file()), None)

PEERS = [
    'Chronos-2', 'Moirai-2', 'TimesFM-2.5', 'PatchTST', 'DLinear', 'Time-LLM',
    'LSTM', 'Transformer', 'Ridge', 'LightGBM', 'persistence', 'seasonal', 'shared', 'full50',
]

def get_npz_from_zip(zf, member):
    with np.load(io.BytesIO(zf.read(member)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save_csv(df, name):
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    df.to_csv(DST / f'{name}.csv', index=False, float_format='%.11g')
    return df


def load_prediction(run, filename='test_stage1.npz'):
    return load_npz(PRED / run.name / filename)


def get_test(run, joined):
    r = load_prediction(run)
    groups = [run.exclude_domain] if run.exclude_domain else DOMS
    for col, name in [('sid', 'series'), ('ids', 'ids'), ('origin', 'origin')]:
        assert np.array_equal(r[col], np.concatenate([joined[d][name] for d in groups])), (run.name, col)
    assert np.array_equal(r['d'], np.concatenate([np.full(len(joined[d]['ids']), d) for d in groups]))
    assert r['y_q'].shape == (len(r['ids']),run.horizon,5)
    assert np.isfinite(r['y_q']).all()
    assert len(set(r['ids'])) == len(r['ids'])
    assert (np.diff(r['y_q'], axis=-1) >= 0).all()
    return r


def average_seeds(df, keys, cols, methods=('direct', 'small')):
    out = [df]
    for name in methods:
        sub = df[df.method.isin([f'{name}_{s}' for s in SEEDS])]
        if sub.empty:
            continue
        avg = sub.groupby(keys, as_index=False)[cols].mean()
        avg['method'] = name
        out.append(avg)
    return pd.concat(out, axis=0, ignore_index=True)


def paired_bootstrap(piv, ref_col, cmp_col, dom_list, seed=20261217, n_boot=10000):
    rng = np.random.default_rng(seed)
    diff_s = piv[cmp_col] - piv[ref_col]
    boots = np.mean(
        [rng.choice(diff_s.loc[d].values, (n_boot, len(diff_s.loc[d])), replace=True).mean(1) for d in dom_list],
        axis=0,
    )
    point = float(diff_s.loc[dom_list].groupby(level=0).mean().mean())
    p_one = float(np.mean(boots <= 0.0))
    p_two = float(min(1.0, 2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0))))
    return point, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)), p_one, p_two


def build(out):
    global DST
    DST = Path(out)
    if ARCHIVES is None:
        raise FileNotFoundError('Extract the complete kit including the root evidence directory.')
    if DST.resolve() in [WORK, INPUTS, REF]:
        raise ValueError('Use a dedicated scores directory.')
    DST.mkdir(parents=True, exist_ok=True)
    if list(DST.iterdir()):
        raise FileExistsError('Choose a fresh output directory for scoring.')
    for file in sorted(REF.iterdir()):
        if file.is_file() and file.name != 'gifteval_7task_by_task.csv':
            shutil.copyfile(file, DST / file.name)
    main_z = zipfile.ZipFile(ARCHIVES / 'direct_predictions_evidence.zip')
    aux_z = zipfile.ZipFile(ARCHIVES / 'benchmark_controls_evidence.zip')
    scale = json.loads(main_z.read('causal_scales.json'))['scales']
    book = json.loads((INPUTS / 'index/training.json').read_text())
    assert set(book) == {r.name for r in RUNS}, 'Training log inventory mismatch'
    save_csv(training_table(book, RUNS, INPUTS), 'v25_run_table')
    current = [r for r in RUNS if r.kind!='prior' and not r.exclude_domain]
    keys = {r.key: r for r in current if r.horizon == 24}
    multiseed = [k for k in ('direct','small','six','generic')
                 if all(f'{k}_{seed}' in keys for seed in SEEDS)]
    # 1. Core Main Benchmark (H=3 and H=24)
    series_rows, dyn_rows, gate_rows, step_rows = [], [], [], []
    idiag_rows, shape_rows, prec_rows = [], [], []
    examples, dyn_examples = [], []

    for h in (3, 24):
        joined = {d: get_npz_from_zip(main_z, f'joined/{d}_h{h}.npz') for d in DOMS}
        total_w = sum(len(v['ids']) for v in joined.values())
        assert total_w == {3: 3000, 24: 2093}[h], total_w

        runs = {}
        for r in current:
            if r.horizon != h:
                continue
            assert r.key not in runs
            runs[r.key] = get_test(r, joined)
            gdata = json.loads((PRED / r.name / 'test_stage1_gates.json').read_text())
            assert set(gdata) == set(DOMS)
            for d, bdict in gdata.items():
                assert set(bdict) == set(BASIS)
                assert abs(sum(bdict.values()) - 1.0) < 1e-3, (r.name, d, sum(bdict.values()))
                assert all(bdict[b] == 0 for b in BASIS[r.active_basis_k:])
                gate_rows.append(dict(h=h, method=r.kind, seed=r.seed, d=d, **bdict))
        for d in DOMS:
            a = joined[d]
            y = a['truth'].astype(float)
            x = a['history'].astype(float)
            ids = a['series'].astype(str)
            u = a['unit'].astype(str)
            strict = a['history_inside'].astype(bool)
            win_nn = x.min(axis=1) >= 0.0
            n = len(y)
            assert np.isfinite(y).all()

            def select_q(rec):
                m = rec['d'].astype(str) == d
                assert np.array_equal(rec['sid'].astype(str)[m], ids)
                return rec['y_q'][m].astype(float)

            qs = {name: select_q(rec) for name, rec in runs.items()}
            for kind in multiseed:
                if all(f'{kind}_{s}' in qs for s in SEEDS):
                    tag = 'ensemble' if kind == 'direct' else kind + '_ensemble'
                    qs[tag] = np.mean([qs[f'{kind}_{s}'] for s in SEEDS], axis=0)

            pred = {name: q[:, :, 2] for name, q in qs.items()}
            pred.update({p: a[p].astype(float) for p in PEERS})

            # Stored outputs include the native-scale sign guard.
            for tag, q_list in [
                ('direct', [qs[f'direct_{s}'] for s in SEEDS]),
                ('ensemble', [qs['ensemble']]),
                ('small', [qs[f'small_{s}'] for s in SEEDS]),
                ('small_ensemble', [qs['small_ensemble']]),
            ]:
                cov = float(np.mean([np.mean((y >= q[:, :, 0]) & (y <= q[:, :, 4])) for q in q_list]))
                wid = float(np.mean([np.mean(q[:, :, 4] - q[:, :, 0]) for q in q_list]))
                cr_pts = int(sum(int((np.diff(q, axis=-1) < 0).any(axis=-1).sum()) for q in q_list))
                tot_pts = int(sum(int(y.size) for q in q_list))
                neg_q10 = int(sum(int((q[win_nn, :, 0] < 0).sum()) for q in q_list))
                neg_med = int(sum(int((q[win_nn, :, 2] < 0).sum()) for q in q_list))
                assert cr_pts == 0 and neg_q10 == 0 and neg_med == 0, (h, d, tag, cr_pts, neg_q10, neg_med)
                idiag_rows.append(dict(
                    h=h, d=d, method=tag, n_points=tot_pts, cov=cov, width=wid,
                    cross_points=cr_pts, cross_rate=cr_pts / tot_pts,
                    neg_q10=neg_q10, neg_med=neg_med,
                ))
            # Per-series & dynamics & lead-step errors
            tv_obs = np.abs(np.diff(y, axis=1)).sum(axis=1)
            varying = np.ptp(y, axis=1) >= 1e-8
            tflat = np.ptp(a['full50'].astype(float), axis=1) < 1e-8

            for name, p in pred.items():
                assert np.isfinite(p).all() and p.shape == y.shape
                q = qs.get(name)
                ae = np.abs(p - y)
                flat = np.ptp(p, axis=1) < 1e-8
                fail_n = int(np.where(a[name + '_bad'])[0].size) if (name + '_bad') in a else 0
                r = dict(
                    h=h, d=d, method=name, n=n, inside=int(strict.sum()), fail=fail_n,
                    flat=int(flat.sum()), flat_var=int((flat & varying).sum()),
                    true_flat=int((~varying).sum()),
                    tail_flat=int((np.ptp(p[:, h // 2:], axis=1) < 1e-8).sum()),
                )
                if q is not None:
                    r.update(
                        cov=float(np.mean((y >= q[:, :, 0]) & (y <= q[:, :, 4]))),
                        cross=float((np.diff(q, axis=-1) < 0).any(axis=-1).mean()),
                        width=float(np.mean(q[:, :, 4] - q[:, :, 0])),
                    )
                dyn_rows.append(r)

                for sid in sorted(set(ids)):
                    m = ids == sid
                    st = m & strict
                    unit = np.unique(u[m])
                    assert len(unit) == 1
                    mae = float(ae[m].mean())
                    series_rows.append(dict(
                        h=h, d=d, sid=sid, unit=unit[0], method=name,
                        n=int(m.sum()), inside=int(st.sum()),
                        mae=mae, mase=mae / scale[sid]['sm'], mase1=mae / scale[sid]['s1'],
                        inside_mase=float(ae[st].mean() / scale[sid]['sm']) if st.any() else np.nan,
                        delta=float(np.abs(np.diff(p[m], axis=1) - np.diff(y[m], axis=1)).mean()),
                        rmse=float(np.sqrt(np.mean(ae[m] ** 2))),
                    ))

                if name in (
                    *PEERS, 'direct_11', 'direct_29', 'direct_47', 'ensemble',
                    'small_11', 'small_29', 'small_47', 'small_ensemble',
                ):
                    eqs = np.mean([ae[ids == sid].mean(axis=0) for sid in sorted(set(ids))], axis=0) if len(set(u))==1 else np.full(h,np.nan)
                    sm_lead = np.mean([ae[ids == sid].mean(axis=0) / scale[sid]['sm'] for sid in sorted(set(ids))], axis=0)
                    for i in range(h):
                        step_rows.append(dict(h=h, d=d, method=name, lead=i + 1, mae=float(eqs[i]), mase=float(sm_lead[i])))

            # Shape & precision audit
            shape_methods = [('text', a['full50'].astype(float)), ('Chronos-2', a['Chronos-2'].astype(float)), ('ensemble', pred['ensemble'])]
            shape_methods += [(f'direct_{s}', pred[f'direct_{s}']) for s in SEEDS]
            for name, p in shape_methods:
                pflat = np.ptp(p, axis=1) < 1e-8
                tf = np.abs(np.diff(p, axis=1)).sum(axis=1)
                em = np.abs(np.diff(p, axis=1) - np.diff(y, axis=1)).mean(1)
                for sid in sorted(set(ids)):
                    mask = ids == sid
                    prec_rows.append(dict(
                        h=h, d=d, sid=sid, method=name, unit=str(u[mask][0]),
                        mae=float(np.abs(p[mask] - y[mask]).mean()),
                        round_pred=float(np.abs(p[mask].round(2) - y[mask]).mean()),
                        round_both=float(np.abs(p[mask].round(2) - y[mask].round(2)).mean()),
                        delta_mae=float(em[mask].mean()),
                        mean_tv_pred=float(tf[mask].mean()),
                        mean_tv_obs=float(tv_obs[mask].mean()),
                    ))
                shape_rows.append(dict(
                    h=h, d=d, method=name, n=n, n_vary=int(varying.sum()),
                    near=int((varying & (tf <= 0.1 * tv_obs)).sum()),
                    flat=int((varying & pflat).sum()), const_pred=int(pflat.sum()),
                    under=int((varying & (tf < tv_obs)).sum()),
                    tv_median=float(np.median(tf[varying] / tv_obs[varying])),
                    textflat_better=int((varying & tflat & (np.abs(p - y).mean(1) < np.abs(a['full50'] - y).mean(1))).sum()),
                ))

            # Fixed middle origin of the lexicographically first series per domain.
            if h == 24:
                sid0 = sorted(set(ids))[0]
                idx = np.flatnonzero(ids == sid0)
                idx = idx[np.argsort(a['origin'][idx])]
                k = idx[len(idx) // 2]
                qk = qs['ensemble'][k]
                examples.append(dict(
                    domain=d, series=sid0, window=str(a['ids'][k]), origin=int(a['origin'][k]),
                    unit=str(u[k]), history=x[k].tolist(), truth=y[k].tolist(),
                    median=qk[:, 2].tolist(), lower=qk[:, 0].tolist(), upper=qk[:, 4].tolist(),
                    text=pred['full50'][k].tolist(), peer=pred['Chronos-2'][k].tolist(),
                ))

        # Four illustrative dynamic H=24 trajectories for Fig S1 (preserved from the earlier example set)
        if h == 24:
            dyn_picks = [
                ('electricity', 261, 'Electricity', 'kW'),
                ('environment', 338, 'Air quality (PM2.5)', 'µg/m³'),
                ('industrial', 449, 'Industrial pressure (TP3)', 'bar'),
                ('mobility', 123, 'Bicycle rentals', 'rentals/h'),
            ]
            q24s = [runs[f'direct_{s}'] for s in SEEDS]
            for d, k, lab, u_lbl in dyn_picks:
                a = joined[d]
                m = q24s[0]['d'].astype(str) == d
                q_ens = np.mean([q['y_q'][m].astype(float) for q in q24s], axis=0)
                qk = q_ens[k]
                yk = a['truth'][k].astype(float)
                tk = a['full50'][k].astype(float)
                ck = a['Chronos-2'][k].astype(float)
                sid = str(a['series'][k])
                sm_mask = a['series'].astype(str) == sid
                e_all = np.abs(q_ens[sm_mask, :, 2] - a['truth'][sm_mask].astype(float)).mean(axis=1)
                c_all = np.abs(a['Chronos-2'][sm_mask].astype(float) - a['truth'][sm_mask].astype(float)).mean(axis=1)
                dyn_examples.append(dict(
                    domain=d, label=lab, unit=u_lbl, series=sid, window=str(a['ids'][k]),
                    origin=int(a['origin'][k]), history=a['history'][k].astype(float).tolist(),
                    truth=yk.tolist(), median=qk[:, 2].tolist(), lower=qk[:, 0].tolist(), upper=qk[:, 4].tolist(),
                    text=tk.tolist(), peer=ck.tolist(),
                    mae_ens=float(np.abs(qk[:, 2] - yk).mean()),
                    mae_c2=float(np.abs(ck - yk).mean()),
                    mae_txt=float(np.abs(tk - yk).mean()),
                    series_n=int(sm_mask.sum()),
                    series_mae_ens=float(e_all.mean()),
                    series_mae_c2=float(c_all.mean()),
                    series_wins_c2=int((e_all < c_all).sum()),
                    q10_min=float(qk[:, 0].min()),
                ))

    (DST / 'examples.json').write_text(json.dumps(examples, indent=1))
    (DST / 'dynamic_examples.json').write_text(json.dumps(dyn_examples, indent=1))

    series_df = save_csv(series_rows, 'per_series')
    gates_df = save_csv(gate_rows, 'gates')
    dyn_df = save_csv(dyn_rows, 'dynamics')
    step_df = save_csv(step_rows, 'by_lead')
    save_csv(idiag_rows, 'interval_diagnostics')
    save_csv(shape_rows, 'shape')
    save_csv(prec_rows, 'precision')

    ss = average_seeds(series_df, ['h', 'd', 'sid', 'unit'], ['mae', 'mase', 'mase1', 'inside_mase', 'delta', 'rmse'], methods=multiseed)
    by_dom=ss.groupby(['h','method','d'],as_index=False)[['mae','mase','mase1','inside_mase','delta','rmse']].mean()
    mixed=set(ss.groupby('d').unit.nunique().loc[lambda n:n>1].index)
    by_dom.loc[by_dom.d.isin(mixed),['mae','delta','rmse']]=np.nan
    save_csv(by_dom,'by_domain')
    save_csv(
        ss.groupby(['h', 'method', 'd', 'unit'], as_index=False)[['mae', 'mase', 'delta', 'rmse']].mean(),
        'by_unit',
    )

    # Overall with six-domain, five-domain excluding rentals, and equal-series averages
    mac6 = by_dom.groupby(['h', 'method'], as_index=False)[['mase', 'mase1', 'inside_mase']].mean()
    nb5 = by_dom[by_dom.d != 'mobility'].groupby(['h', 'method'], as_index=False)['mase'].mean().rename(columns={'mase': 'mase_nobike5'})
    eq42 = ss.groupby(['h', 'method'], as_index=False)['mase'].mean().rename(columns={'mase': 'eq42_mase'})
    overall_df = save_csv(mac6.merge(nb5, on=['h', 'method']).merge(eq42, on=['h', 'method']), 'overall')

    # 2. Paired bootstrap (single-run mean & 3-run ensemble, six-domain and five-domain excluding rentals)
    nb5_doms = [d for d in DOMS if d != 'mobility']
    for ref_col, fname, peers_cmp in [
        ('direct', 'paired_series', ('Chronos-2', 'Moirai-2', 'TimesFM-2.5', 'small', 'full50', 'shared', 'PatchTST', 'Time-LLM')),
        ('ensemble', 'paired_ensemble', ('Chronos-2', 'Moirai-2', 'TimesFM-2.5', 'small_ensemble', 'small', 'full50', 'shared', 'PatchTST', 'Time-LLM')),
    ]:
        rows = []
        for h in (3, 24):
            piv = ss[ss.h == h].pivot(index=['d', 'sid'], columns='method', values='mase')
            for cmp_m in peers_cmp:
                diff, lo, hi, p1, p2 = paired_bootstrap(piv, ref_col, cmp_m, DOMS)
                diff_nb, lo_nb, hi_nb, p1_nb, p2_nb = paired_bootstrap(piv, ref_col, cmp_m, nb5_doms)
                v = piv[cmp_m] - piv[ref_col]
                loo = [float(v.drop(index=d, level=0).groupby('d').mean().mean()) for d in DOMS]
                rows.append(dict(
                    h=h, peer=cmp_m, diff=diff, lo=lo, hi=hi, left_fraction=p1, doubled_tail=p2,
                    wins=int((v > 0).sum()), drop_min=min(loo), drop_max=max(loo),
                    drop_mobility=diff_nb, nb5_lo=lo_nb, nb5_hi=hi_nb, nb5_left_fraction=p1_nb, nb5_doubled_tail=p2_nb,
                ))
        save_csv(rows, fname)

    for r in current:
        for d, expect in book[r.name]['check_dom_mase'].items():
            t = by_dom.query('h==@r.horizon and method==@r.key and d==@d')
            assert len(t) == 1 and abs(t.iloc[0].mase-expect)<1e-9, (r.key, d, expect)
    # 3. Matched-seed gate shifts (H=24) across all 12 bases
    gp_rows = []
    gdf24 = gates_df[gates_df.h == 24]
    for cmp_m in [k for k in ['generic', 'six', 'small'] if k in multiseed]:
        sh_seeds = sorted(set(gdf24[gdf24.method == 'direct'].seed) & set(gdf24[gdf24.method == cmp_m].seed))
        for d in DOMS:
            for b in BASES_12:
                dv = [float(gdf24[(gdf24.method == 'direct') & (gdf24.seed == s) & (gdf24.d == d)][b].iloc[0]) for s in sh_seeds]
                cv = [float(gdf24[(gdf24.method == cmp_m) & (gdf24.seed == s) & (gdf24.d == d)][b].iloc[0]) for s in sh_seeds]
                gp_rows.append(dict(
                    compare=cmp_m, seeds=','.join(map(str, sh_seeds)), n_seeds=len(sh_seeds),
                    d=d, basis=b, direct_mean=float(np.mean(dv)), cmp_mean=float(np.mean(cv)),
                    diff_pp=float(100.0 * (np.mean(dv) - np.mean(cv))),
                ))
    save_csv(gp_rows, 'gates_paired')


    # 4. Evaluate only the excluded domain from each leave-one-domain-out checkpoint.
    # For other families the included numbers are contextual pooled/frozen references.
    joined24 = {d: get_npz_from_zip(main_z, f'joined/{d}_h24.npz') for d in DOMS}
    for lkind in ['lodo', 'legacy_lodo']:
        folds = [r for r in RUNS if r.kind == lkind]
        if not folds:
            continue
        assert len(folds) == 2 * len(DOMS)
        tag = 'lodo_v25' if lkind == 'lodo' else 'lodo_short'
        baseline = 'TSF_v25_LODO'
        small = 'Small_v25_LODO'
        ref = series_df[(series_df.h==24) & series_df.method.isin(
            ['Chronos-2','Moirai-2','TimesFM-2.5','PatchTST','DLinear','seasonal','persistence'])]
        rows = [dict(d=a.d, sid=a.sid, unit=a.unit, method=a.method, mae=a.mae, mase=a.mase,
                     training='context only' if a.method in ('seasonal','persistence') else 'pooled all domains', cov80=np.nan) for a in ref.itertuples()]
        cov = {}
        for r in folds:
            d = r.exclude_domain
            a = joined24[d]
            y = a['truth'].astype(float)
            q = get_test(r, joined24)['y_q'].astype(float)
            model = baseline if r.arch=='llama' else small
            mask = (y>=q[:,:,0]) & (y<=q[:,:,4])
            cov[(d, model)] = mask.mean()
            vals = []
            for sid in sorted(set(a['series'])):
                ind = a['series']==sid
                mae = float(np.abs(y[ind]-q[ind,:,2]).mean())
                vals.append(mae / scale[sid]['sm'])
                rows.append(dict(d=d, sid=sid, unit=a['unit'][ind][0], method=model,
                                 mae=mae, mase=vals[-1], training='target excluded', cov80=mask[ind].mean()))
            assert abs(np.mean(vals)-book[r.name]['check_dom_mase'][d])<1e-9, r.name
        df = save_csv(rows, tag + '_series')
        tab = df.groupby(['d','method','training'],as_index=False)[['mase']].mean()
        tab['cov80'] = [cov.get((t.d,t.method), np.nan) for t in tab.itertuples()]
        save_csv(tab, tag)
        save_csv(df.groupby(['d','unit','method','training'], as_index=False)[['mae','mase']].mean(), tag+'_by_unit')
        pair = df.pivot(index=['d','sid'],columns='method',values='mase')[[baseline,small]]
        assert len(pair)==42 and pair.notna().all().all()
        diff = pair[small] - pair[baseline]
        boot = []
        for subset, domains in [('six',DOMS),('nonbike',nb5_doms)]:
            delta, lo, hi, left, doubled = paired_bootstrap(pair,baseline,small,domains)
            means = pair.groupby('d').mean().loc[domains]
            boot.append(dict(subset=subset, peer=small, tsf=means[baseline].mean(), small=means[small].mean(),
                             diff=delta, lo=lo, hi=hi, left_fraction=left, doubled_tail=doubled,
                             wins=int((diff.loc[domains]>0).sum()), n_series=len(diff.loc[domains]),
                             n_domains=len(means), domain_wins=int((means[baseline]<means[small]).sum())))
        save_csv(boot, tag+'_paired')

    # 5. Fixed seven-task subset, with task-balanced summaries and raw-count wins.
    base_gift = pd.read_csv(REF / 'gifteval_7task_by_task.csv')
    tg = get_npz_from_zip(aux_z, 'wave2/gift_eval/targets_sealed.npz')
    tg_ids = tg['w'].astype(str)
    tg_task = tg['task'].astype(str)
    tg_sid = tg['sid'].astype(str)
    tg_y = tg['y'].astype(float)
    tg_sm = tg['sm'].astype(float)
    tasks = sorted(set(tg_task))

    gift_rows = []
    gift_preds = {}

    def score_gift_pred(method_name, p):
        assert p.shape == tg_y.shape and np.isfinite(p).all(), method_name
        gift_preds[method_name] = p
        for task in tasks:
            tm = tg_task == task
            sids_t = sorted(set(tg_sid[tm]))
            g = np.array([
                np.abs(p[tm & (tg_sid == sid)] - tg_y[tm & (tg_sid == sid)]).mean() / tg_sm[tm & (tg_sid == sid)][0]
                for sid in sids_t
            ])
            gift_rows.append(dict(method=method_name, task=task, n_series=len(g), n_windows=int(tm.sum()), mase_seasonal=float(g.mean())))


    assert len(set(tg_ids)) == len(tg_ids) == 1078 and len(set(tg_sid))==262
    assert (tg_sm>0).all()
    for sid in sorted(set(tg_sid)):
        assert len(set(tg_sm[tg_sid==sid]))==1
        assert np.all(np.diff(np.sort(tg['origin'][tg_sid==sid]))>=24)

    def align(arr, id_key, pred_key):
        source = arr[id_key].astype(str)
        assert len(source)==len(set(source))==len(tg_ids) and set(source)==set(tg_ids)
        pos = {key:i for i,key in enumerate(source)}
        return np.asarray(arr[pred_key],dtype=np.float64)[[pos[k] for k in tg_ids]]

    for name, run in keys.items():
        score_gift_pred(name, align(load_prediction(run,'gift_stage1.npz'), 'ids', 'pred'))
    for name in multiseed:
        score_gift_pred(name+'_ensemble', np.mean([gift_preds[f'{name}_{s}'] for s in SEEDS], axis=0))
    s0 = next(r for r in RUNS if r.kind=='prior' and r.horizon==24)
    score_gift_pred('stage0_zeroshot', align(load_prediction(s0,'gift_stage0.npz'), 'ids', 'pred'))

    peer_gift_paths = {
        'Chronos-2': 'wave2/gift_eval/peer_models/Chronos-2/h24/Chronos-2_h24.npz',
        'Moirai-2': 'wave2/gift_eval/peer_models/Moirai-2/h24/Moirai-2_h24.npz',
        'TimesFM-2.5': 'wave2/gift_eval/peer_models/TimesFM-2.5/h24/TimesFM-2.5_h24.npz',
        'Time-LLM': 'wave2/gift_eval/peer_models/Time-LLM/h24/Time-LLM_h24.npz',
        'PatchTST': 'wave2/gift_eval/peer_models/neural/h24/PatchTST_h24.npz',
        'DLinear': 'wave2/gift_eval/peer_models/neural/h24/DLinear_h24.npz',
        'LSTM': 'wave2/gift_eval/peer_models/neural/h24/LSTM_h24.npz',
        'Transformer': 'wave2/gift_eval/peer_models/neural/h24/Transformer_h24.npz',
        'Ridge': 'wave2/gift_eval/peer_models/classic/h24/Ridge_h24.npz',
        'LightGBM': 'wave2/gift_eval/peer_models/classic/h24/LightGBM_h24.npz',
    }
    for pname, zpath in peer_gift_paths.items():
        pz = get_npz_from_zip(aux_z, zpath)
        id_key = 'w' if 'w' in pz else ('ids' if 'ids' in pz else 'window_id')
        pred_key = 'pred' if 'pred' in pz else 'preds'

        score_gift_pred(pname, align(pz,id_key,pred_key))
    naive = load_npz(INPUTS/'index/gift_naive.npz')
    for name in ['Persistence','Seasonal']:
        score_gift_pred(name, align(naive,'ids',name))
    generated = []
    for p in sorted(aux_z.namelist()):
        if p.startswith('wave2/gift_eval/shared_h24/b') and p.endswith('.json'):
            generated.extend(json.loads(aux_z.read(p))['records'])
    text = dict(ids=np.array([r['id'] for r in generated]), pred=np.array([r['prediction'] for r in generated]))
    score_gift_pred('TS-Foundation (shared)',align(text,'ids','pred'))
    gift_df = average_seeds(pd.DataFrame(gift_rows), ['task','n_series','n_windows'],
                            ['mase_seasonal'], methods=multiseed)
    chk = base_gift.merge(gift_df, on=['method','task','n_series','n_windows'],validate='one_to_one')
    assert len(chk)==len(base_gift)==91
    assert np.allclose(chk.mase_seasonal_x,chk.mase_seasonal_y,atol=1e-9,rtol=0)
    save_csv(gift_df,'gift')
    win_errors = {name:np.abs(yhat-tg_y).mean(1)/tg_sm for name,yhat in gift_preds.items()}
    ext = pd.DataFrame(win_errors).groupby([tg_task,tg_sid]).mean().rename_axis(['task','sid'])
    save_csv(ext.reset_index(),'gift_series')
    # GIFT summary (median, gmean, mean) + true per-window & per-series win audit vs direct_ensemble
    gpiv = gift_df.pivot(index='task', columns='method', values='mase_seasonal')
    gsummary = []
    for mname in gpiv.columns:
        vals = gpiv[mname].values.astype(float)
        gsummary.append(dict(
            method=mname,
            median_mase=float(np.median(vals)),
            gmean_mase=float(np.exp(np.mean(np.log(vals)))),
            mean_mase=float(np.mean(vals)),
            n_tasks=len(vals),
        ))
    save_csv(gsummary, 'gift_summary')

    ens_ae_g = np.abs(gift_preds['direct_ensemble'] - tg_y).mean(axis=1)
    win_audit = []
    for pname in [
        'Moirai-2', 'Chronos-2', 'TimesFM-2.5', 'stage0_zeroshot', 'small_ensemble',
        'PatchTST', 'Ridge', 'LSTM', 'DLinear', 'Transformer', 'LightGBM', 'Time-LLM',
        'Persistence', 'Seasonal', 'TS-Foundation (shared)',
    ]:
        t_wins = int((gpiv['direct_ensemble'] < gpiv[pname]).sum())
        if pname in gift_preds:
            p_ae = np.abs(gift_preds[pname] - tg_y).mean(axis=1)
            w_wins = int((ens_ae_g < p_ae).sum())
            s_wins = 0
            for task in tasks:
                tm = tg_task == task
                for sid in sorted(set(tg_sid[tm])):
                    smk = tm & (tg_sid == sid)
                    if ens_ae_g[smk].mean() < p_ae[smk].mean():
                        s_wins += 1
        else:
            w_wins, s_wins = -1, -1
        win_audit.append(dict(
            peer=pname, task_wins_of_7=t_wins,
            window_wins_of_1078=w_wins, window_win_pct=100.0 * w_wins / len(tg_ids) if w_wins >= 0 else np.nan,
            series_wins_of_262=s_wins, series_win_pct=100.0 * s_wins / 262.0 if s_wins >= 0 else np.nan,
        ))
    save_csv(win_audit, 'gift_win_audit')


    # 6. Optional domain-specific, guarded calibration. Each ensemble is an arithmetic mean.
    s2_h3 = WORK / 'stage2_v25/h3'
    s2_h24 = WORK / 'stage2_v25/h24'
    ro_ov, ro_dom, ro_seed, ro_ep = [], [], [], []
    arm_map = [
        ('shared', 'shared'),
        ('k50_sft', 'k50_sft'),
        ('k50_pref', 'k50_igatpa'),
        ('k512_sft', 'k512_sft'),
        ('k512_pref', 'k512_igatpa'),
    ]
    for h, s2dir in ((3, s2_h3), (24, s2_h24)):
        meta_path = s2dir / f'stage2_v25_h{h}_summary.json'
        meta = json.loads(meta_path.read_text())
        jt = {d: get_npz_from_zip(main_z, f'joined/{d}_h{h}.npz') for d in DOMS}
        meta_ids = np.concatenate([jt[d]['ids'] for d in DOMS])
        assert meta['pooling']=='arithmetic_mean_float64' and meta['inactive']=='stage1_cache'
        s1_runs = {r.seed:get_test(r,jt) for r in current if r.horizon==h and r.kind=='direct'}
        d_vec = s1_runs[SEEDS[0]]['d'].astype(str)

        arm_preds = {alias: {} for alias, _ in arm_map}
        for s in SEEDS:
            rn = f'llama_v25_h{h}_s{s}'
            arm_preds['shared'][s] = s1_runs[s]['y_q'].astype(float)
            for alias, src_arm in arm_map[1:]:
                fz = load_npz(s2dir / f'{rn}_{src_arm}.npz')
                assert np.array_equal(fz['ids'],meta_ids) and np.array_equal(fz['d'].astype(str), d_vec)
                assert np.array_equal(fz['sid'].astype(str), s1_runs[s]['sid'].astype(str))
                yq = fz['y_q'].astype(float)
                assert np.isfinite(yq).all() and (np.diff(yq, axis=-1) >= 0).all(), (h, s, src_arm)
                arm_preds[alias][s] = yq
                for d in DOMS:
                    dr = meta['runs'][rn]['arms'][src_arm]['domains'][d]
                    assert dr['shared_target_ts'] == 0, (h, s, src_arm, d)
                    if not dr['activated']:
                        assert np.array_equal(yq[d_vec==d],arm_preds['shared'][s][d_vec==d])
                    assert dr['activated'] == (dr['selected_anc'] is not None and dr['rel_gain']>=.005 and dr['t_stat']>=1.75)
                    ro_ep.append(dict(
                        h=h, seed=s, arm=alias, src_arm=src_arm, d=d,
                        activated=int(dr.get('activated', False)),
                        cv_shared=float(dr['base_cv']),
                        cv_cand=float(dr['best_cv']),
                        cv_t=float(dr['t_stat']),
                        n_total=int(alias.split('_')[0][1:]), rel_gain=dr['rel_gain'], best_lambda=dr['selected_anc'],
                        n_valid_folds=int(dr['n_folds']),
                        shared_target_ts=int(dr['shared_target_ts']),
                    ))

        sh_seed_m6 = sh_ens_m6 = sh_seed_nb5 = sh_ens_nb5 = None
        for alias, src_arm in arm_map:
            per_seed_dom = {s: {} for s in SEEDS}
            per_seed_cov = {s: [] for s in SEEDS}
            ens_yq = np.mean([arm_preds[alias][s] for s in SEEDS], axis=0)
            if alias!='shared':
                filed = load_npz(s2dir / f'ensemble_{src_arm}.npz')
                assert np.array_equal(filed['y_q'],ens_yq) and np.array_equal(filed['ids'],meta_ids)
            ens_dom, ens_mae, mean_mae = {}, {}, {}
            ens_cov_list = []
            for d in DOMS:
                a = jt[d]
                y = a['truth'].astype(float)
                sids = a['series'].astype(str)
                m = d_vec == d
                for s in SEEDS:
                    qs_d = arm_preds[alias][s][m]
                    per_seed_dom[s][d] = float(np.mean([
                        np.abs(qs_d[sids == sid, :, 2] - y[sids == sid]).mean() / scale[sid]['sm']
                        for sid in sorted(set(sids))
                    ]))
                    per_seed_cov[s].append(float(np.mean((y >= qs_d[:, :, 0]) & (y <= qs_d[:, :, 4]))))
                qe_d = ens_yq[m]
                ens_dom[d] = float(np.mean([
                    np.abs(qe_d[sids == sid, :, 2] - y[sids == sid]).mean() / scale[sid]['sm']
                    for sid in sorted(set(sids))
                ]))
                ens_mae[d] = float(np.mean([np.abs(qe_d[sids == sid, :, 2] - y[sids == sid]).mean() for sid in sorted(set(sids))]))
                mean_mae[d] = float(np.mean([
                    np.mean([np.abs(arm_preds[alias][s][m, :, 2][sids == sid] - y[sids == sid]).mean() for sid in sorted(set(sids))])
                    for s in SEEDS
                ]))
                ens_cov_list.append(float(np.mean((y >= qe_d[:, :, 0]) & (y <= qe_d[:, :, 4]))))
                ro_dom.append(dict(
                    h=h, arm=alias, d=d,
                    mase_mean=float(np.mean([per_seed_dom[s][d] for s in SEEDS])),
                    mase_sd=float(np.std([per_seed_dom[s][d] for s in SEEDS], ddof=1)),
                    mase_ens=ens_dom[d], mae_mean=mean_mae[d], mae_ens=ens_mae[d],
                ))
            seed_m6 = [float(np.mean(list(per_seed_dom[s].values()))) for s in SEEDS]
            seed_nb5 = [float(np.mean([per_seed_dom[s][d] for d in nb5_doms])) for s in SEEDS]
            ens_m6 = float(np.mean(list(ens_dom.values())))
            ens_nb5 = float(np.mean([ens_dom[d] for d in nb5_doms]))
            assert abs(ens_m6-meta['ensemble'][src_arm]['macro6'])<1e-10
            for idx_s, s in enumerate(SEEDS):
                log = meta['runs'][f'llama_v25_h{h}_s{s}']
                expected = log['shared'] if alias=='shared' else log['arms'][src_arm]['score']
                assert abs(seed_m6[idx_s]-expected['macro6'])<1e-10
                ro_seed.append(dict(
                    h=h, seed=s, arm=alias,
                    mase=seed_m6[idx_s], mase_nobike5=seed_nb5[idx_s],
                    cov80=float(np.mean(per_seed_cov[s])),
                ))
            if alias == 'shared':
                sh_seed_m6, sh_ens_m6 = float(np.mean(seed_m6)), ens_m6
                sh_seed_nb5, sh_ens_nb5 = float(np.mean(seed_nb5)), ens_nb5
            n_act = 0 if alias == 'shared' else sum(1 for r in ro_ep if r['h'] == h and r['arm'] == alias and r['activated'] > 0)
            ro_ov.append(dict(
                h=h, arm=alias, n_params=0 if alias=='shared' else int(meta['n_calibrator_params']),
                mase_mean=float(np.mean(seed_m6)), mase_sd=float(np.std(seed_m6, ddof=1)),
                delta_mean_vs_shared=sh_seed_m6 - float(np.mean(seed_m6)),
                mase_ens=ens_m6, delta_ens_vs_shared=sh_ens_m6 - ens_m6,
                nb5_mean=float(np.mean(seed_nb5)), delta_nb5_mean=sh_seed_nb5 - float(np.mean(seed_nb5)),
                nb5_ens=ens_nb5, delta_nb5_ens=sh_ens_nb5 - ens_nb5,
                cov80_ens=float(np.mean(ens_cov_list)),
                n_activated_of_18=n_act, shared_target_ts=0,
            ))
    save_csv(ro_ov, 'stage2_readout_overall')
    save_csv(ro_dom, 'stage2_readout_by_domain')
    save_csv(ro_seed, 'stage2_readout_by_seed')
    save_csv(ro_ep, 'stage2_readout_epochs')

    # 7. Feature-level sensitivity to units on these histories.
    sc_rows = []
    for h in (3, 24):
        for d in DOMS:
            x = get_npz_from_zip(main_z, f'joined/{d}_h{h}.npz')['history'].astype(np.float64)
            t = extract_causal_features_v25(x, h)
            for c in (0.01, 100.0):
                g = extract_causal_features_v25(x * c, h)
                diff = {
                    name: np.max(np.abs(t[name] - g[name]), axis=tuple(range(1, t[name].ndim)))
                    for name in ('coarse', 'fine', 'recent', 'q_feat', 'stats', 'basis')
                }
                zfl_diff = np.max(np.abs(t['z_floor'] - g['z_floor']))
                sc_rows.append(dict(
                    h=h, d=d, multiplier=c, n=len(x),
                    **{k: float(v.max()) for k, v in diff.items()},
                    z_floor=float(zfl_diff),
                    above_1e_5=int((np.stack(list(diff.values())).max(0) > 1e-5).sum()),
                    flags=int(((t['is_flat'] != g['is_flat']) | (t['all_nonneg'] != g['all_nonneg'])).sum()),
                ))
    sc_df = save_csv(sc_rows, 'scaling')
    assert float(sc_df[['coarse', 'fine', 'recent', 'q_feat', 'stats', 'basis', 'z_floor']].max().max()) < 5e-5 and int(sc_df['flags'].sum()) == 0, sc_df.max().to_dict()


    # 8. Per-seed contrasts against the corresponding full model, H=24.
    ov24 = overall_df[overall_df.h==24].set_index('method')
    gs = pd.DataFrame(gsummary).set_index('method')
    ablation = []
    for method, r in keys.items():
        full = f'direct_{r.seed}'
        item = dict(variant=r.kind, method=method, run=r.name, seed=r.seed,
                    reference=full, prior_examples=r.stage0_samples,
                    prior_loaded=r.stage0 not in ('',r.name),
                    stage1_epochs=r.stage1_epochs, batch_size=r.batch_size)
        for lookup,fields in [(ov24, [('main_m6','mase'), ('main_nb5','mase_nobike5'), ('main_eq42','eq42_mase')]),
                              (gs,[('gift_med','median_mase'), ('gift_gmean','gmean_mase')])]:
            for label,col in fields:
                item[label] = float(lookup.loc[method,col])
                item['delta_'+label.removeprefix('main_')] = item[label]-float(lookup.loc[full,col])
        ablation.append(item)
    abl = save_csv(ablation,'ablation_summary')
    paired = []
    for kind, df in abl.groupby('variant'):
        for col in ['main_m6','main_nb5','main_eq42','gift_med','gift_gmean']:
            delta = df['delta_'+col.removeprefix('main_')]
            paired.append(dict(variant=kind,metric=col,n=len(df),mean=df[col].mean(),sd=df[col].std(ddof=1),
                               mean_difference=delta.mean(),sd_difference=delta.std(ddof=1),full_lower=int((delta>0).sum())))
    save_csv(paired,'paired_ablation')
    supplement(main_z, scale, INPUTS, DST, WORK, ro_ep)
    from unit_replay import audit
    reevaluated,domain_audit=audit(main_z,INPUTS)
    save_csv(reevaluated,"replay_units")
    save_csv(domain_audit,"replay_units_domain")
    from extension.report import primary_tables, final_panel, external_tables
    primary_tables(save_csv)
    final_panel(save_csv)
    external_tables(save_csv)
    from extension.matched import build as matched_build
    matched_build(save_csv)
    from extension.forward_score import build as forward_build
    forward_build(save_csv)
    main_z.close()
    aux_z.close()
    print('All available forecasts rescored. Lower MASE is better.')
    keep = ['TSF','Chronos-2','Moirai-2','TimesFM-2.5','Small','Time-LLM']
    print('Primary forecast ensembles. Seasonal MASE by horizon')
    print(pd.read_csv(DST/'matched_overall.csv').pivot(index='model',columns='h',values='macro').loc[keep].round(6).to_string())
    print('Archived metadata and legacy control tables are listed in inputs/reference.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DST)
    args = parser.parse_args()
    build(args.out)
