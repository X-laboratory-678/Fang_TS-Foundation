"""Build optional model-fitting inputs from the preprocessed series and the seven GIFT shards.

The CPU score replay does not need these files. The source recipe precedes this command.
Raw data are expected under a user-chosen local directory and retain the providers' terms.
"""
import argparse
import json
import hashlib
import math
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent
PHASES = ('sft', 'preference_train', 'validation')


def signature(a):
    a = np.asarray(a)
    if a.dtype.kind in 'US':
        return hashlib.sha256(json.dumps(a.tolist(), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    numeric = np.ascontiguousarray(a, dtype='<f8')
    return hashlib.sha256(str(numeric.shape).encode()+b'\0'+numeric.tobytes()).hexdigest()


def signatures(d):
    return {k: signature(d[k]) for k in ('w', 'sid', 'd', 'o', 'x', 'y')}


def real_data(prepared, target):
    import pandas as pd
    directory = prepared / 'data/processed'
    catalog = json.loads((WORK/'inputs/index/fingerprints.json').read_text())
    q = pd.read_parquet(directory/'cohorts.parquet')
    q = q[q.phase.isin(PHASES) & q.horizon.isin([3, 24])]
    assert len(q) == 51685
    src = {}
    for sid in sorted(q.series_id.unique()):
        f = pd.read_parquet(directory/(sid+'.parquet'), columns=['history_value', 'value'])
        src[sid] = (f.history_value.to_numpy(), f.value.to_numpy())
    assert len(src) == 42
    target.mkdir(parents=True, exist_ok=True)
    for h in (3, 24):
        for phase in PHASES:
            part = q[(q.horizon==h) & (q.phase==phase)].sort_values(['series_id','origin'],kind='stable')
            b = dict(w=part.window_id.to_numpy(dtype=str), sid=part.series_id.to_numpy(dtype=str),
                     d=part.domain.to_numpy(dtype=str), o=part.origin.to_numpy(dtype=np.int64))
            b['x'] = np.stack([src[s][0][o-96:o] for s,o in zip(b['sid'], b['o'])])
            b['y'] = np.stack([src[s][1][o:o+h] for s,o in zip(b['sid'], b['o'])])
            assert np.isfinite(b['x']).all() and np.isfinite(b['y']).all()
            file = f'{phase}_h{h}.npz'
            assert signatures(b)==catalog[file], 'Source values or window order differ in '+file
            np.savez_compressed(target/file, **b)
            print('Verified original inputs', file, b['x'].shape, b['y'].shape)
# (task, domain_label, variable, freq_label, period, max_series, max_origins_per_series)
TASK_SPECS = [
    ('ett1/H',          'energy',     'transformer load and oil temperature', '1h',    24,  7, 32),
    ('jena_weather/H',  'nature',     'meteorological measurement',           '1h',    24, 21, 10),
    ('bizitobs_l2c/H',  'cloudops',   'IT service telemetry',                 '1h',    24,  7, 11),
    ('SZ_TAXI/15T',     'transport',  'urban traffic speed',                  '15min', 96, 24, 10),
    ('covid_deaths',    'healthcare', 'daily reported deaths',                '1D',     7, 120, 1),
    ('restaurant',      'sales',      'daily restaurant visitors',            '1D',     7, 60,  2),
    ('m4_hourly',       'multi',      'hourly benchmark observation',         '1h',    24, 60,  3),
]

H = 24
L = 96

def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()

def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_arrow_series(task_dir):
    import pyarrow as pa
    import pyarrow.ipc as ipc
    af = task_dir / 'data-00000-of-00001.arrow'
    with pa.memory_map(str(af), 'r') as src:
        try:
            tbl = ipc.open_stream(src).read_all()
        except Exception:
            src.seek(0)
            tbl = ipc.open_file(src).read_all()
    item_ids = tbl['item_id'].to_pylist() if 'item_id' in tbl.column_names else [str(i) for i in range(len(tbl))]
    targets = tbl['target'].to_pylist()
    series_list = []
    for rid, raw in zip(item_ids, targets):
        if len(raw) and isinstance(raw[0], list):
            for ch_idx, ch in enumerate(raw):
                arr = np.asarray(ch, dtype=np.float64)
                series_list.append((f'{rid}_ch{ch_idx}', arr))
        else:
            arr = np.asarray(raw, dtype=np.float64)
            series_list.append((str(rid), arr))
    return series_list, sha_file(af)

def build_locked_cohort(RAW, BASE, *, next_block=False):
    windows_x, windows_y, windows_ids, windows_sids, windows_tasks, windows_doms = [], [], [], [], [], []
    windows_mu, windows_sd, windows_s1, windows_sm, windows_origins = [], [], [], [], []
    attributes = {}
    task_manifest = []

    for task, dom, var_desc, freq, period, max_series, max_orig in TASK_SPECS:
        tkey = task.replace('/', '__')
        series_list, arrow_sha = load_arrow_series(RAW / tkey if (RAW / tkey).is_dir() else RAW / task)
        # Deterministic SHA-256 hash order of eligible series
        eligible = []
        for sname, arr in series_list:
            n = len(arr)
            # Need at least L + H points and a clean causal prefix for scaling
            if n < L + H + period:
                continue
            test_len = max(H, min(int(math.ceil(0.10 * n)), 40 * H))
            test_start = n - test_len
            if test_start < L + period:
                test_start = L + period
                test_len = n - test_start
            if test_len < H:
                continue
            # All non-overlapping candidate origins strictly inside [test_start, n - H]
            cand_origins = list(range(test_start, n - H + 1, H))
            valid_origins = []
            for o in cand_origins:
                hist = arr[o - L:o]
                fut = arr[o:o + H]
                if np.isfinite(hist).all() and np.isfinite(fut).all():
                    valid_origins.append(o)
            if not valid_origins:
                continue
            # Causal training slice strictly before test_start
            prefix = arr[:test_start]
            fin = prefix[np.isfinite(prefix)]
            if len(fin) < 20:
                continue
            mu = float(np.mean(fin))
            sd = float(np.std(fin))
            if not np.isfinite(sd) or sd < 1e-8:
                continue
            d1 = np.abs(prefix[1:] - prefix[:-1]); d1 = d1[np.isfinite(d1)]
            dm = np.abs(prefix[period:] - prefix[:-period]); dm = dm[np.isfinite(dm)]
            s1 = float(np.mean(d1)) if len(d1) and np.mean(d1) > 1e-8 else sd
            sm = float(np.mean(dm)) if len(dm) and np.mean(dm) > 1e-8 else s1
            eligible.append((sha_text(f'gift20261216/{task}/{sname}'), sname, arr, valid_origins, mu, sd, s1, sm, test_start, n))

        eligible.sort(key=lambda z: z[0])
        start = max_series if next_block else 0
        chosen = eligible[start:start + max_series]
        n_win_task = 0
        for _, sname, arr, valid_origins, mu, sd, s1, sm, test_start, n in chosen:
            if len(valid_origins) <= max_orig:
                sel_o = valid_origins
            else:
                idxs = np.linspace(0, len(valid_origins) - 1, max_orig).round().astype(int)
                sel_o = [valid_origins[i] for i in sorted(set(idxs.tolist()))]
            sid = f'gift_{tkey}__{sname}'
            attributes[sid] = dict(
                domain=dom,
                variable=var_desc,
                frequency=freq,
                units='source units',
                sft_mean=mu,
                sft_std=sd,
                task=task,
                period=period,
            )
            for o in sel_o:
                wid = sha_text(f'gift20261216/{sid}/{o}/{H}')[:24]
                windows_x.append(arr[o - L:o])
                windows_y.append(arr[o:o + H])
                windows_ids.append(wid)
                windows_sids.append(sid)
                windows_tasks.append(task)
                windows_doms.append(dom)
                windows_mu.append(mu)
                windows_sd.append(sd)
                windows_s1.append(s1)
                windows_sm.append(sm)
                windows_origins.append(o)
                n_win_task += 1

        task_manifest.append(dict(
            task=task, domain=dom, frequency=freq, period=period,
            arrow_sha256=arrow_sha, eligible_series=len(eligible),
            selected_series=len(chosen), windows=n_win_task,
        ))
        print(f'LOCKED {task:<16} ({dom:<10}): series={len(chosen):>3}/{len(eligible):<3} windows={n_win_task:>4}')

    x = np.asarray(windows_x, dtype=np.float64)
    y = np.asarray(windows_y, dtype=np.float64)
    ids = np.asarray(windows_ids)
    sids = np.asarray(windows_sids)
    tasks_arr = np.asarray(windows_tasks)
    doms_arr = np.asarray(windows_doms)
    mu_arr = np.asarray(windows_mu, dtype=np.float64)[:, None]
    sd_arr = np.asarray(windows_sd, dtype=np.float64)[:, None]
    s1_arr = np.asarray(windows_s1, dtype=np.float64)
    sm_arr = np.asarray(windows_sm, dtype=np.float64)
    orig_arr = np.asarray(windows_origins, dtype=np.int64)
    assert len(set(ids.tolist())) == len(ids) and np.isfinite(x).all() and np.isfinite(y).all()

    (BASE / 'inputs').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(BASE / 'histories.npz', x=x, sid=sids, d=doms_arr, w=ids, task=tasks_arr)
    np.savez_compressed(BASE / 'inputs/h24.npz', histories=x, series=sids, ids=ids, mu=mu_arr, sd=sd_arr)
    np.savez_compressed(BASE / 'targets_sealed.npz', y=y, w=ids, sid=sids, task=tasks_arr, d=doms_arr, s1=s1_arr, sm=sm_arr, origin=orig_arr)
    (BASE / 'attributes.json').write_text(json.dumps(attributes, indent=2))
    lock = dict(
        horizon=H, history_length=L, total_windows=len(ids),
        total_series=len(attributes), tasks=task_manifest,
        histories_sha=sha_file(BASE / 'histories.npz'),
        inputs_h24_sha=sha_file(BASE / 'inputs/h24.npz'),
        targets_sha=sha_file(BASE / 'targets_sealed.npz'),
        attributes_sha=sha_file(BASE / 'attributes.json'),
    )
    (BASE / 'lock.json').write_text(json.dumps(lock, indent=2))
    print(f'TOTAL LOCKED: {len(attributes)} series, {len(ids)} windows across {sum(row["windows"]>0 for row in task_manifest)} GIFT-Eval tasks')
    return lock


def main():
    if not __debug__:
        raise RuntimeError('Checks require Python assertions.')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--gift', type=Path, required=True, help='7 directories, e.g. ett1__H or ett1/H')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('Choose a new output directory.')
    expected = json.loads((WORK/'inputs/index/gift_lock.json').read_text())
    real_data(a.prepared, a.out/'trajectory_audit')
    dest = a.out/'sprint_20261216/gift_eval'
    made = build_locked_cohort(a.gift, dest)
    assert made['tasks'] == expected['tasks']
    with np.load(dest/'histories.npz', allow_pickle=False) as z:
        assert signature(z['x']) == json.loads((WORK/'inputs/index/fingerprints.json').read_text())['gift_history']
    with np.load(dest/'targets_sealed.npz', allow_pickle=False) as z:
        assert {k:signature(z[k]) for k in z.files} == json.loads((WORK/'inputs/index/fingerprints.json').read_text())['gift_labels']
    print('Verified seven task manifests, fitting inputs, and external histories and targets.')


if __name__ == '__main__':
    main()
