"""Data loading, tokenization, prompt sampling and scoring shared by model fits."""
import io, zipfile
from pathlib import Path
import numpy as np
import torch
from features_v2 import DOMAINS, build_semantic_prompt_v2
from tsfoundation.losses import Q_MEDIAN_IDX

def load_npz_ram(path: Path):
    with np.load(path, allow_pickle=False) as d:
        out = {k: d[k] for k in d.files}
    for k in ('w', 'sid', 'd', 'u', 'task'):
        if k in out:
            out[k] = out[k].astype(str)
    return out


def read_zip_npz(z: zipfile.ZipFile, name: str):
    with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def tokenize_prompts_dedup(texts, tok):
    """Deduplicate identical prompt strings before tokenization for speed & minimal RAM."""
    uniq = sorted(set(texts))
    enc = tok(uniq, return_tensors='pt', padding=True, truncation=True, max_length=72, add_special_tokens=True)
    t2i = {s: i for i, s in enumerate(uniq)}
    idx = np.array([t2i[s] for s in texts], dtype=np.int64)
    return enc['input_ids'], enc['attention_mask'], idx


def make_real_prompts(sids, doms, feats, horizon, meta, blank=False, rng=None, p_drop=0.0, vary_style=False):
    texts = []
    n = len(sids)
    for i in range(n):
        use_blank = blank or (rng is not None and p_drop > 0.0 and rng.random() < p_drop)
        st = int(rng.integers(0, 3)) if (vary_style and rng is not None and not use_blank) else 0
        e = meta.get(str(sids[i]), {})
        texts.append(build_semantic_prompt_v2(
            domain=str(doms[i]),
            variable=str(e.get('variable', 'time series')),
            units=str(e.get('units', 'units')),
            frequency=str(e.get('frequency', 'regular')),
            horizon=horizon,
            p_star=int(feats['p_star'][i]),
            best_r=float(feats['best_r'][i]),
            zero_frac=float(feats['zero_frac'][i]),
            slope=float(feats['step_slope24'][i]),
            nonneg=bool(feats['all_nonneg'][i]),
            blank=use_blank,
            style=st,
        ))
    return texts


def make_synth_prompts(ds, feats, horizon, rng, p_drop=0.10):
    texts = []
    n = len(ds['d'])
    for i in range(n):
        use_blank = (rng.random() < p_drop)
        st = int(rng.integers(0, 3)) if not use_blank else 0
        texts.append(build_semantic_prompt_v2(
            domain=str(ds['d'][i]),
            variable=str(ds['variable'][i]),
            units=str(ds['units'][i]),
            frequency=str(ds['frequency'][i]),
            horizon=horizon,
            p_star=int(feats['p_star'][i]),
            best_r=float(feats['best_r'][i]),
            zero_frac=float(feats['zero_frac'][i]),
            slope=float(feats['step_slope24'][i]),
            nonneg=bool(feats['all_nonneg'][i]),
            blank=use_blank,
            style=st,
        ))
    return texts


def score_6dom(y_true, y_q, sids, doms, scales):
    med = y_q[:, :, Q_MEDIAN_IDX]
    q10, q90 = y_q[:, :, 0], y_q[:, :, 4]
    dom_mase, dom_mae, series_mase = {}, {}, []
    for d in DOMAINS:
        m = (doms == d)
        if not m.any():
            continue
        sm_list, mae_list = [], []
        for s in sorted(set(sids[m].tolist())):
            ms = m & (sids == s)
            mae = float(np.mean(np.abs(med[ms] - y_true[ms])))
            mase = mae / float(scales[s]['sm'])
            sm_list.append(mase)
            mae_list.append(mae)
            series_mase.append(mase)
        dom_mase[d] = float(np.mean(sm_list))
        dom_mae[d] = float(np.mean(mae_list))
    macro6 = float(np.mean(list(dom_mase.values())))
    macro5_nobike = float(np.mean([v for k, v in dom_mase.items() if k != 'mobility']))
    eq42 = float(np.mean(series_mase))
    cov80 = float(np.mean((y_true >= q10) & (y_true <= q90)))
    cross = int((np.diff(y_q, axis=-1) < 0.0).any(axis=-1).sum())
    return {
        'macro6': macro6,
        'macro5_nobike': macro5_nobike,
        'eq42': eq42,
        'cov80': cov80,
        'crossings': cross,
        'dom_mase': dom_mase,
        'dom_mae': dom_mae,
    }


def score_gift(y_pred_med, tg):
    by_task = {}
    for task in sorted(set(tg['task'].tolist())):
        tm = (tg['task'] == task)
        sids = tg['sid'][tm]
        y = tg['y'][tm]
        sm = tg['sm'][tm]
        p = y_pred_med[tm]
        vals = [float(np.mean(np.abs(p[sids == s] - y[sids == s])) / sm[sids == s][0]) for s in sorted(set(sids.tolist()))]
        by_task[task] = float(np.mean(vals))
    return {
        'median': float(np.median(list(by_task.values()))),
        'mean': float(np.mean(list(by_task.values()))),
        'gmean': float(np.exp(np.mean(np.log(list(by_task.values()))))),
        'by_task': by_task,
    }
