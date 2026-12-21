#!/usr/bin/env python3
"""Independent CPU verification suite for the TS-Foundation reproducibility release.

Usage (from the repository root):
    python3 -I -B scripts/verify_reproducibility.py --legacy
    python3 -I -B scripts/verify_reproducibility.py --legacy --plot   # historical figures
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / 'results'
EVIDENCE_DIR = REPO_ROOT / 'evidence'
ARCHIVES_DIR = REPO_ROOT / 'archives'

DOMAINS = ('electricity', 'environment', 'finance', 'industrial', 'mobility', 'retail')
PERIODS = {'electricity': 96, 'environment': 24, 'finance': 5, 'industrial': 12, 'mobility': 24, 'retail': 7}
GIFT_TASKS = ('ett1/H', 'jena_weather/H', 'bizitobs_l2c/H', 'SZ_TAXI/15T', 'covid_deaths', 'restaurant', 'm4_hourly')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def per_series_mase(pred: np.ndarray, truth: np.ndarray, sids: np.ndarray, scales: dict):
    uniq = sorted(set(sids.tolist()))
    series_vals = {}
    win_mase = np.zeros(len(truth), dtype=np.float64)
    for s in uniq:
        m = sids == s
        wm = np.mean(np.abs(pred[m] - truth[m]), axis=1) / scales[s]['sm']
        win_mase[m] = wm
        series_vals[s] = float(np.mean(wm))
    return series_vals, win_mase


def paired_bootstrap_macro(ours_by_dom: dict, base_by_dom: dict, n_boot: int = 10000, seed: int = 20261216) -> dict:
    rng = np.random.default_rng(seed)
    dom_deltas = {}
    series_wins, series_total = 0, 0
    for d in DOMAINS:
        o_s, _, _ = ours_by_dom[d]
        b_s, _, _ = base_by_dom[d]
        dom_deltas[d] = float(np.mean(list(b_s.values())) - np.mean(list(o_s.values())))
        for s in o_s:
            series_total += 1
            if o_s[s] < b_s[s]:
                series_wins += 1
    macro_delta = float(np.mean(list(dom_deltas.values())))

    dom_boot = np.zeros((len(DOMAINS), n_boot), dtype=np.float64)
    dom_series_boot = np.zeros((len(DOMAINS), n_boot), dtype=np.float64)
    for di, d in enumerate(DOMAINS):
        o_s, o_w, sids = ours_by_dom[d]
        _, b_w, _ = base_by_dom[d]
        uniq = sorted(o_s.keys())
        s_boots = np.zeros((len(uniq), n_boot), dtype=np.float64)
        s_diffs = np.zeros(len(uniq), dtype=np.float64)
        for si, s in enumerate(uniq):
            m = sids == s
            diff_w = b_w[m] - o_w[m]
            s_diffs[si] = float(np.mean(diff_w))
            idx = rng.integers(0, len(diff_w), size=(n_boot, len(diff_w)))
            s_boots[si] = diff_w[idx].mean(axis=1)
        dom_boot[di] = s_boots.mean(axis=0)
        s_idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        dom_series_boot[di] = s_diffs[s_idx].mean(axis=1)

    macro_w = dom_boot.mean(axis=0)
    macro_s = dom_series_boot.mean(axis=0)
    return {
        'macro_delta': macro_delta,
        'win_ci_lo': float(np.quantile(macro_w, 0.025)),
        'win_ci_hi': float(np.quantile(macro_w, 0.975)),
        'win_p': float(np.mean(macro_w <= 0.0)),
        'series_ci_lo': float(np.quantile(macro_s, 0.025)),
        'series_ci_hi': float(np.quantile(macro_s, 0.975)),
        'series_wins': series_wins,
        'series_total': series_total,
    }


def block_bootstrap_dev(y, p_ctrl, p_arm, sids, dates, block: int = 3, n_boot: int = 5000, seed: int = 20261216) -> dict:
    ae_c = np.abs(p_ctrl - y).mean(axis=1)
    ae_a = np.abs(p_arm - y).mean(axis=1)
    uniq_s = sorted(set(sids.tolist()))
    obs_gain = float(np.mean([ae_c[sids == s].mean() - ae_a[sids == s].mean() for s in uniq_s]))
    series_won = int(sum(1 for s in uniq_s if ae_a[sids == s].mean() < ae_c[sids == s].mean()))

    uniq_d = sorted(set(dates.tolist()))
    nd = len(uniq_d)
    d_to_idx = {d: np.where(dates == d)[0] for d in uniq_d}
    days_won = 0
    lodo = []
    for d in uniq_d:
        m = dates == d
        ss = sorted(set(sids[m].tolist()))
        if float(np.mean([ae_c[m & (sids == s)].mean() - ae_a[m & (sids == s)].mean() for s in ss])) > 0:
            days_won += 1
        mo = ~m
        sso = sorted(set(sids[mo].tolist()))
        lodo.append(float(np.mean([ae_c[mo & (sids == s)].mean() - ae_a[mo & (sids == s)].mean() for s in sso])))

    rng = np.random.default_rng(seed)
    mat_c = np.full((nd, len(uniq_s)), np.nan)
    mat_a = np.full((nd, len(uniq_s)), np.nan)
    s_idx = {s: i for i, s in enumerate(uniq_s)}
    for di, d in enumerate(uniq_d):
        for idx in d_to_idx[d]:
            si = s_idx[sids[idx]]
            if np.isnan(mat_c[di, si]):
                mat_c[di, si], mat_a[di, si] = ae_c[idx], ae_a[idx]
            else:
                m = (dates == d) & (sids == uniq_s[si])
                mat_c[di, si], mat_a[di, si] = ae_c[m].mean(), ae_a[m].mean()
    diff_mat = mat_c - mat_a
    n_blocks = math.ceil(nd / block)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, nd, size=n_blocks)
        sel = np.concatenate([(st + np.arange(block)) % nd for st in starts])[:nd]
        boots[b] = np.nanmean(np.nanmean(diff_mat[sel], axis=0))
    return {
        'gain': obs_gain,
        'lodo_min': min(lodo),
        'days_won': days_won,
        'n_dates': nd,
        'series_won': series_won,
        'n_series': len(uniq_s),
        'ci95_lo': float(np.percentile(boots, 2.5)),
        'ci95_hi': float(np.percentile(boots, 97.5)),
    }


def run_package_smoke_test() -> str:
    """Verify tsfoundation modules import, preserve affine invariance, and run forward/backward."""
    sys.path.insert(0, str(REPO_ROOT / 'src'))
    from tsfoundation.features import apply_cpsc_shifts, extract_causal_features

    rng = np.random.default_rng(0)
    x = rng.normal(loc=100.0, scale=15.0, size=(8, 96))
    y = rng.normal(loc=100.0, scale=15.0, size=(8, 24))
    f1 = extract_causal_features(x, horizon=24)
    f2 = extract_causal_features(3.5 * x - 42.0, horizon=24)
    assert np.allclose(f1['basis'], f2['basis'], atol=1e-5)

    shifted = apply_cpsc_shifts(
        x, y, np.full(8, 'electricity'), np.full(8, 's0'), np.array([f'w{i}' for i in range(8)])
    )
    assert shifted['x'].shape == (24, 96) and shifted['y'].shape == (24, 24)
    assert np.allclose(shifted['y'][8:16, 0], x[:, -1])

    try:
        import torch
        from tsfoundation import TSFoundationForecaster
        from tsfoundation.losses import quantile_trajectory_loss
        from tsfoundation.sbg_llm import MatchedTransformerForecaster
    except ImportError:
        return 'affine-invariant basis & CPSC shift causality verified (torch not installed; skipped nn test)'

    model = MatchedTransformerForecaster(horizon=24)
    pids = torch.zeros((8, 1), dtype=torch.long)
    pmask = torch.ones((8, 1), dtype=torch.long)
    q_out = model(
        pids, pmask,
        torch.from_numpy(f1['fine']),
        torch.from_numpy(f1['coarse']),
        torch.from_numpy(f1['recent']),
        torch.from_numpy(f1['stats']),
        torch.from_numpy(f1['q_feat']),
        torch.from_numpy(f1['basis']),
    )
    assert q_out.shape == (8, 24, 5) and model.last_w_gate.shape == (8, 24, 6)
    assert torch.allclose(model.last_w_gate.sum(dim=-1), torch.ones(8, 24), atol=1e-5)
    y_norm = torch.from_numpy(((y - f1['win_mean']) / f1['scale']).astype(np.float32))
    loss = quantile_trajectory_loss(
        q_out, y_norm, torch.from_numpy(f1['z_last']),
        pref_negatives=[torch.from_numpy(f1['neg_pers'])], pref_weight=0.15,
    )
    loss.backward()

    forecaster = TSFoundationForecaster(horizon=24, arch='no_llm', device='cpu')
    quantiles, gates = forecaster.predict(x[:2], return_quantiles=True, return_gates=True)
    assert quantiles.shape == (2, 24, 5) and gates.shape == (2, 24, 6)
    assert np.all(quantiles[:, :, 0] <= quantiles[:, :, 2] + 1e-5)
    assert np.all(quantiles[:, :, 2] <= quantiles[:, :, 4] + 1e-5)
    return 'affine-invariant basis, CPSC shift causality, forecaster API, and torch backward pass verified'


def main() -> None:
    ap = argparse.ArgumentParser(description='Verify all TS-Foundation claims from packaged raw evidence.')
    ap.add_argument('--plot', action='store_true', help='Also run optional figure regeneration script')
    args = ap.parse_args()

    t0 = time.time()
    passed = 0

    def report(cid: int, label: str, ok: bool, detail: str) -> None:
        nonlocal passed
        tag = 'PASS' if ok else 'FAIL'
        print(f'[{tag}] {cid:02d}. {label}: {detail}', flush=True)
        if not ok:
            raise AssertionError(f'Check {cid} ({label}) failed: {detail}')
        passed += 1

    # 1. SHA-256 manifest verification
    sums_path = REPO_ROOT / 'SHA256SUMS'
    n_hashed = 0
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        expected, rel_path = line.split(None, 1)
        rel_path = rel_path.strip().lstrip('*')
        fp = REPO_ROOT / rel_path
        assert fp.is_file(), f'Missing manifest file: {rel_path}'
        assert sha256_file(fp) == expected, f'Checksum mismatch: {rel_path}'
        n_hashed += 1
    report(1, 'SHA256SUMS manifest', True, f'{n_hashed}/{n_hashed} files verified')

    # 2. Core tsfoundation package unit check
    smoke_msg = run_package_smoke_test()
    report(2, 'tsfoundation package smoke test', True, smoke_msg)

    with tempfile.TemporaryDirectory(prefix='tsf_verify_') as tmp_str:
        work = Path(tmp_str)
        ev_direct = work / 'direct'
        ev_ctrl = work / 'controls'
        with zipfile.ZipFile(EVIDENCE_DIR / 'direct_predictions_evidence.zip') as zf:
            zf.extractall(ev_direct)
        with zipfile.ZipFile(EVIDENCE_DIR / 'benchmark_controls_evidence.zip') as zf:
            zf.extractall(ev_ctrl)

        scales_doc = json.loads((ev_direct / 'causal_scales.json').read_text())
        scales = scales_doc['scales']
        assert scales_doc['periods'] == PERIODS

        joined = {h: {} for h in (3, 24)}
        for h in (3, 24):
            for d in DOMAINS:
                with np.load(ev_direct / 'joined' / f'{d}_h{h}.npz', allow_pickle=True) as z:
                    joined[h][d] = {k: z[k] for k in z.files}

        # 3. Unified causal MASE_s denominator check
        base_df = pd.read_csv(RESULTS_DIR / 'main_baseline_mase_by_domain.csv')
        max_err = 0.0
        for h in (3, 24):
            for m in ('Chronos-2', 'Moirai-2', 'TimesFM-2.5', 'full50', 'PatchTST', 'Time-LLM'):
                for d in DOMAINS:
                    sm, _ = per_series_mase(
                        joined[h][d][m].astype(np.float64),
                        joined[h][d]['truth'].astype(np.float64),
                        joined[h][d]['series'].astype(str),
                        scales,
                    )
                    got = float(np.mean(list(sm.values())))
                    ref = float(base_df[(base_df['horizon'] == h) & (base_df['domain'] == d) & (base_df['method'] == m)]['mase_seasonal'].iloc[0])
                    max_err = max(max_err, abs(got - ref))
        report(3, 'Unified causal MASE_s denominators', max_err < 1e-10, f'72 baseline cells, max |diff|={max_err:.2e}')

        def load_direct(run_name: str, stage: str = 'test_stage1.npz'):
            with np.load(ev_direct / 'direct_tsf' / run_name / stage, allow_pickle=True) as z:
                y_q = z['y_q'].astype(np.float64)
                ds = z['d'].astype(str)
                sids = z['sid'].astype(str)
            return {d: {'med': y_q[ds == d, :, 2], 'q10': y_q[ds == d, :, 0], 'q90': y_q[ds == d, :, 4], 'sid': sids[ds == d]} for d in DOMAINS}

        def score_direct(run_name: str, h: int, stage: str = 'test_stage1.npz'):
            preds = load_direct(run_name, stage)
            by_dom = {}
            for d in DOMAINS:
                truth = joined[h][d]['truth'].astype(np.float64)
                sids = joined[h][d]['series'].astype(str)
                assert np.array_equal(sids, preds[d]['sid']) and np.all(np.isfinite(preds[d]['med']))
                s_map, w_mase = per_series_mase(preds[d]['med'], truth, sids, scales)
                by_dom[d] = (s_map, w_mase, sids)
            macro = float(np.mean([np.mean(list(by_dom[d][0].values())) for d in DOMAINS]))
            return macro, by_dom, preds

        # 4. Flagship 3-seed & 3-seed ensemble recomputation
        s3_csv = pd.read_csv(RESULTS_DIR / 'flagship_3seed_summary.csv')
        flag_runs = {
            3: ('v4shift_llama_domain_h3_s11', 'v4shift6_llama_domain_h3_s29', 'v4shift_llama_domain_h3_s47'),
            24: ('v4shift_llama_domain_h24_s11', 'v4shift_llama_domain_h24_s29', 'v4shift_llama_domain_h24_s47'),
        }
        flag_objs = {}
        summary_txt = []
        for h in (3, 24):
            scored = [score_direct(rn, h) for rn in flag_runs[h]]
            macros = [x[0] for x in scored]
            mean_m, sd_m = float(np.mean(macros)), float(np.std(macros, ddof=1))
            ens_dom, avg_dom = {}, {}
            for d in DOMAINS:
                truth = joined[h][d]['truth'].astype(np.float64)
                sids = joined[h][d]['series'].astype(str)
                med_e = np.mean([x[2][d]['med'] for x in scored], axis=0)
                sm_e, wm_e = per_series_mase(med_e, truth, sids, scales)
                ens_dom[d] = (sm_e, wm_e, sids)
                w_avg = np.mean([x[1][d][1] for x in scored], axis=0)
                s_avg = {sid: float(np.mean([x[1][d][0][sid] for x in scored])) for sid in sorted(sm_e)}
                avg_dom[d] = (s_avg, w_avg, sids)
            ens_m = float(np.mean([np.mean(list(ens_dom[d][0].values())) for d in DOMAINS]))
            ref = s3_csv[(s3_csv['horizon'] == h) & (s3_csv['domain'] == 'MACRO_6DOM')].iloc[0]
            assert abs(mean_m - ref['mase_s_mean']) < 1e-10
            assert abs(sd_m - ref['mase_s_sd']) < 1e-10
            assert abs(ens_m - ref['mase_s_ens']) < 1e-10
            flag_objs[h] = (avg_dom, ens_dom)
            summary_txt.append(f'H={h}: {mean_m:.4f}+/-{sd_m:.4f} (ens {ens_m:.4f})')
        report(4, 'Flagship SBG-LLM+CPSC 3-seed & ensemble', True, ' | '.join(summary_txt))

        # 5. Paired bootstrap CIs and 6/6 matched-seed Llama > No-LLM
        boot_csv = pd.read_csv(RESULTS_DIR / 'flagship_paired_bootstrap_ci.csv')
        nollm_wins = 0
        boot_notes = []
        for h in (3, 24):
            avg_dom, ens_dom = flag_objs[h]
            nl_scored = [score_direct(f'v4shift_no_llm_domain_h{h}_s{s}', h) for s in (11, 29, 47)]
            fl_scored = [score_direct(rn, h) for rn in flag_runs[h]]
            nollm_wins += sum(1 for f_s, n_s in zip(fl_scored, nl_scored) if f_s[0] < n_s[0])

            nl_avg = {}
            for d in DOMAINS:
                sids = joined[h][d]['series'].astype(str)
                w_avg = np.mean([x[1][d][1] for x in nl_scored], axis=0)
                s_avg = {sid: float(np.mean([x[1][d][0][sid] for x in nl_scored])) for sid in sorted(nl_scored[0][1][d][0])}
                nl_avg[d] = (s_avg, w_avg, sids)

            targets = []
            for bm in ('Chronos-2', 'Moirai-2', 'TimesFM-2.5'):
                bd = {}
                for d in DOMAINS:
                    sm, wm = per_series_mase(joined[h][d][bm].astype(np.float64), joined[h][d]['truth'].astype(np.float64), joined[h][d]['series'].astype(str), scales)
                    bd[d] = (sm, wm, joined[h][d]['series'].astype(str))
                targets.append((bm, bd))
            targets.append(('v4shift_No-LLM_3seed', nl_avg))
            targets.append(('v4_No-Shift', score_direct(f'v4_llama_domain_h{h}_s11', h)[1]))

            for bname, bobj in targets:
                res = paired_bootstrap_macro(avg_dom, bobj, n_boot=10000, seed=20261216 + h)
                ref = boot_csv[(boot_csv['horizon'] == h) & (boot_csv['ours'] == '3seed_mean_err') & (boot_csv['baseline'] == bname)].iloc[0]
                assert abs(res['macro_delta'] - ref['delta_mase_s']) < 1e-10
                assert abs(res['win_ci_lo'] - ref['win_ci_lo']) < 1e-10
                assert abs(res['win_p'] - ref['win_p']) < 1e-10
                assert res['macro_delta'] > 0 and res['win_p'] < 0.05
                if bname in ('Chronos-2', 'v4shift_No-LLM_3seed'):
                    boot_notes.append(f'H={h} vs {bname}: d={res["macro_delta"]:+.4f}, p={res["win_p"]:.4f}')
            res_ens = paired_bootstrap_macro(ens_dom, targets[0][1], n_boot=10000, seed=20261216 + h)
            assert res_ens['win_ci_lo'] > 0 and res_ens['win_p'] == 0.0
        assert nollm_wins == 6
        report(5, '10k paired bootstrap & 6/6 Llama>No-LLM', True, ' ; '.join(boot_notes))

        # 6. Stage-2 IG-ATPA vs matched SFT
        ig_wins = 0
        ig_parts = []
        for h in (3, 24):
            rn = f'v4shift_llama_domain_h{h}_s11'
            for k in ('k50', 'k512'):
                ms_sft = score_direct(rn, h, f'test_stage2_{k}_sft.npz')[0]
                ms_pref = score_direct(rn, h, f'test_stage2_{k}_pref.npz')[0]
                ig_wins += int(ms_pref < ms_sft)
                ig_parts.append(f'H={h} {k}: {ms_pref:.4f}<{ms_sft:.4f}')
        report(6, 'Stage-2 IG-ATPA vs matched SFT', ig_wins == 4, ', '.join(ig_parts))

        # 7. Spectral gate interpretability & semantic prompt contrast
        g_dom24 = [json.loads((ev_direct / 'direct_tsf' / rn / 'test_stage1_gates.json').read_text()) for rn in flag_runs[24]]
        g_blk24 = [json.loads((ev_direct / 'direct_tsf' / f'v4shift_llama_blank_h24_s{s}/test_stage1_gates.json').read_text()) for s in (11, 47)]
        g_dom3 = [json.loads((ev_direct / 'direct_tsf' / rn / 'test_stage1_gates.json').read_text()) for rn in flag_runs[3][1:]]

        elec_l96_d = float(np.mean([g['electricity']['lag96'] for g in g_dom24]))
        elec_l96_b = float(np.mean([g['electricity']['lag96'] for g in g_blk24]))
        elec_last3 = float(np.mean([g['electricity']['last'] for g in g_dom3]))
        fin_last24 = float(np.mean([g['finance']['last'] for g in g_dom24]))
        ind_mean24 = float(np.mean([g['industrial']['mean'] for g in g_dom24]))
        mob_diur24 = float(np.mean([g['mobility']['lag24'] + g['mobility']['med24'] for g in g_dom24]))

        m_d47, by_d47, _ = score_direct('v4shift_llama_domain_h24_s47', 24)
        m_b47, by_b47, _ = score_direct('v4shift_llama_blank_h24_s47', 24)
        dom_wins_s47 = sum(1 for d in DOMAINS if np.mean(list(by_d47[d][0].values())) < np.mean(list(by_b47[d][0].values())))
        assert elec_l96_d > 0.50 and elec_l96_b < 0.40 and elec_last3 > 0.85
        assert fin_last24 > 0.90 and ind_mean24 > 0.80 and mob_diur24 > 0.65 and dom_wins_s47 == 6
        report(
            7,
            '6-basis spectral routing & prompt contrast',
            True,
            f'elec lag96 dom={elec_l96_d:.3f} vs blk={elec_l96_b:.3f} (H=3 last={elec_last3:.3f}); s47 dom>blk {dom_wins_s47}/6 ({m_d47:.4f} vs {m_b47:.4f})',
        )

        # 8. Text-mode ATPO 3-seed & flipped-pair placebo (Electricity H=24)
        raw_meta = gzip.decompress((ev_ctrl / 'wave1/development_h24.jsonl.gz').read_bytes())
        dev_meta = {r['id']: r for r in (json.loads(ln) for ln in raw_meta.splitlines())}
        with np.load(ev_ctrl / 'wave1/validation_h24.npz', allow_pickle=False) as f:
            me = f['d'] == 'electricity'
            y_e, ids_e, sids_e = f['y'][me].astype(np.float64), f['w'][me].astype(str), f['sid'][me].astype(str)
        dates_e = np.array([dev_meta[i]['first'][:10] for i in ids_e])

        def load_dev_arm(arm: str):
            recs = []
            for bf in sorted((ev_ctrl / 'wave1/batches/electricity' / arm).glob('b*.json')):
                doc = json.loads(bf.read_text())
                recs.extend(doc.get('batched', doc.get('records', [])))
            by_id = {r['id']: r for r in recs}
            return np.asarray([by_id[i]['prediction'] for i in ids_e.tolist()], dtype=np.float64)

        arms = {a: load_dev_arm(a) for a in ('P11', 'P29', 'P47', 'S11', 'S29', 'S47', 'T11', 'T29', 'T47', 'F11')}
        sp = [block_bootstrap_dev(y_e, arms[f'S{s}'], arms[f'P{s}'], sids_e, dates_e) for s in (11, 29, 47)]
        tp = [block_bootstrap_dev(y_e, arms[f'T{s}'], arms[f'P{s}'], sids_e, dates_e) for s in (11, 29, 47)]
        fp = block_bootstrap_dev(y_e, arms['F11'], arms['P11'], sids_e, dates_e)
        ct_csv = pd.read_csv(RESULTS_DIR / 'atpo_electricity_h24_contrasts.csv')
        ref_fp = ct_csv[(ct_csv['domain'] == 'electricity') & (ct_csv['control'] == 'F11') & (ct_csv['arm'] == 'P11') & (ct_csv['mode'] == 'direct')].iloc[0]
        assert abs(fp['gain'] - ref_fp['gain']) < 1e-10
        assert all(g['ci95_lo'] > 0 and g['lodo_min'] > 0 for g in sp + tp + [fp])
        report(
            8,
            'ATPO 3-seed & flipped-pair placebo (H=24)',
            True,
            f'S->P={np.mean([g["gain"] for g in sp]):+.2f} kW, T->P={np.mean([g["gain"] for g in tp]):+.2f} kW, '
            f'F11->P11={fp["gain"]:+.2f} kW [{fp["ci95_lo"]:+.2f},{fp["ci95_hi"]:+.2f}] ({fp["days_won"]}/{fp["n_dates"]}d)',
        )

        # 9. Text-mode H=3 multi-seed records
        h3_files = sorted((ev_ctrl / 'wave1/h3_multiseed').rglob('done.json'))
        h3_test, h3_fails = {}, 0
        for p in h3_files:
            d = json.loads(p.read_text())
            for arm in ('shared', 'truth50', 'full50'):
                k = f'test_{arm}'
                if k in d.get('summary', {}):
                    h3_test.setdefault((d['domain'], arm), []).append(float(d['summary'][k]['equal_series_mae']))
                    h3_fails += int(d['summary'][k]['failures'])
        doms4 = ('environment', 'finance', 'industrial', 'retail')
        full_wins = sum(1 for dom in doms4 if np.mean(h3_test[(dom, 'full50')]) < min(np.mean(h3_test[(dom, 'shared')]), np.mean(h3_test[(dom, 'truth50')])))
        assert h3_fails == 0 and full_wins == 4
        report(9, 'Text-mode H=3 multi-seed records', True, f'{len(h3_files)} files, 0 failures, full50 best on {full_wins}/4 domains')

        # 10. Complete 6/6-domain LODO & history-permutation diagnostic
        lodo_csv = pd.read_csv(RESULTS_DIR / 'lodo_6domain_transfer.csv')
        lodo_new = {}
        for p in sorted((ev_ctrl / 'wave3/lodo').rglob('done.json')):
            doc = json.loads(p.read_text())
            lodo_new[(doc['domain'], doc['variant'])] = doc['summary']
        drops = []
        for dom in ('electricity', 'industrial', 'mobility', 'retail'):
            bk0 = lodo_new[(dom, 'blank')]['test_K0']['equal_series_mae']
            mk0 = lodo_new[(dom, 'mixed')]['test_K0']['equal_series_mae']
            ref_mk0 = float(lodo_csv[(lodo_csv['excluded_domain'] == dom) & (lodo_csv['phase'] == 'test') & (lodo_csv['variant'] == 'mixed') & (lodo_csv['arm'] == 'K0')]['equal_series_mae'].iloc[0])
            assert abs(mk0 - ref_mk0) < 1e-10 and mk0 < bk0
            drops.append(f'{dom[:4]}:{100*(mk0-bk0)/bk0:+.1f}%')
        elec_perm = lodo_new[('electricity', 'mixed')]['val_K0_permuted']['equal_series_mae'] / lodo_new[('electricity', 'mixed')]['val_K0']['equal_series_mae']
        mob_perm = lodo_new[('mobility', 'mixed')]['val_K0_permuted']['equal_series_mae'] / lodo_new[('mobility', 'mixed')]['val_K0']['equal_series_mae']
        assert elec_perm > 3.0 and mob_perm > 1.7
        ov_old = pd.read_csv(ev_ctrl / 'wave3/outer_validation_scores.csv')
        for dom in ('environment', 'finance'):
            sub = ov_old[(ov_old['subset'] == 'all') & (ov_old['domain'] == dom)]
            b0 = float(sub[sub['arm'] == 'blank_source']['MAE'].mean())
            m0 = float(sub[sub['arm'] == 'mixed_source']['MAE'].mean())
            assert m0 < b0
            drops.append(f'{dom[:4]}:{100*(m0-b0)/b0:+.1f}%')
        report(10, '6/6-domain LODO & permutation test', True, f'{", ".join(drops)}; perm elec={elec_perm:.2f}x, mob={mob_perm:.2f}x')

        # 11. Official 7-task GIFT-Eval benchmark (1,078 windows)
        g_root = ev_ctrl / 'wave2/gift_eval'
        with np.load(g_root / 'targets_sealed.npz', allow_pickle=False) as tf:
            gw, gy = tf['w'].astype(str), tf['y'].astype(np.float64)
            gsids, gtasks, gsm = tf['sid'].astype(str), tf['task'].astype(str), tf['sm'].astype(np.float64)
        assert len(gw) == 1078

        def eval_gift(pred_arr):
            t_means = []
            for task in GIFT_TASKS:
                tm = gtasks == task
                s_ms = [float(np.mean(np.abs(pred_arr[tm & (gsids == s)] - gy[tm & (gsids == s)]))) / float(gsm[tm & (gsids == s)][0]) for s in sorted(set(gsids[tm].tolist()))]
                t_means.append(float(np.mean(s_ms)))
            return float(np.mean(t_means)), float(np.median(t_means))

        gift_ov = pd.read_csv(RESULTS_DIR / 'gifteval_7task_overall.csv').set_index('method')
        with np.load(g_root / 'peer_models/Chronos-2/h24/Chronos-2_h24.npz', allow_pickle=False) as pf:
            assert np.array_equal(pf['ids'].astype(str), gw)
            c2_gm, _ = eval_gift(pf['pred'].astype(np.float64))
        assert abs(c2_gm - gift_ov.loc['Chronos-2', 'macro_7task_mase_seasonal']) < 1e-10

        sh_recs = []
        for j in range((len(gw) + 7) // 8):
            sh_recs.extend(json.loads((g_root / f'shared_h24/b{j:03}.json').read_text())['records'])
        assert [r['id'] for r in sh_recs] == gw.tolist()
        sh_gm, _ = eval_gift(np.asarray([r['prediction'] for r in sh_recs], dtype=np.float64))
        sh_fails = sum(bool(r['invalid']) for r in sh_recs)
        assert abs(sh_gm - gift_ov.loc['TS-Foundation (shared)', 'macro_7task_mase_seasonal']) < 1e-10 and sh_fails == 5

        with np.load(ev_direct / 'direct_tsf/v4shift_llama_domain_h24_s11/gift_stage1.npz', allow_pickle=True) as pf:
            imap = {str(w): i for i, w in enumerate(pf['ids'].astype(str))}
            v4_gp = pf['y_q'][np.array([imap[w] for w in gw]), :, 2].astype(np.float64)
        _, v4_med = eval_gift(v4_gp)
        assert abs(v4_med - 0.8271) < 1e-3
        report(11, 'External 7-task GIFT-Eval (1,078 windows)', True, f'Chronos-2={c2_gm:.4f}, Text-shared={sh_gm:.4f} (fails={sh_fails}), Direct task-med={v4_med:.4f}')

        # 12. Original audited chronological, table, and trajectory CPU replay archives
        c_dir = work / 'chrono'
        with zipfile.ZipFile(ARCHIVES_DIR / 'TSF_chronological_replay.zip') as zf:
            zf.extractall(c_dir)
        for script_cmd in (['audit_calendar.py', 'checked_calendar'], ['rescore.py', 'checked_results']):
            r = subprocess.run([sys.executable, '-I', '-B', *script_cmd], cwd=str(c_dir / 'TSF_chronological'), capture_output=True, text=True)
            assert r.returncode == 0, f'{script_cmd} failed: {r.stderr}'

        rt_dir = work / 'tables'
        with zipfile.ZipFile(ARCHIVES_DIR / 'TSF_review_tables.zip') as zf:
            zf.extractall(rt_dir)
        r = subprocess.run([sys.executable, '-I', '-B', 'check_tables.py'], cwd=str(rt_dir / 'TSF_review_tables'), capture_output=True, text=True)
        assert r.returncode == 0, f'check_tables.py failed: {r.stderr}'

        ta_dir = work / 'traj'
        with zipfile.ZipFile(ARCHIVES_DIR / 'TSF_trajectory_audit.zip') as zf:
            zf.extractall(ta_dir)
        r = subprocess.run([sys.executable, '-I', '-B', 'audit.py', '--out', str(work / 'traj_out')], cwd=str(ta_dir / 'TSF_trajectory_audit'), capture_output=True, text=True)
        assert r.returncode == 0, f'trajectory audit.py failed: {r.stderr}'

        report(12, 'Original audited CPU replay suite', True, '4/4 PASS (audit_calendar, rescore, check_tables, trajectory audit)')

        if args.plot:
            fig_out = REPO_ROOT / 'generated_figures'
            env = os.environ.copy()
            env['TSF_RESULTS_DIR'] = str(RESULTS_DIR)
            env['TSF_FIGURES_DIR'] = str(fig_out)
            r = subprocess.run([sys.executable, '-I', '-B', str(REPO_ROOT / 'scripts/plot_figures.py')], env=env, capture_output=True, text=True)
            assert r.returncode == 0, f'plot_figures.py failed: {r.stderr}'
            print(f'[INFO] Optional figures written to {fig_out}')

    print(f'\nVerified {passed}/12 checks in {time.time() - t0:.1f}s.')


if __name__ == '__main__':
    main()
