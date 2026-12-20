"""Fit optional supervised and preference-augmented calibration on matched target windows.
Inactive domains reuse the corresponding Stage-1 output. Aggregate forecasts by the arithmetic mean.
"""
import argparse, hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
sys.path.insert(0, str(HERE))

from tsfoundation.train_direct import load_llama_4bit
from tsfoundation.adaptation import load_trainable_state
from features_v25 import DOMAINS, N_BASIS_V25, extract_causal_features_v25
from model_v25 import SpectralBasisGatedLLMv25
from train_pilot_v2 import load_npz_ram, read_zip_npz, tokenize_prompts_dedup, make_real_prompts, score_6dom
from stage2_igatpa_v2 import (
    REPO, RUNS_DIR, LLAMA_DIR, SERIES_META_PATH,
    extract_stage1_logits, StructuredCalibrator, eval_cal_raw, adapt_domain_guarded,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--horizon', type=int, required=True, choices=[3, 24])
    ap.add_argument('--ckpt_dirs', nargs='+', required=True)
    ap.add_argument('--out_dir', type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if len(set(Path(x).name for x in args.ckpt_dirs))!=len(args.ckpt_dirs):
        ap.error('Each model must have its own directory name')
    device = torch.device('cuda:0')
    meta = json.loads(SERIES_META_PATH.read_text())
    z = zipfile.ZipFile(REPO / 'evidence/direct_predictions_evidence.zip')
    scales = json.loads(z.read('causal_scales.json'))['scales']

    pref = load_npz_ram(RUNS_DIR / f'trajectory_audit/preference_train_h{args.horizon}.npz')
    pref_f = extract_causal_features_v25(pref['x'], args.horizon)
    pref_yn = ((pref['y'].astype(np.float64) - pref_f['win_mean']) / pref_f['scale']).astype(np.float32)

    art = [read_zip_npz(z, f'joined/{d}_h{args.horizon}.npz') for d in DOMAINS]
    tst_x = np.concatenate([b['history'] for b in art])
    tst_y = np.concatenate([b['truth'] for b in art]).astype(np.float64)
    tst_sid = np.concatenate([b['series'].astype(str) for b in art])
    tst_d = np.concatenate([np.full(len(b['series']), d) for b, d in zip(art, DOMAINS)])
    tst_ids = np.concatenate([b['ids'] for b in art])
    tst_f = extract_causal_features_v25(tst_x, args.horizon)

    backbone, tok = load_llama_4bit(str(LLAMA_DIR))
    model = SpectralBasisGatedLLMv25(backbone, args.horizon)
    for mod in (model.coarse_proj, model.fine_proj, model.recent_proj, model.stats_proj,
                model.query_proj, model.soft_norm, model.out_norm, model.head):
        mod.to(device=device, dtype=torch.float32)
    model.step_emb.data = model.step_emb.data.to(device=device, dtype=torch.float32)

    pp, pm, pi = tokenize_prompts_dedup(make_real_prompts(pref['sid'], pref['d'], pref_f, args.horizon, meta), tok)
    tp, tm, ti = tokenize_prompts_dedup(make_real_prompts(tst_sid, tst_d, tst_f, args.horizon, meta), tok)

    p_basis_t = torch.from_numpy(pref_f['basis']).to(device)
    p_zfl_t = torch.from_numpy(pref_f['z_floor']).to(device)
    p_yn_t = torch.from_numpy(pref_yn).to(device)
    p_zl_t = torch.from_numpy(pref_f['z_last']).to(device)
    p_negs_t = [torch.from_numpy(pref_f[k]).to(device) for k in ('neg_pers', 'neg_ema', 'neg_seas24')]

    t_basis_t = torch.from_numpy(tst_f['basis']).to(device)
    t_zfl_t = torch.from_numpy(tst_f['z_floor']).to(device)

    all_preds = {}
    report = {'version': 'v2.5', 'horizon': args.horizon, 'n_calibrator_params': N_BASIS_V25 + 8, 'runs': {}}

    report.update(pooling='arithmetic_mean_float64', inactive='stage1_cache')
    for rd_str in args.ckpt_dirs:
        rd = Path(rd_str)
        name = rd.name
        load_trainable_state(model, rd / 'stage1_best.pt')
        p_rq, p_gl = extract_stage1_logits(model, pref_f, pp, pm, pi, device, batch_size=96)
        t_rq, t_gl = extract_stage1_logits(model, tst_f, tp, tm, ti, device, batch_size=96)
        p_rq_t, p_gl_t = torch.from_numpy(p_rq).to(device), torch.from_numpy(p_gl).to(device)
        t_rq_t, t_gl_t = torch.from_numpy(t_rq).to(device), torch.from_numpy(t_gl).to(device)

        with np.load(rd/'test_stage1.npz', allow_pickle=False) as z1:
            if not (np.array_equal(z1['d'],tst_d) and np.array_equal(z1['sid'],tst_sid)
                    and np.array_equal(z1['ids'],tst_ids)):
                raise ValueError('Mismatched Stage-1 test order')
            sh_yq = z1['y_q'].astype(np.float32)
        sh_sc = score_6dom(tst_y, sh_yq, tst_sid, tst_d, scales)
        all_preds.setdefault('shared', []).append(sh_yq)
        report['runs'][name] = {'shared': sh_sc, 'arms': {}}
        print(f'\n[{name}] Shared m6={sh_sc["macro6"]:.5f} nb5={sh_sc["macro5_nobike"]:.5f} cov={sh_sc["cov80"]*100:.1f}% cr={sh_sc["crossings"]}', flush=True)

        seed_tag = name.split('_s')[-1] if '_s' in name else '11'
        for cap_k in (50, 512):
            for mode, pref_w in (('sft', 0.0), ('igatpa', 0.25)):
                arm = f'k{cap_k}_{mode}'
                comb = np.zeros_like(sh_yq)
                dom_info = {}
                for dom in DOMAINS:
                    d_idx = np.flatnonzero(pref['d'] == dom)
                    # Exact deterministic hash selection across the 50%-65% adaptation window (matching v1/v6 protocol)
                    order = sorted(d_idx.tolist(), key=lambda i: hashlib.sha256(f'{seed_tag}/{pref["w"][i]}'.encode()).hexdigest())
                    sel = np.array(order[:min(cap_k, len(order))], dtype=np.int64)
                    cal, info = adapt_domain_guarded(
                        p_rq_t, p_gl_t, p_basis_t, p_zfl_t, p_yn_t, p_zl_t, p_negs_t,
                        pref_f['win_mean'], pref_f['scale'], pref_f['all_nonneg'],
                        pref['y'].astype(np.float64), pref['sid'], pref['o'], sel,
                        args.horizon, scales, pref_w=pref_w,
                    )
                    t_idx = np.flatnonzero(tst_d == dom)
                    if info['activated']:
                        comb[t_idx] = eval_cal_raw(cal, t_rq_t, t_gl_t, t_basis_t, t_zfl_t, tst_f['win_mean'], tst_f['scale'], tst_f['all_nonneg'], t_idx)
                    else:
                        comb[t_idx] = sh_yq[t_idx]
                    if info['activated']:
                        state = {k: v.detach().cpu().tolist() for k,v in cal.named_parameters()}
                        info['parameters'] = state
                    dom_info[dom] = info
                sc = score_6dom(tst_y, comb, tst_sid, tst_d, scales)
                all_preds.setdefault(arm, []).append(comb)
                n_act = sum(1 for v in dom_info.values() if v['activated'])
                report['runs'][name]['arms'][arm] = {'score': sc, 'n_activated': n_act, 'domains': dom_info}
                print(f'  {arm:12s} | m6={sc["macro6"]:.5f} (d={sh_sc["macro6"]-sc["macro6"]:+.5f}) nb5={sc["macro5_nobike"]:.5f} cov={sc["cov80"]*100:.1f}% cr={sc["crossings"]} act={n_act}/6', flush=True)
                np.savez_compressed(args.out_dir / f'{name}_{arm}.npz', y_q=comb, d=tst_d, sid=tst_sid, ids=tst_ids)

    if len(args.ckpt_dirs) >= 2:
        print('\n=== ENSEMBLE STAGE-2 SUMMARY (v2.5) ===', flush=True)
        sh_ens = score_6dom(tst_y, np.mean(all_preds['shared'], axis=0, dtype=np.float64), tst_sid, tst_d, scales)
        report['ensemble'] = {'shared': sh_ens}
        print(f'  {"shared":12s} | m6={sh_ens["macro6"]:.5f} nb5={sh_ens["macro5_nobike"]:.5f} cov={sh_ens["cov80"]*100:.1f}% cr={sh_ens["crossings"]}', flush=True)
        for arm in ('k50_sft', 'k50_igatpa', 'k512_sft', 'k512_igatpa'):
            ens_yq = np.mean(all_preds[arm], axis=0, dtype=np.float64)
            sc = score_6dom(tst_y, ens_yq, tst_sid, tst_d, scales)
            report['ensemble'][arm] = sc
            print(f'  {arm:12s} | m6={sc["macro6"]:.5f} (d={sh_ens["macro6"]-sc["macro6"]:+.5f}) nb5={sc["macro5_nobike"]:.5f} cov={sc["cov80"]*100:.1f}% cr={sc["crossings"]}', flush=True)
            np.savez_compressed(args.out_dir / f'ensemble_{arm}.npz', y_q=ens_yq, d=tst_d, sid=tst_sid, ids=tst_ids)

    (args.out_dir / f'stage2_v25_h{args.horizon}_summary.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
