"""Fit or evaluate TS-Foundation v2.5. See protocol.py for the experiment registry.
Select checkpoints on validation MASE averaged over included domains. Per-domain validation
metrics are also logged for excluded domains. The external suite is a diagnostic.
"""
import argparse, gc, io, json, math, os, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch

os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / 'src'))
sys.path.insert(0, str(HERE))
REPO = Path(os.environ.get('TSF_REPO', next((p for p in WORK.parents if (p/'evidence/direct_predictions_evidence.zip').is_file()), WORK.parent)))
RUNS_DIR = Path(os.environ.get('TSF_RUNS', './runs_evidence'))
GIFT_DIR = RUNS_DIR / 'sprint_20261216/gift_eval'
LLAMA_DIR = Path(os.environ.get('TSF_LLAMA', './models/Meta-Llama-3-8B-Instruct'))
SERIES_META_PATH = Path(os.environ.get('TSF_SERIES_META', WORK / 'inputs/reference/series.json'))

from tsfoundation.losses import Q_MEDIAN_IDX, quantile_trajectory_loss
from tsfoundation.train_direct import load_llama_4bit, seed_all
from tsfoundation.adaptation import save_trainable_state, load_trainable_state

from features_v25 import (
    DOMAINS, BASIS_NAMES_V25, N_BASIS_V25,
    extract_causal_features_v25, apply_cpsc_shifts_v2,
)
from synth_prior_v25 import generate_synthetic_dataset_v25
from model_v25 import SpectralBasisGatedLLMv25, MatchedTransformerForecasterv25
from train_pilot_v2 import (
    load_npz_ram, read_zip_npz, tokenize_prompts_dedup,
    make_real_prompts, make_synth_prompts, score_6dom, score_gift,
)


@torch.no_grad()
def predict_v25(model, feats, pids, pmask, pidx, device, batch_size=64, return_gates=False):
    model.eval()
    n = len(pidx)
    h = model.horizon
    q_all = np.empty((n, h, 5), dtype=np.float32)
    g_all = np.empty((n, h, N_BASIS_V25), dtype=np.float32) if return_gates else None
    use_amp = (device.type == 'cuda')
    for off in range(0, n, batch_size):
        sl = slice(off, min(off + batch_size, n))
        pi = pidx[sl]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            q_out = model(
                pids[pi].to(device), pmask[pi].to(device),
                torch.from_numpy(feats['fine'][sl]).to(device),
                torch.from_numpy(feats['coarse'][sl]).to(device),
                torch.from_numpy(feats['recent'][sl]).to(device),
                torch.from_numpy(feats['stats'][sl]).to(device),
                torch.from_numpy(feats['q_feat'][sl]).to(device),
                torch.from_numpy(feats['basis'][sl]).to(device),
                z_floor=torch.from_numpy(feats['z_floor'][sl]).to(device),
            )
        q_all[sl] = q_out.float().cpu().numpy()
        if return_gates and model.last_w_gate is not None:
            g_all[sl] = model.last_w_gate.float().cpu().numpy()
    y_q = feats['win_mean'][:, :, None] + feats['scale'][:, :, None] * q_all
    nnm = feats['all_nonneg']
    if nnm.any():
        y_q[nnm] = np.maximum(0.0, y_q[nnm])
    if return_gates:
        return y_q.astype(np.float32), g_all
    return y_q.astype(np.float32)


def train_epoch_anchored(
    model, opt, named_lora, named_head, device, batch_size,
    feats, ynorm, pids, pmask, pidx, indices,
    step_start, total_steps, warm_steps, base_lrs,
    anchor_ref=None, anchor_lora_w=0.0, anchor_head_w=0.0,
    delta_weight=0.20, r50_reg=1e-4,
):
    model.train()
    use_amp = (device.type == 'cuda')
    step = step_start
    loss_sum, n_batches = 0.0, 0
    all_params = [p for _, p in named_lora] + [p for _, p in named_head]

    for off in range(0, len(indices), batch_size):
        bi = indices[off:off + batch_size]
        step += 1
        if step <= warm_steps:
            fac = step / max(1, warm_steps)
        else:
            fac = 0.5 * (1.0 + math.cos(math.pi * (step - warm_steps) / max(1, total_steps - warm_steps)))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg['lr'] = blr * max(0.05, fac)

        pi = pidx[bi]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            q_out = model(
                pids[pi].to(device), pmask[pi].to(device),
                torch.from_numpy(feats['fine'][bi]).to(device),
                torch.from_numpy(feats['coarse'][bi]).to(device),
                torch.from_numpy(feats['recent'][bi]).to(device),
                torch.from_numpy(feats['stats'][bi]).to(device),
                torch.from_numpy(feats['q_feat'][bi]).to(device),
                torch.from_numpy(feats['basis'][bi]).to(device),
                z_floor=torch.from_numpy(feats['z_floor'][bi]).to(device),
            )
        loss = quantile_trajectory_loss(
            q_out.float(),
            torch.from_numpy(ynorm[bi]).to(device),
            torch.from_numpy(feats['z_last'][bi]).to(device),
            delta_weight=delta_weight,
        ) + r50_reg * model.last_r50.float().pow(2).mean()

        if anchor_ref is not None:
            if anchor_lora_w > 0.0 and named_lora:
                al = sum((p.float() - anchor_ref[nm]).pow(2).mean() for nm, p in named_lora) / len(named_lora)
                loss = loss + anchor_lora_w * al
            if anchor_head_w > 0.0 and named_head:
                ah = sum((p.float() - anchor_ref[nm]).pow(2).mean() for nm, p in named_head) / len(named_head)
                loss = loss + anchor_head_w * ah

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        loss_sum += float(loss.item())
        n_batches += 1

    return step, loss_sum / max(1, n_batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True, choices=['llama', 'small'])
    ap.add_argument('--horizon', type=int, default=24, choices=[3, 24])
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--stage0_samples', type=int, default=96000)
    ap.add_argument('--stage0_epochs', type=int, default=1)
    ap.add_argument('--stage0_only', action='store_true')
    ap.add_argument('--stage1_epochs', type=int, default=4)
    ap.add_argument('--replay_frac', type=float, default=0.25)
    ap.add_argument('--anchor_lora', type=float, default=400.0)
    ap.add_argument('--anchor_head', type=float, default=15.0)
    ap.add_argument('--batch_size', type=int, default=48)
    ap.add_argument('--cap_real', type=int, default=4500)
    ap.add_argument('--stage0_ckpt', type=Path, default=None)
    ap.add_argument('--blank_prompt', action='store_true')
    ap.add_argument('--no_cpsc', action='store_true')
    ap.add_argument('--exclude_domain', type=str, default='')
    ap.add_argument('--active_basis_k', type=int, default=N_BASIS_V25)
    ap.add_argument('--out_dir', type=Path, required=True)
    args = ap.parse_args()

    if args.stage0_ckpt is not None and not args.stage0_ckpt.is_file():
        ap.error('Requested Stage-0 checkpoint is missing')
    if args.exclude_domain and args.exclude_domain not in DOMAINS:
        ap.error('Unrecognized held-out domain')
    if args.arch=='llama' and (not LLAMA_DIR.is_dir() or not torch.cuda.is_available()):
        ap.error('Set TSF_LLAMA to the local model folder and select a CUDA device')
    if not args.stage0_only and args.stage1_epochs<1:
        ap.error('At least one Stage-1 epoch is required')
    t0_all = time.monotonic()
    seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    args.out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads(SERIES_META_PATH.read_text())
    gift_meta = json.loads((GIFT_DIR / 'attributes.json').read_text()) if args.horizon==24 else {}
    main_zip = zipfile.ZipFile(REPO / 'evidence/direct_predictions_evidence.zip')
    scales = json.loads(main_zip.read('causal_scales.json'))['scales']

    sft_raw = load_npz_ram(RUNS_DIR / f'trajectory_audit/sft_h{args.horizon}.npz')
    sft = {'x': sft_raw['x'], 'y': sft_raw['y'], 'd': sft_raw['d'], 'sid': sft_raw['sid'], 'w': sft_raw['w']} if args.no_cpsc else apply_cpsc_shifts_v2(sft_raw['x'], sft_raw['y'], sft_raw['d'], sft_raw['sid'], sft_raw['w'])
    val = load_npz_ram(RUNS_DIR / f'trajectory_audit/validation_h{args.horizon}.npz')
    train_domains = [d for d in DOMAINS if d != args.exclude_domain]

    print(f'Extracting v2.5 12-basis features for SFT ({len(sft["x"])}) and Val ({len(val["x"])})...', flush=True)
    sft_f = extract_causal_features_v25(sft['x'], args.horizon)
    sft_yn = ((sft['y'].astype(np.float64) - sft_f['win_mean']) / sft_f['scale']).astype(np.float32)
    val_f = extract_causal_features_v25(val['x'], args.horizon)

    art = [read_zip_npz(main_zip, f'joined/{d}_h{args.horizon}.npz') for d in DOMAINS]
    tst_x = np.concatenate([b['history'] for b in art])
    tst_y = np.concatenate([b['truth'] for b in art]).astype(np.float64)
    tst_sid = np.concatenate([b['series'].astype(str) for b in art])
    tst_d = np.concatenate([np.full(len(b['series']), d) for b, d in zip(art, DOMAINS)])
    tst_ids = np.concatenate([b['ids'] for b in art])
    tst_origin = np.concatenate([b['origin'] for b in art])
    tst_f = extract_causal_features_v25(tst_x, args.horizon)

    gift_h = load_npz_ram(GIFT_DIR / 'histories.npz') if args.horizon == 24 else None
    gift_tg = load_npz_ram(GIFT_DIR / 'targets_sealed.npz') if args.horizon == 24 else None
    gift_f = extract_causal_features_v25(gift_h['x'], 24) if args.horizon == 24 else None

    if args.arch == 'llama':
        backbone, tok = load_llama_4bit(str(LLAMA_DIR))
        model = SpectralBasisGatedLLMv25(backbone, args.horizon, active_basis_k=args.active_basis_k)
        for mod in (model.coarse_proj, model.fine_proj, model.recent_proj, model.stats_proj,
                    model.query_proj, model.soft_norm, model.out_norm, model.head):
            mod.to(device=device, dtype=torch.float32)
        model.step_emb.data = model.step_emb.data.to(device=device, dtype=torch.float32)
        val_pids, val_pmask, val_pidx = tokenize_prompts_dedup(make_real_prompts(val['sid'], val['d'], val_f, args.horizon, meta, blank=args.blank_prompt), tok)
        tst_pids, tst_pmask, tst_pidx = tokenize_prompts_dedup(make_real_prompts(tst_sid, tst_d, tst_f, args.horizon, meta, blank=args.blank_prompt), tok)
        if args.horizon == 24:
            gift_pids, gift_pmask, gift_pidx = tokenize_prompts_dedup(make_real_prompts(gift_h['sid'], gift_h['d'], gift_f, 24, gift_meta, blank=args.blank_prompt), tok)
    else:
        tok = None
        model = MatchedTransformerForecasterv25(args.horizon, active_basis_k=args.active_basis_k).to(device)
        val_pids, val_pmask, val_pidx = torch.zeros((1, 1), dtype=torch.long), torch.ones((1, 1), dtype=torch.long), np.zeros(len(val['x']), dtype=np.int64)
        tst_pids, tst_pmask, tst_pidx = val_pids, val_pmask, np.zeros(len(tst_x), dtype=np.int64)
        if args.horizon == 24:
            gift_pids, gift_pmask, gift_pidx = val_pids, val_pmask, np.zeros(len(gift_h['x']), dtype=np.int64)

    named_lora = [(n, p) for n, p in model.named_parameters() if p.requires_grad and 'backbone.' in n]
    named_head = [(n, p) for n, p in model.named_parameters() if p.requires_grad and 'backbone.' not in n]
    n_train = sum(p.numel() for _, p in named_lora + named_head)
    print(f'Model ready: v2.5 arch={args.arch} H={args.horizon} seed={args.seed} k={args.active_basis_k} trainable={n_train:,}', flush=True)

    # ===================== STAGE 0 =====================
    stage0_path = args.out_dir / 'stage0_synth.pt'
    has_s0 = False
    if args.stage0_ckpt is not None and args.stage0_ckpt.is_file():
        print(f'Loading Stage-0 checkpoint from {args.stage0_ckpt}', flush=True)
        load_trainable_state(model, args.stage0_ckpt)
        has_s0 = True
    elif args.stage0_samples > 0 and args.stage0_epochs > 0:
        print(f'\n=== STAGE 0 v2.5: Pure-Math State-Space Synthetic Pretraining ({args.stage0_samples:,} x {args.stage0_epochs} ep) ===', flush=True)
        t_s0 = time.monotonic()
        synth0 = generate_synthetic_dataset_v25(args.stage0_samples, args.horizon, seed=20261219 + args.seed)
        s0_f = extract_causal_features_v25(synth0['x'], args.horizon)
        s0_yn = ((synth0['y'] - s0_f['win_mean']) / s0_f['scale']).astype(np.float32)
        if tok is not None:
            s0_pids, s0_pmask, s0_pidx = tokenize_prompts_dedup(make_synth_prompts(synth0, s0_f, args.horizon, rng, p_drop=1.0 if args.blank_prompt else 0.10), tok)
            base_lrs0 = (8e-4, 1.5e-4)
            groups0 = [{'params': [p for _, p in named_head], 'lr': base_lrs0[0], 'weight_decay': 1e-2},
                       {'params': [p for _, p in named_lora], 'lr': base_lrs0[1], 'weight_decay': 1e-2}]
        else:
            s0_pids, s0_pmask, s0_pidx = val_pids, val_pmask, np.zeros(args.stage0_samples, dtype=np.int64)
            base_lrs0 = (1.5e-3,)
            groups0 = [{'params': [p for _, p in named_head], 'lr': base_lrs0[0], 'weight_decay': 1e-2}]

        opt0 = torch.optim.AdamW(groups0)
        tot_steps0 = math.ceil(args.stage0_samples / args.batch_size) * args.stage0_epochs
        warm0 = max(1, int(0.05 * tot_steps0))
        step0 = 0
        for ep in range(1, args.stage0_epochs + 1):
            perm = rng.permutation(args.stage0_samples)
            step0, tr_loss = train_epoch_anchored(
                model, opt0, named_lora, named_head, device, args.batch_size,
                s0_f, s0_yn, s0_pids, s0_pmask, s0_pidx, perm, step0, tot_steps0, warm0, base_lrs0,
            )
            vq = predict_v25(model, val_f, val_pids, val_pmask, val_pidx, device)
            vsc = score_6dom(val['y'].astype(np.float64), vq, val['sid'], val['d'], scales)
            dom_s = ' '.join(f'{k[:3]}:{v:.3f}' for k, v in vsc['dom_mase'].items())
            print(f'  Stage-0 ep {ep}/{args.stage0_epochs} loss={tr_loss:.4f} | ZERO-SHOT VAL m6={vsc["macro6"]:.4f} nb5={vsc["macro5_nobike"]:.4f} [{dom_s}] ({time.monotonic()-t_s0:.1f}s)', flush=True)

        save_trainable_state(model, stage0_path)
        has_s0 = True
        if args.horizon == 24:
            gq0 = predict_v25(model, gift_f, gift_pids, gift_pmask, gift_pidx, device)
            gsc0 = score_gift(gq0[:, :, Q_MEDIAN_IDX], gift_tg)
            print(f'  Stage-0 ZERO-SHOT GIFT-Eval: med={gsc0["median"]:.4f} gmean={gsc0["gmean"]:.4f} | ' +
                  ' '.join(f'{k[:4]}:{v:.3f}' for k, v in gsc0['by_task'].items()), flush=True)
            np.savez_compressed(args.out_dir / 'gift_stage0.npz', ids=gift_h['w'], pred=gq0[:, :, Q_MEDIAN_IDX], y_q=gq0)
            (args.out_dir / 'stage0_summary.json').write_text(json.dumps({'val': vsc, 'gift': gsc0, 'wall_m': (time.monotonic() - t0_all) / 60.0}, indent=2))
        del opt0, synth0, s0_f, s0_yn
        gc.collect()
        torch.cuda.empty_cache()

    if args.stage0_only and args.horizon == 3:
        (args.out_dir / 'stage0_summary.json').write_text(json.dumps(dict(wall_m=(time.monotonic()-t0_all)/60.),indent=2))
    if args.stage0_only:
        print(f'Stage-0 only complete in {(time.monotonic()-t0_all)/60.0:.1f}m -> {stage0_path}', flush=True)
        return

    # Snapshot Stage-0 anchor weights in float32 on GPU (only ~210 MB!)
    anchor_ref = {n: p.detach().float().clone() for n, p in named_lora + named_head} if (has_s0 and (args.anchor_lora > 0 or args.anchor_head > 0)) else None

    # ===================== STAGE 1 (ANCHORED + REPLAY) =====================
    print(f'\n=== STAGE 1 v2.5: Real + {int(args.replay_frac*100)}% Replay + Anchor(L={args.anchor_lora},H={args.anchor_head}) ({args.stage1_epochs} ep) ===', flush=True)
    t_s1 = time.monotonic()
    dom_indices = {d: np.flatnonzero(sft['d'] == d) for d in train_domains}
    dom_counts = {d: min(len(dom_indices[d]), args.cap_real) for d in train_domains}
    n_real_ep = sum(dom_counts.values())
    n_rep_ep = int(round(n_real_ep * args.replay_frac / max(1e-6, 1.0 - args.replay_frac))) if args.replay_frac > 0 else 0

    if tok is not None:
        base_lrs1 = (6e-4, 1.0e-4) if has_s0 else (1e-3, 1.5e-4)
        groups1 = [{'params': [p for _, p in named_head], 'lr': base_lrs1[0], 'weight_decay': 1e-2},
                   {'params': [p for _, p in named_lora], 'lr': base_lrs1[1], 'weight_decay': 1e-2}]
    else:
        base_lrs1 = (1.0e-3,) if has_s0 else (1.5e-3,)
        groups1 = [{'params': [p for _, p in named_head], 'lr': base_lrs1[0], 'weight_decay': 1e-2}]

    opt1 = torch.optim.AdamW(groups1)
    steps_per_ep1 = math.ceil((n_real_ep + n_rep_ep) / args.batch_size)
    tot_steps1 = steps_per_ep1 * args.stage1_epochs
    warm1 = max(1, int(0.08 * tot_steps1))
    step1, best_val, best_ep = 0, float('inf'), 0
    best_ckpt = args.out_dir / 'stage1_best.pt'
    last_ckpt = args.out_dir / 'stage1_last.pt'
    hist = []

    for ep in range(1, args.stage1_epochs + 1):
        real_idx = np.concatenate([rng.choice(dom_indices[d], size=dom_counts[d], replace=False) for d in train_domains])
        if n_rep_ep > 0:
            rep_ds = generate_synthetic_dataset_v25(n_rep_ep, args.horizon, seed=910000 + args.seed * 100 + ep)
            rep_f = extract_causal_features_v25(rep_ds['x'], args.horizon)
            rep_yn = ((rep_ds['y'] - rep_f['win_mean']) / rep_f['scale']).astype(np.float32)
            mix_f = {k: np.concatenate([sft_f[k][real_idx], rep_f[k]], axis=0)
                     for k in ('fine', 'coarse', 'recent', 'stats', 'q_feat', 'basis', 'z_last', 'z_floor')}
            mix_yn = np.concatenate([sft_yn[real_idx], rep_yn], axis=0)
            if tok is not None:
                rt = make_real_prompts(sft['sid'][real_idx], sft['d'][real_idx],
                                       {k: sft_f[k][real_idx] for k in ('p_star', 'best_r', 'zero_frac', 'step_slope24', 'all_nonneg')},
                                       args.horizon, meta, blank=args.blank_prompt, rng=rng, p_drop=0.10, vary_style=True)
                st_t = make_synth_prompts(rep_ds, rep_f, args.horizon, rng, p_drop=1.0 if args.blank_prompt else 0.10)
                mix_pids, mix_pmask, mix_pidx = tokenize_prompts_dedup(rt + st_t, tok)
            else:
                mix_pids, mix_pmask, mix_pidx = val_pids, val_pmask, np.zeros(len(mix_yn), dtype=np.int64)
        else:
            mix_f = {k: sft_f[k][real_idx] for k in ('fine', 'coarse', 'recent', 'stats', 'q_feat', 'basis', 'z_last', 'z_floor')}
            mix_yn = sft_yn[real_idx]
            if tok is not None:
                rt = make_real_prompts(sft['sid'][real_idx], sft['d'][real_idx],
                                       {k: sft_f[k][real_idx] for k in ('p_star', 'best_r', 'zero_frac', 'step_slope24', 'all_nonneg')},
                                       args.horizon, meta, blank=args.blank_prompt, rng=rng, p_drop=0.10, vary_style=True)
                mix_pids, mix_pmask, mix_pidx = tokenize_prompts_dedup(rt, tok)
            else:
                mix_pids, mix_pmask, mix_pidx = val_pids, val_pmask, np.zeros(len(mix_yn), dtype=np.int64)

        perm = rng.permutation(len(mix_yn))
        step1, tr_loss = train_epoch_anchored(
            model, opt1, named_lora, named_head, device, args.batch_size,
            mix_f, mix_yn, mix_pids, mix_pmask, mix_pidx, perm,
            step1, tot_steps1, warm1, base_lrs1,
            anchor_ref=anchor_ref, anchor_lora_w=args.anchor_lora, anchor_head_w=args.anchor_head,
        )
        vq = predict_v25(model, val_f, val_pids, val_pmask, val_pidx, device)
        vsc = score_6dom(val['y'].astype(np.float64), vq, val['sid'], val['d'], scales)
        val_select = float(np.mean([vsc['dom_mase'][d] for d in train_domains]))
        dom_s = ' '.join(f'{k[:3]}:{v:.3f}' for k, v in vsc['dom_mase'].items())
        mark = ''
        save_trainable_state(model, last_ckpt)
        if val_select < best_val:
            best_val, best_ep = val_select, ep
            save_trainable_state(model, best_ckpt)
            mark = ' *BEST*'
        hist.append({'epoch': ep, 'loss': tr_loss, 'val_select': val_select, 'val_macro6': vsc['macro6'], 'val_nobike': vsc['macro5_nobike'], 'val_dom': vsc['dom_mase']})
        print(f'  Stage-1 ep {ep}/{args.stage1_epochs} loss={tr_loss:.4f} | VAL sel={val_select:.4f} m6={vsc["macro6"]:.4f} nb5={vsc["macro5_nobike"]:.4f} cov={vsc["cov80"]*100:.1f}% cr={vsc["crossings"]} [{dom_s}]{mark} ({time.monotonic()-t_s1:.1f}s)', flush=True)

    # Evaluate the validation-selected state
    load_trainable_state(model, best_ckpt)
    val_final = score_6dom(val['y'].astype(np.float64), predict_v25(model, val_f, val_pids, val_pmask, val_pidx, device), val['sid'], val['d'], scales)
    tq, tg = predict_v25(model, tst_f, tst_pids, tst_pmask, tst_pidx, device, return_gates=True)
    tst_final = score_6dom(tst_y, tq, tst_sid, tst_d, scales)
    gates_dom = {d: {bn: float(tg[tst_d == d, :, bi].mean()) for bi, bn in enumerate(BASIS_NAMES_V25)} for d in DOMAINS}
    np.savez_compressed(args.out_dir / 'test_stage1.npz', y_q=tq, d=tst_d, sid=tst_sid, ids=tst_ids, origin=tst_origin)
    (args.out_dir / 'test_stage1_gates.json').write_text(json.dumps(gates_dom, indent=2))

    gift_final = None
    if args.horizon == 24:
        gq = predict_v25(model, gift_f, gift_pids, gift_pmask, gift_pidx, device)
        gift_final = score_gift(gq[:, :, Q_MEDIAN_IDX], gift_tg)
        np.savez_compressed(args.out_dir / 'gift_stage1.npz', ids=gift_h['w'], pred=gq[:, :, Q_MEDIAN_IDX], y_q=gq)

    summary = {
        'version': 'v2.5', 'arch': args.arch, 'horizon': args.horizon, 'seed': args.seed,
        'blank_prompt': args.blank_prompt, 'no_cpsc': args.no_cpsc,
        'exclude_domain': args.exclude_domain, 'active_basis_k': args.active_basis_k,
        'stage0_samples': args.stage0_samples, 'stage1_epochs': args.stage1_epochs,
        'replay_frac': args.replay_frac, 'anchor_lora': args.anchor_lora, 'anchor_head': args.anchor_head,
        'trainable_params': n_train, 'best_ep': best_ep,
        'wall_minutes': (time.monotonic() - t0_all) / 60.0,
        'val_final': val_final, 'test_final': tst_final, 'gift_final': gift_final, 'history': hist,
    }
    (args.out_dir / 'pilot_summary.json').write_text(json.dumps(summary, indent=2))
    print('\n==================== V2.5 FINAL SCORECARD ====================', flush=True)
    print(f'Arch={args.arch} H={args.horizon} seed={args.seed} best_ep={best_ep} time={summary["wall_minutes"]:.1f}m', flush=True)
    print(f'TEST macro6={tst_final["macro6"]:.5f} | noBike5={tst_final["macro5_nobike"]:.5f} | eq42={tst_final["eq42"]:.5f} | cov80={tst_final["cov80"]*100:.2f}% | cross={tst_final["crossings"]}', flush=True)
    print('TEST by domain:', {k: round(v, 4) for k, v in tst_final['dom_mase'].items()}, flush=True)
    if gift_final:
        print(f'GIFT-Eval med={gift_final["median"]:.4f} | gmean={gift_final["gmean"]:.4f} | by_task=' +
              str({k: round(v, 4) for k, v in gift_final['by_task'].items()}), flush=True)


if __name__ == '__main__':
    main()
