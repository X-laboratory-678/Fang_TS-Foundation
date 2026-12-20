"""Causal per-history features, metadata prompts, and intra-window shift augmentation."""
from typing import Dict, Mapping, Optional
import numpy as np

DOMAINS = ('electricity', 'environment', 'finance', 'industrial', 'mobility', 'retail')
BASIS_NAMES_V2 = (
    'last', 'mean', 'lag7', 'lag24', 'med24', 'lag96',
    'adap_lag', 'local_ar8', 'damped_trend', 'sparse_med',
)
N_BASIS_V2 = len(BASIS_NAMES_V2)

# Clean semantic descriptions for the 6 primary benchmark domains
DOMAIN_PHYSICS_HINTS = {
    'electricity': 'non-negative load, 24h cycle',
    'energy': 'thermal/power load, daily cycle',
    'utility': 'non-negative grid load, 24h cycle',
    'building': 'facility power load, daily cycle',
    'environment': 'non-negative pollutant, smooth drift',
    'nature': 'weather/natural signal, diurnal + drift',
    'finance': 'positive rate, near-random-walk',
    'economics': 'macro index, slow drift',
    'industrial': 'fast cyclic machine sensor',
    'cloudops': 'bursty telemetry utilization',
    'mobility': 'non-negative commuter demand, 24h peaks',
    'transport': 'non-negative traffic flow, daily peaks',
    'retail': 'sparse non-negative daily sales',
    'inventory': 'intermittent non-negative orders',
    'ecommerce': 'sparse non-negative SKU demand',
    'hospitality': 'non-negative visits, weekly peaks',
    'commerce': 'non-negative footfall, weekly peaks',
    'healthcare': 'non-negative daily count/trend',
}


def build_semantic_prompt_v2(
    domain: str,
    variable: str,
    units: str,
    frequency: str,
    horizon: int,
    p_star: int,
    best_r: float,
    zero_frac: float,
    slope: float,
    nonneg: bool,
    blank: bool = False,
    style: int = 0,
) -> str:
    """Compact semantic-grounded natural-language prompt pairing physical context with causal dynamics."""
    if blank:
        return f'Forecast the next {horizon} steps from the 96-step numeric history:'
    dyn = _describe_dynamics(p_star, best_r, zero_frac, slope, nonneg)
    phys = DOMAIN_PHYSICS_HINTS.get(domain, f'{domain} process')
    if style == 0:
        return f'Predict {horizon} {frequency} steps: {domain} {variable} ({units}; {phys}). Regime: {dyn}.'
    if style == 1:
        return f'Task: {horizon}-step {frequency} forecast for {variable} [{units}] in {domain} ({phys}). Signals: {dyn}.'
    return f'{domain.capitalize()} ({frequency}, {units}) — {variable} ({phys}); observed {dyn}; next {horizon} steps:'


def _fourier_pos(length: int, periods: tuple) -> np.ndarray:
    k = np.arange(length, dtype=np.float64)
    cols = [fn(2.0 * np.pi * k / p) for p in periods for fn in (np.sin, np.cos)]
    return np.stack(cols, axis=-1)


def _compute_adaptive_lag_basis(z: np.ndarray, horizon: int):
    """Vectorized dominant causal period p* in [2..48] via autocorrelation inside z (N, 96)."""
    n, seq_len = z.shape
    denom = np.sum(z * z, axis=1) + 1e-8  # (N,)
    lags = np.arange(3, 49)  # 46 candidate periods
    corrs = np.empty((n, len(lags)), dtype=np.float64)
    for idx_p, p in enumerate(lags):
        corrs[:, idx_p] = np.sum(z[:, p:] * z[:, :-p], axis=1) / denom
    best_idx = np.argmax(corrs, axis=1)
    p_star = lags[best_idx]  # (N,)
    best_r = corrs[np.arange(n), best_idx]  # (N,)

    j = np.arange(horizon)[None, :]  # (1, H)
    ps = p_star[:, None]  # (N, 1)
    idx1 = seq_len + (j % ps) - ps  # last full cycle
    idx2 = np.clip(seq_len + (j % ps) - 2 * ps, 0, seq_len - 1)  # previous cycle
    rows = np.arange(n)[:, None]
    c1 = z[rows, idx1]
    c2 = z[rows, idx2]
    has_two = (2 * p_star <= seq_len)[:, None]
    b_adap = np.where(has_two, 0.65 * c1 + 0.35 * c2, c1)
    return b_adap, p_star.astype(np.float64), best_r


def _compute_local_ar8_basis(z: np.ndarray, horizon: int, p_ar: int = 8, ridge: float = 4.0) -> np.ndarray:
    """Batched vectorized causal ridge AR(8) rollout fitted strictly inside each 96-step history."""
    n, seq_len = z.shape
    m = seq_len - p_ar  # 88 regression rows per window
    # Build (N, 88, 9) design matrix [z_{t-p}..z_{t-1}, 1]
    win = np.lib.stride_tricks.sliding_window_view(z[:, :-1], p_ar, axis=1)  # (N, 88, 8)
    ones = np.ones((n, m, 1), dtype=np.float64)
    A = np.concatenate([win, ones], axis=2)  # (N, 88, 9)
    tgt = z[:, p_ar:]  # (N, 88)

    AtA = np.einsum('nmi,nmj->nij', A, A)  # (N, 9, 9)
    reg = np.diag([ridge] * p_ar + [2.0])[None, :, :]
    AtY = np.einsum('nmi,nm->ni', A, tgt)  # (N, 9)
    w_ar = np.linalg.solve(AtA + reg, AtY[:, :, None])[:, :, 0]  # (N, 9)

    # Iterative causal H-step rollout in vectorized form
    buf = np.empty((n, p_ar + horizon), dtype=np.float64)
    buf[:, :p_ar] = z[:, -p_ar:]
    w_coef = w_ar[:, :p_ar]  # (N, 8)
    w_bias = w_ar[:, p_ar]   # (N,)
    for h_i in range(horizon):
        pred = np.sum(buf[:, h_i:h_i + p_ar] * w_coef, axis=1) + w_bias
        buf[:, p_ar + h_i] = np.clip(pred, -6.0, 6.0)
    return buf[:, p_ar:]


def extract_causal_features_v2(x_raw: np.ndarray, horizon: int) -> Dict[str, np.ndarray]:
    """Extract scale-invariant 3-scale patches, 34 summary stats, 32-dim queries, and 10 physical bases."""
    x = np.asarray(x_raw, dtype=np.float64)
    n, seq_len = x.shape
    if seq_len != 96:
        raise ValueError(f'Expected lookback length 96, received {seq_len}')

    last = x[:, -1:]
    win_mean = x.mean(axis=1, keepdims=True)
    win_med = np.median(x, axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    ptp = np.ptp(x, axis=1, keepdims=True)
    is_flat = ptp < 1e-8
    scale = np.where(is_flat, 1.0, np.maximum(sd, 1e-6))

    z_m = np.clip((x - win_mean) / scale, -12.0, 12.0)
    z_l = np.clip((x - last) / scale, -12.0, 12.0)

    d1 = np.zeros_like(z_m)
    d1[:, 1:] = z_m[:, 1:] - z_m[:, :-1]
    d2 = np.zeros_like(z_m)
    d2[:, 2:] = d1[:, 2:] - d1[:, 1:-1]

    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(z_m, axis=1)], axis=1)
    idx = np.arange(1, seq_len + 1)
    rm6 = (cs[:, idx] - cs[:, np.maximum(0, idx - 6)]) / np.minimum(idx, 6)[None, :]
    rm24 = (cs[:, idx] - cs[:, np.maximum(0, idx - 24)]) / np.minimum(idx, 24)[None, :]

    s24 = np.zeros_like(z_m)
    s24[:, 24:] = z_m[:, 24:] - z_m[:, :-24]
    zero_ind = (x == 0.0).astype(np.float64)

    ch = np.stack([z_m, z_l, d1, d2, z_m - rm6, z_m - rm24, s24, zero_ind], axis=-1)

    pos_c = np.broadcast_to(_fourier_pos(8, (8.0, 4.0, 2.0, 7.0))[None], (n, 8, 8))
    coarse = np.concatenate([ch.reshape(n, 8, 96), pos_c], axis=-1).astype(np.float32)

    pos_f = np.broadcast_to(_fourier_pos(24, (24.0, 12.0, 8.0, 6.0, 4.0, 7.0))[None], (n, 24, 12))
    fine = np.concatenate([ch.reshape(n, 24, 32), pos_f], axis=-1).astype(np.float32)

    pos_r = np.broadcast_to(_fourier_pos(6, (6.0, 3.0, 2.0))[None], (n, 6, 6))
    recent = np.concatenate([ch[:, -12:, :].reshape(n, 6, 16), pos_r], axis=-1).astype(np.float32)

    denom = np.sum(z_m * z_m, axis=1) + 1e-8
    autocorr = [np.sum(z_m[:, lag:] * z_m[:, :-lag], axis=1) / denom for lag in (1, 2, 4, 7, 12, 24, 48)]

    err_l1 = np.mean(np.abs(z_m[:, 1:] - z_m[:, :-1]), axis=1) + 1e-6
    err_l7 = np.mean(np.abs(z_m[:, 7:] - z_m[:, :-7]), axis=1) / err_l1
    err_l24 = np.mean(np.abs(z_m[:, 24:] - z_m[:, :-24]), axis=1) / err_l1
    err_l48 = np.mean(np.abs(z_m[:, 48:] - z_m[:, :-48]), axis=1) / err_l1

    t12 = np.linspace(-1.0, 1.0, 12)
    slope12 = (z_m[:, -12:] @ t12) / np.sum(t12 ** 2)
    t24_s = np.linspace(-1.0, 1.0, 24)
    slope24 = (z_m[:, -24:] @ t24_s) / np.sum(t24_s ** 2)

    # New adaptive physical bases
    b_adap, p_star, best_r = _compute_adaptive_lag_basis(z_m, horizon)
    b_ar8 = _compute_local_ar8_basis(z_m, horizon, p_ar=8, ridge=4.0)

    # Damped linear trend (Holt-style, phi=0.90)
    t24_raw = np.arange(24, dtype=np.float64)
    t24_c = t24_raw - t24_raw.mean()
    step_slope24 = np.clip((z_m[:, -24:] @ t24_c) / np.sum(t24_c ** 2), -0.25, 0.25)
    damp = np.cumsum(0.90 ** np.arange(1, horizon + 1))
    b_trend = np.clip(z_m[:, -1:] + step_slope24[:, None] * damp[None, :], -8.0, 8.0)

    # Sparse/robust recent median anchor
    z_med_rec = np.median(z_m[:, -24:], axis=1, keepdims=True)
    b_sparse = np.broadcast_to(z_med_rec, (n, horizon))

    # Zero-flat safety
    flat_mask = is_flat[:, 0]
    if flat_mask.any():
        b_adap[flat_mask] = 0.0
        b_ar8[flat_mask] = 0.0
        b_trend[flat_mask] = 0.0

    z24_all = z_m.reshape(n, 4, 24)
    per24_strength = np.var(z24_all.mean(axis=1), axis=1)
    z7_all = z_m[:, -91:].reshape(n, 13, 7)
    per7_strength = np.var(z7_all.mean(axis=1), axis=1)

    zero_frac = np.mean(x == 0.0, axis=1)
    zero_tail12 = np.mean(x[:, -12:] == 0.0, axis=1)
    all_nonneg = (np.min(x, axis=1) >= 0.0)

    stats = np.column_stack([
        is_flat[:, 0].astype(np.float64),
        zero_frac,
        all_nonneg.astype(np.float64),
        np.mean(np.abs(d1[:, 1:]) < 1e-8, axis=1),
        z_m[:, -1],
        np.clip((last[:, 0] - win_med[:, 0]) / scale[:, 0], -10.0, 10.0),
        np.clip((win_mean[:, 0] - win_med[:, 0]) / scale[:, 0], -10.0, 10.0),
        np.min(z_m, axis=1),
        np.max(z_m, axis=1),
        np.ptp(z_m, axis=1),
        np.std(d1[:, 1:], axis=1),
        np.mean(np.abs(d1[:, 1:]), axis=1),
        np.mean(np.abs(d1[:, -6:]), axis=1),
        z_m[:, -1] - z_m[:, -2],
        z_m[:, -1] - z_m[:, -7],
        z_m[:, -1] - z_m[:, -24],
        *autocorr,
        np.clip(err_l7, 0.0, 5.0),
        np.clip(err_l24, 0.0, 5.0),
        np.clip(err_l48, 0.0, 5.0),
        slope12,
        slope24,
        per24_strength,
        per7_strength,
        p_star / 48.0,
        np.clip(best_r, -1.0, 1.0),
        zero_tail12,
        z_med_rec[:, 0],
    ]).astype(np.float32)  # (N, 34)

    j = np.arange(horizon)
    z_lag7 = z_m[:, (j % 7) - 7]
    z_lag12 = z_m[:, (j % 12) - 12]
    z_lag24 = z_m[:, (j % 24) - 24]
    z_lag48 = z_m[:, (j % 48) - 48]
    z_lag96 = z_m[:, (j % 96) - 96]
    z24_mean = z24_all.mean(axis=1)[:, j % 24]
    z24_med = np.median(z24_all, axis=1)[:, j % 24]
    z24_std = z24_all.std(axis=1)[:, j % 24]
    z7_mean = z7_all.mean(axis=1)[:, j % 7]
    z7_med = np.median(z7_all, axis=1)[:, j % 7]
    z_last_b = np.broadcast_to(z_m[:, -1:], (n, horizon))
    z_zero_b = np.zeros((n, horizon), dtype=np.float64)

    # Basis order matches BASIS_NAMES_V2 (N, H, 10)
    basis = np.stack([
        z_last_b, z_zero_b, z_lag7, z_lag24, z24_med, z_lag96,
        b_adap, b_ar8, b_trend, b_sparse,
    ], axis=-1).astype(np.float32)

    q_cols = [
        z_lag7, z_lag12, z_lag24, z_lag48, z_lag96,
        z_l[:, (j % 24) - 24], z_l[:, (j % 96) - 96],
        z24_mean, z24_med, z24_std, z7_mean, z7_med,
        z_last_b, np.broadcast_to(rm6[:, -1:], (n, horizon)),
        b_adap, b_ar8, b_trend, b_sparse,
        np.broadcast_to((p_star / 48.0)[:, None], (n, horizon)),
        np.broadcast_to(np.clip(best_r, -1.0, 1.0)[:, None], (n, horizon)),
    ]
    for period in (7.0, 12.0, 24.0, 96.0):
        ang = 2.0 * np.pi * (96.0 + j) / period
        q_cols.append(np.broadcast_to(np.sin(ang)[None, :], (n, horizon)))
        q_cols.append(np.broadcast_to(np.cos(ang)[None, :], (n, horizon)))
    q_feat = np.stack(q_cols, axis=-1).astype(np.float32)  # (N, H, 28)

    # Causal lower bound in normalized coordinates when all 96 history values are >= 0
    z_floor = np.where(all_nonneg[:, None], -win_mean / scale, -1e6).astype(np.float32)

    return {
        'fine': fine,
        'coarse': coarse,
        'recent': recent,
        'stats': stats,
        'q_feat': q_feat,
        'basis': basis,
        'last': last.astype(np.float32),
        'win_mean': win_mean.astype(np.float32),
        'z_last': z_m[:, -1:].astype(np.float32),
        'scale': scale.astype(np.float32),
        'is_flat': is_flat[:, 0],
        'all_nonneg': all_nonneg,
        'z_floor': z_floor,
        'p_star': p_star.astype(np.int32),
        'best_r': best_r.astype(np.float32),
        'zero_frac': zero_frac.astype(np.float32),
        'step_slope24': step_slope24.astype(np.float32),
        'neg_pers': z_last_b.astype(np.float32),
        'neg_ema': np.broadcast_to(rm6[:, -1:], (n, horizon)).astype(np.float32),
        'neg_seas24': z_lag24.astype(np.float32),
    }


def _describe_dynamics(p_star: int, best_r: float, zero_frac: float, slope: float, nonneg: bool) -> str:
    """Strictly causal natural-language summary of observed 96-step dynamics."""
    cyc = f'strong cycle lag-{p_star}' if best_r >= 0.45 else (f'moderate cycle lag-{p_star}' if best_r >= 0.22 else 'weak periodicity')
    tr = 'upward drift' if slope > 0.03 else ('downward drift' if slope < -0.03 else 'stable level')
    sp = 'sparse-zero' if zero_frac >= 0.25 else ('non-negative' if nonneg else 'signed')
    return f'{sp}, {cyc}, {tr}'


def apply_cpsc_shifts_v2(
    x: np.ndarray,
    y: np.ndarray,
    domains: np.ndarray,
    series_ids: np.ndarray,
    window_ids: np.ndarray,
    shifts: tuple = (1, 2),
) -> Dict[str, np.ndarray]:
    horizon = y.shape[1]
    lookback = x.shape[1]
    xs, ys, ds, sids, ws = [x], [y], [domains], [series_ids], [window_ids]
    for s in shifts:
        if 0 < s < horizon:
            x_s = np.concatenate([np.repeat(x[:, :1], s, axis=1), x[:, :lookback - s]], axis=1)
            y_s = np.concatenate([x[:, lookback - s:], y[:, :horizon - s]], axis=1)
            xs.append(x_s)
            ys.append(y_s)
            ds.append(domains)
            sids.append(series_ids)
            ws.append(np.array([f'{w}_sh{s}' for w in window_ids]))
    return {
        'x': np.concatenate(xs, axis=0),
        'y': np.concatenate(ys, axis=0),
        'd': np.concatenate(ds, axis=0),
        'sid': np.concatenate(sids, axis=0),
        'w': np.concatenate(ws, axis=0),
    }
