"""Causal feature extraction, 6-basis spectral anchor construction, and CPSC shift augmentation."""
from typing import Dict, Mapping, Optional
import numpy as np

DOMAINS = ('electricity', 'environment', 'finance', 'industrial', 'mobility', 'retail')
BASIS_NAMES = ('last', 'mean', 'lag7', 'lag24', 'med24', 'lag96')
N_BASIS = len(BASIS_NAMES)


def format_prompt(
    series_id: str,
    domain: str,
    horizon: int,
    metadata: Mapping[str, Mapping[str, str]],
    blank: bool = False,
) -> str:
    if blank:
        return f'Forecast the next {horizon} values from the observed numeric sequence:'
    entry = metadata.get(series_id, {})
    variable = entry.get('variable', 'time series')
    frequency = entry.get('frequency', 'regular')
    units = entry.get('units', 'units')
    return (
        f'Domain: {domain}. Variable: {variable} ({units}). '
        f'Sampling frequency: {frequency}. Predict the next {horizon} steps:'
    )


def apply_cpsc_shifts(
    x: np.ndarray,
    y: np.ndarray,
    domains: np.ndarray,
    series_ids: np.ndarray,
    window_ids: np.ndarray,
    shifts: tuple = (1, 2),
) -> Dict[str, np.ndarray]:
    """Causal intra-window phase-shift consistency (CPSC) augmentation.

    Constructs phase-shifted (x_s, y_s) pairs using only observations already contained
    within each training window (x, y), matching test-split stride phase alignment without
    introducing external data.
    """
    horizon = y.shape[1]
    lookback = x.shape[1]
    xs, ys, ds, sids, ws = [x], [y], [domains], [series_ids], [window_ids]
    for s in shifts:
        if 0 < s < horizon:
            x_s = np.concatenate([np.repeat(x[:, :1], s, axis=1), x[:, : lookback - s]], axis=1)
            y_s = np.concatenate([x[:, lookback - s :], y[:, : horizon - s]], axis=1)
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


def _fourier_pos(length: int, periods: tuple) -> np.ndarray:
    k = np.arange(length, dtype=np.float64)
    cols = [fn(2.0 * np.pi * k / p) for p in periods for fn in (np.sin, np.cos)]
    return np.stack(cols, axis=-1)


def extract_causal_features(x_raw: np.ndarray, horizon: int) -> Dict[str, np.ndarray]:
    """Extract scale-invariant 3-scale causal patches, summary statistics, and 6-basis anchors.

    Args:
        x_raw: History matrix of shape (N, 96).
        horizon: Forecast horizon H (e.g. 3 or 24).

    Returns:
        Dictionary of float32 tensors including:
            coarse: (N, 8, 104), fine: (N, 24, 44), recent: (N, 6, 22),
            stats: (N, 30), q_feat: (N, H, 22), basis: (N, H, 6).
    """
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

    # Relative lag-repeat fidelity inside the observed history (scale-invariant)
    err_l1 = np.mean(np.abs(z_m[:, 1:] - z_m[:, :-1]), axis=1) + 1e-6
    err_l7 = np.mean(np.abs(z_m[:, 7:] - z_m[:, :-7]), axis=1) / err_l1
    err_l24 = np.mean(np.abs(z_m[:, 24:] - z_m[:, :-24]), axis=1) / err_l1
    err_l48 = np.mean(np.abs(z_m[:, 48:] - z_m[:, :-48]), axis=1) / err_l1

    t12 = np.linspace(-1.0, 1.0, 12)
    slope12 = (z_m[:, -12:] @ t12) / np.sum(t12 ** 2)
    t24 = np.linspace(-1.0, 1.0, 24)
    slope24 = (z_m[:, -24:] @ t24) / np.sum(t24 ** 2)

    z24_all = z_m.reshape(n, 4, 24)
    per24_strength = np.var(z24_all.mean(axis=1), axis=1)
    z7_all = z_m[:, -91:].reshape(n, 13, 7)
    per7_strength = np.var(z7_all.mean(axis=1), axis=1)

    stats = np.column_stack([
        is_flat[:, 0].astype(np.float64),
        np.mean(x == 0.0, axis=1),
        (np.min(x, axis=1) >= 0.0).astype(np.float64),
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
    ]).astype(np.float32)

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

    # Basis order matches BASIS_NAMES: [last, mean, lag7, lag24, med24, lag96]
    basis = np.stack([z_last_b, z_zero_b, z_lag7, z_lag24, z24_med, z_lag96], axis=-1).astype(np.float32)

    q_cols = [
        z_lag7, z_lag12, z_lag24, z_lag48, z_lag96,
        z_l[:, (j % 24) - 24], z_l[:, (j % 96) - 96],
        z24_mean, z24_med, z24_std, z7_mean, z7_med,
        z_last_b, np.broadcast_to(rm6[:, -1:], (n, horizon)),
    ]
    for period in (7.0, 12.0, 24.0, 96.0):
        ang = 2.0 * np.pi * (96.0 + j) / period
        q_cols.append(np.broadcast_to(np.sin(ang)[None, :], (n, horizon)))
        q_cols.append(np.broadcast_to(np.cos(ang)[None, :], (n, horizon)))
    q_feat = np.stack(q_cols, axis=-1).astype(np.float32)

    nonneg_hint = (np.min(x, axis=1) >= 0.0) & (np.any(x == 0.0, axis=1))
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
        'nonneg_hint': nonneg_hint,
        'neg_pers': z_last_b.astype(np.float32),
        'neg_ema': np.broadcast_to(rm6[:, -1:], (n, horizon)).astype(np.float32),
        'neg_seas24': z_lag24.astype(np.float32),
    }
