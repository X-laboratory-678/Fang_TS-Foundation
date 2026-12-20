"""Causal twelve-basis features. Positive rescaling is tested empirically at two multipliers."""
from typing import Dict
import numpy as np

from features_v2 import (
    DOMAINS,
    DOMAIN_PHYSICS_HINTS,
    build_semantic_prompt_v2,
    apply_cpsc_shifts_v2,
    extract_causal_features_v2,
)

BASIS_NAMES_V25 = (
    'last', 'mean', 'lag7', 'lag24', 'med24', 'lag96',
    'adap_lag', 'local_ar8', 'damped_trend', 'sparse_med',
    'lvl_med24', 'med7',
)
N_BASIS_V25 = len(BASIS_NAMES_V25)


def extract_causal_features_v25(x_raw: np.ndarray, horizon: int) -> Dict[str, np.ndarray]:
    """Extract v2 features upgraded with textbook state-space bases (lvl_med24, med7) -> 12 bases, 30-dim q_feat."""
    f = extract_causal_features_v2(x_raw, horizon)
    x = np.asarray(x_raw, dtype=np.float64)
    n, seq_len = x.shape
    wm = f['win_mean'].astype(np.float64)
    sc = f['scale'].astype(np.float64)
    zm = np.clip((x - wm) / sc, -12.0, 12.0)

    j = np.arange(horizon)
    z24_all = zm.reshape(n, 4, 24)
    z24_med = np.median(z24_all, axis=1)  # (N, 24)
    decay24 = (0.94 ** np.arange(1, horizon + 1))[None, :]
    b_lvl_med24 = np.clip(z24_med[:, j % 24] + decay24 * (zm[:, -1:] - z24_med[:, -1:]), -12.0, 12.0)
    b_lvl_med24_raw = np.clip(z24_med[:, j % 24] + (zm[:, -1:] - z24_med[:, -1:]), -12.0, 12.0)

    z7_all = zm[:, -91:].reshape(n, 13, 7)
    b_med7 = np.median(z7_all, axis=1)[:, j % 7]

    flat = f['is_flat']
    if flat.any():
        b_lvl_med24[flat] = 0.0
        b_lvl_med24_raw[flat] = 0.0
        b_med7[flat] = 0.0

    # Leading indices 0-5 are the six unmasked gate logits in the reduced arm.
    b_v2 = f['basis']  # (N, H, 10)
    f['basis'] = np.concatenate([
        b_v2,
        b_lvl_med24[:, :, None].astype(np.float32),
        b_med7[:, :, None].astype(np.float32),
    ], axis=-1)  # (N, H, 12)

    f['q_feat'] = np.concatenate([
        f['q_feat'],
        b_lvl_med24[:, :, None].astype(np.float32),
        b_lvl_med24_raw[:, :, None].astype(np.float32),
    ], axis=-1)  # (N, H, 30)
    return f
