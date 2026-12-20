"""Pure-mathematical Stage-0 multi-regime synthetic prior v2.5 (zero external real data).

Enriches v2's 8 universal mathematical families with Harvey State-Space Local-Level + Seasonal dynamics
(stochastic Brownian/OU drifting level + smooth diurnal/sub-hourly/weekly waves) while preserving full
random-walk/plateau representation (16%) and expanding KernelSynth GP diversity to 512 kernels.
"""
from typing import Dict, List
import numpy as np

from synth_prior import FAMILY_META, _build_gp_kernel


def generate_synthetic_dataset_v25(
    n_samples: int,
    horizon: int,
    seed: int = 20261219,
    lookback: int = 96,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    L = lookback + horizon
    t_idx = np.arange(L, dtype=np.float64)
    t_norm = t_idx / float(L)

    X = np.empty((n_samples, lookback), dtype=np.float64)
    Y = np.empty((n_samples, horizon), dtype=np.float64)
    doms: List[str] = []
    vars_: List[str] = []
    units: List[str] = []
    freqs: List[str] = []
    fams = np.empty(n_samples, dtype=np.int32)

    gp_pool = []
    for _ in range(512):
        K = _build_gp_kernel(t_norm, rng)
        try:
            chol = np.linalg.cholesky(K + 1e-4 * np.eye(L))
            gp_pool.append(chol)
        except np.linalg.LinAlgError:
            pass

    # Balanced across all 8 families, keeping full 16% random-walk/plateau and strong hourly/weekly/GP coverage
    fam_probs = np.array([0.13, 0.19, 0.13, 0.12, 0.12, 0.09, 0.06, 0.16])
    fam_probs /= fam_probs.sum()
    chosen_fams = rng.choice(8, size=n_samples, p=fam_probs)

    for i in range(n_samples):
        fam = int(chosen_fams[i])
        fams[i] = fam
        meta_choices = FAMILY_META[fam]
        dom, var, unit, freq = meta_choices[int(rng.integers(0, len(meta_choices)))]
        doms.append(dom); vars_.append(var); units.append(unit); freqs.append(freq)

        if fam == 0:
            # 15min sub-hourly diurnal (period 96 or 48): 50% Harvey local-level drift + smooth wave, 50% load/traffic
            per = float(rng.choice([96.0, 96.0, 48.0]))
            phase = rng.uniform(0, 2 * np.pi)
            sig = np.zeros(L)
            for k in range(1, int(rng.integers(3, 6))):
                amp = rng.uniform(0.35, 1.6) / (k ** 0.75)
                sig += amp * np.sin(2 * np.pi * k * t_idx / per + phase + rng.uniform(0, 2 * np.pi))
            if rng.random() < 0.50:
                # Harvey local-level Brownian/OU wandering baseline + diurnal wave
                phi = rng.uniform(0.92, 0.996)
                vol = rng.uniform(0.03, 0.16)
                lvl = np.zeros(L)
                for ti in range(1, L):
                    lvl[ti] = phi * lvl[ti - 1] + vol * rng.standard_normal()
                y_all = lvl + sig + rng.uniform(0.03, 0.20) * rng.standard_normal(L)
            else:
                if rng.random() < 0.4:
                    sig *= rng.uniform(0.85, 1.15)
                eps = np.zeros(L)
                phi = rng.uniform(0.45, 0.90)
                ns = rng.uniform(0.05, 0.22)
                for ti in range(1, L):
                    eps[ti] = phi * eps[ti - 1] + ns * rng.standard_normal()
                y_all = sig + eps
            y_all = np.maximum(0.0, y_all - y_all.min() + rng.uniform(0.1, 2.0))

        elif fam == 1:
            # 1h diurnal (period 24): 50% Harvey State-Space Local-Level + smooth diurnal (weather/thermal/load!),
            # 50% sharp bimodal commuter peaks + multi-harmonic 24h/168h
            per = 24.0
            if rng.random() < 0.50:
                phi = rng.uniform(0.94, 1.0)
                vol = rng.uniform(0.05, 0.26)
                lvl = np.zeros(L)
                for ti in range(1, L):
                    lvl[ti] = phi * lvl[ti - 1] + vol * rng.standard_normal()
                ph2 = rng.uniform(0, 2 * np.pi)
                seas = np.zeros(L)
                for k in (1, 2, 3):
                    seas += (rng.uniform(0.25, 1.6) / (k ** 0.85)) * np.sin(2 * np.pi * k * t_idx / per + ph2 + rng.uniform(0, 2 * np.pi))
                if rng.random() < 0.35:
                    seas *= (1.0 + rng.uniform(-0.20, 0.20) * np.sin(2 * np.pi * t_idx / 168.0 + rng.uniform(0, 2 * np.pi)))
                y_all = lvl + seas + rng.uniform(0.02, 0.16) * rng.standard_normal(L)
                if dom != 'nature' or rng.random() < 0.55:
                    y_all = y_all - y_all.min() + rng.uniform(0.3, 4.0)
            else:
                ph = rng.uniform(0, 24.0)
                hour = (t_idx + ph) % per
                p1, w1, a1 = rng.uniform(6.5, 10.0), rng.uniform(1.2, 3.0), rng.uniform(0.8, 2.5)
                p2, w2, a2 = rng.uniform(15.5, 19.5), rng.uniform(1.4, 3.5), rng.uniform(0.8, 2.8)
                d1 = np.minimum(np.abs(hour - p1), per - np.abs(hour - p1))
                d2 = np.minimum(np.abs(hour - p2), per - np.abs(hour - p2))
                sig = a1 * np.exp(-0.5 * (d1 / w1) ** 2) + a2 * np.exp(-0.5 * (d2 / w2) ** 2)
                if rng.random() < 0.60:
                    ph2 = rng.uniform(0, 2 * np.pi)
                    for k in (1, 2, 3):
                        sig += (rng.uniform(0.3, 1.6) / k) * np.sin(2 * np.pi * k * t_idx / per + ph2 + rng.uniform(0, 2 * np.pi))
                if rng.random() < 0.45:
                    sig *= (1.0 + rng.uniform(-0.25, 0.25) * np.sin(2 * np.pi * t_idx / 168.0 + rng.uniform(0, 2 * np.pi)))
                drift = rng.uniform(-0.015, 0.015) * t_idx
                y_all = sig + drift + rng.uniform(0.02, 0.22) * rng.standard_normal(L)
                if dom != 'nature' or rng.random() < 0.7:
                    y_all = np.maximum(0.0, y_all - y_all.min() + rng.uniform(0.0, 1.5))

        elif fam == 2:
            # Daily weekly cycle (period 7): 50% drifting-level noisy weekly + occasional zero/holiday dips, 50% sharp peaks
            wk_prof = rng.uniform(0.25, 1.3, size=7)
            wk_idx = int(rng.integers(0, 7))
            wk_prof[wk_idx] *= rng.uniform(1.5, 3.6)
            wk_prof[(wk_idx + 1) % 7] *= rng.uniform(1.2, 2.8)
            sig = wk_prof[(t_idx.astype(int) + int(rng.integers(0, 7))) % 7]
            if rng.random() < 0.50:
                lvl = np.cumsum(rng.uniform(0.01, 0.06) * rng.standard_normal(L)) + rng.uniform(1.0, 4.0)
                lvl = np.maximum(0.2, lvl)
                y_all = np.maximum(0.0, lvl * sig * (1.0 + rng.uniform(0.05, 0.24) * rng.standard_normal(L)))
                if rng.random() < 0.35:
                    y_all[rng.random(L) < rng.uniform(0.05, 0.22)] = 0.0
            else:
                drift = rng.uniform(-0.008, 0.012) * t_idx
                y_all = sig * (1.0 + rng.uniform(0.03, 0.18) * rng.standard_normal(L)) + drift
                y_all = np.maximum(0.0, y_all + rng.uniform(0.0, 0.5))

        elif fam == 3:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                p_on, p_off = rng.uniform(0.06, 0.25), rng.uniform(0.08, 0.30)
                tau = rng.uniform(0.15, 0.65)
                state = int(rng.integers(0, 2))
                hi, lo = rng.uniform(1.0, 3.0), rng.uniform(-1.0, 0.5)
                y_all = np.zeros(L)
                y_all[0] = hi if state else lo
                for ti in range(1, L):
                    if state == 1 and rng.random() < p_off:
                        state = 0
                    elif state == 0 and rng.random() < p_on:
                        state = 1
                    y_all[ti] = (1.0 - tau) * y_all[ti - 1] + tau * (hi if state else lo) + rng.uniform(0.03, 0.18) * rng.standard_normal()
            elif mode == 1:
                p_cyc = rng.uniform(4.0, 18.0)
                r_damp = rng.uniform(0.75, 0.96)
                a1, a2 = 2.0 * r_damp * np.cos(2 * np.pi / p_cyc), -(r_damp ** 2)
                y_all = np.zeros(L)
                y_all[:2] = rng.standard_normal(2) * 0.5
                ns = rng.uniform(0.15, 0.5)
                for ti in range(2, L):
                    y_all[ti] = a1 * y_all[ti - 1] + a2 * y_all[ti - 2] + ns * rng.standard_normal()
                if rng.random() < 0.5:
                    y_all += rng.uniform(0.5, 1.5) * np.sin(2 * np.pi * t_idx / p_cyc + rng.uniform(0, 2 * np.pi))
            else:
                y_all = np.zeros(L)
                phi = rng.uniform(0.5, 0.92)
                lvl = 0.0
                for ti in range(1, L):
                    if rng.random() < 0.035:
                        lvl += rng.uniform(-2.0, 2.0)
                    y_all[ti] = lvl + phi * (y_all[ti - 1] - lvl) + rng.uniform(0.08, 0.3) * rng.standard_normal()
            if rng.random() < 0.45:
                y_all = np.maximum(0.0, y_all - y_all.min() + rng.uniform(0.0, 1.0))

        elif fam == 4:
            chol = gp_pool[int(rng.integers(0, len(gp_pool)))]
            y_all = chol @ rng.standard_normal(L)
            if rng.random() < 0.5:
                y_all = y_all - y_all.min() + rng.uniform(0.0, 2.0)

        elif fam == 5:
            sub = int(rng.integers(0, 3))
            if sub == 0:
                k_rate, t0, cap = rng.uniform(0.03, 0.12), rng.uniform(30.0, 110.0), rng.uniform(2.0, 10.0)
                y_all = cap / (1.0 + np.exp(-k_rate * (t_idx - t0))) + rng.uniform(0.02, 0.15) * rng.standard_normal(L)
            elif sub == 1:
                t_pk, w_l, w_r, amp = rng.uniform(40.0, 115.0), rng.uniform(8.0, 30.0), rng.uniform(10.0, 35.0), rng.uniform(1.5, 6.0)
                y_all = amp * np.where(t_idx <= t_pk, np.exp(-0.5 * ((t_idx - t_pk) / w_l) ** 2), np.exp(-0.5 * ((t_idx - t_pk) / w_r) ** 2))
                y_all += rng.uniform(0.03, 0.18) * rng.standard_normal(L)
            else:
                slope1, slope2, knot = rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), int(rng.integers(35, 105))
                y_all = np.where(t_idx < knot, slope1 * t_idx, slope1 * knot + slope2 * (t_idx - knot))
                y_all += rng.uniform(0.05, 0.25) * rng.standard_normal(L)
            if dom in ('healthcare', 'nature') or rng.random() < 0.6:
                y_all = np.maximum(0.0, y_all - y_all.min() + rng.uniform(0.0, 1.0))

        elif fam == 6:
            if rng.random() < 0.06:
                y_all = np.zeros(L)
            else:
                p_nz, shape, sc_g = rng.uniform(0.08, 0.65), rng.uniform(0.5, 2.5), rng.uniform(1.0, 8.0)
                active = rng.random(L) < p_nz
                if rng.random() < 0.45:
                    wk_m = rng.uniform(0.5, 1.6, size=7)
                    active = rng.random(L) < np.clip(p_nz * wk_m[t_idx.astype(int) % 7], 0.02, 0.95)
                y_all = np.where(active, np.round(rng.gamma(shape, sc_g, size=L), 1), 0.0)

        else:
            sub_rw = int(rng.integers(0, 3))
            if sub_rw == 0:
                vol = rng.uniform(0.015, 0.12)
                y_all = np.zeros(L)
                y_all[0] = rng.uniform(0.8, 5.0)
                for ti in range(1, L):
                    v_t = vol * (rng.uniform(1.5, 3.0) if rng.random() < 0.05 else 1.0)
                    y_all[ti] = y_all[ti - 1] + v_t * rng.standard_normal()
            elif sub_rw == 1:
                y_all = np.zeros(L)
                lvl, ns = rng.uniform(0.5, 4.0), rng.uniform(0.005, 0.04)
                for ti in range(L):
                    if ti > 0 and rng.random() < 0.025:
                        lvl = max(0.0, lvl + rng.uniform(-1.5, 1.5))
                    y_all[ti] = lvl + ns * rng.standard_normal()
            else:
                phi, vol = rng.uniform(0.92, 0.995), rng.uniform(0.02, 0.14)
                y_all = np.zeros(L)
                y_all[0] = rng.uniform(0.5, 5.0)
                mu = y_all[0]
                for ti in range(1, L):
                    y_all[ti] = mu + phi * (y_all[ti - 1] - mu) + vol * rng.standard_normal()
            if dom in ('finance', 'environment') or rng.random() < 0.6:
                y_all = np.maximum(0.0, y_all - min(0.0, y_all.min()) + rng.uniform(0.1, 1.0))

        mag = 10.0 ** rng.uniform(-2.0, 3.5)
        y_all = y_all * ((10.0 ** rng.uniform(-0.5, 1.5)) if fam == 6 else mag)
        X[i] = y_all[:lookback]
        Y[i] = y_all[lookback:]

    return {
        'x': X, 'y': Y, 'd': np.array(doms), 'variable': np.array(vars_),
        'units': np.array(units), 'frequency': np.array(freqs), 'family': fams,
    }
