"""Pure-mathematical Stage-0 multi-regime synthetic time-series prior generator (zero external real data).

Inspired by KernelSynth (Chronos) and synthetic prior-data fitted networks (TabPFN), generates
diverse scale-spanning (x_96, y_H) pairs paired with natural-language physical regime prompts
across 8 universal dynamical families:
  0. diurnal_subhourly    (15min, lag 96/48 periodic load & traffic)
  1. diurnal_hourly       (1h, lag 24 bimodal commuter/demand + weekly modulation)
  2. weekly_daily         (1D, lag 7 strong weekday/weekend spikes)
  3. industrial_switching (5min/15min, AR(p) + Markov duty-cycle pulses & thermal decay)
  4. kernelsynth_gp       (mixed grids, compositional Periodic/RBF/Linear/Matern GP draws)
  5. trend_growth         (1D/1h, logistic/exponential/piecewise drift & cumulative trajectories)
  6. sparse_intermittent  (1D/1h, Bernoulli-Gamma Croston zero-inflated demand)
  7. random_walk_ou       (1D/1h, random walks, volatility clusters & mean-reverting OU)
"""
from typing import Dict, List, Tuple
import numpy as np

# Diverse generic natural-language templates per mathematical family
FAMILY_META = {
    0: [
        ('energy', 'sub-hourly meter demand', 'kW', '15min'),
        ('transport', 'quarter-hourly roadway flow', 'vehicles/15min', '15min'),
        ('utility', 'grid feeder active load', 'MW', '15min'),
        ('building', 'facility power draw', 'kW', '15min'),
    ],
    1: [
        ('mobility', 'hourly commuter demand', 'trips/h', '1h'),
        ('energy', 'hourly electricity load', 'MW', '1h'),
        ('infrastructure', 'hourly service volume', 'requests/h', '1h'),
        ('nature', 'hourly temperature and atmospheric index', 'units', '1h'),
    ],
    2: [
        ('hospitality', 'daily visitor count', 'visits/day', '1D'),
        ('commerce', 'daily store footfall', 'customers/day', '1D'),
        ('retail', 'daily category demand', 'units/day', '1D'),
        ('operations', 'daily ticket volume', 'tickets/day', '1D'),
    ],
    3: [
        ('industrial', 'compressor pressure channel', 'bar', '5min'),
        ('industrial', 'motor drive current', 'A', '5min'),
        ('industrial', 'hydraulic oil temperature', 'degC', '5min'),
        ('cloudops', 'server telemetry utilization', 'percent', '1h'),
    ],
    4: [
        ('nature', 'environmental sensor signal', 'units', '1h'),
        ('energy', 'transformer thermal load', 'units', '1h'),
        ('monitoring', 'physical process reading', 'units', '15min'),
        ('science', 'composite periodic-trend measurement', 'units', '1h'),
    ],
    5: [
        ('healthcare', 'daily reported incidence count', 'cases/day', '1D'),
        ('nature', 'ambient environmental trend', 'ug/m^3', '1h'),
        ('economics', 'macroeconomic level index', 'index', '1D'),
        ('monitoring', 'drifting equipment baseline', 'units', '1h'),
    ],
    6: [
        ('retail', 'sparse daily product sales', 'units/day', '1D'),
        ('inventory', 'intermittent part orders', 'orders/day', '1D'),
        ('healthcare', 'low-count daily event series', 'events/day', '1D'),
        ('ecommerce', 'intermittent SKU demand', 'units/day', '1D'),
    ],
    7: [
        ('finance', 'foreign exchange quote', 'quote/EUR', '1D'),
        ('finance', 'market price index', 'USD', '1D'),
        ('environment', 'persistent atmospheric concentration', 'ug/m^3', '1h'),
        ('economics', 'short-rate yield spread', 'bps', '1D'),
    ],
}


def _build_gp_kernel(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Compositional KernelSynth kernel over normalized grid t in [0, 1]."""
    diff = t[:, None] - t[None, :]
    adiff = np.abs(diff)
    sqdiff = diff * diff

    def _draw_atom():
        ktype = int(rng.integers(0, 4))
        if ktype == 0:  # Periodic
            p_steps = float(rng.choice([7.0, 12.0, 24.0, 48.0, 96.0, rng.uniform(5.0, 36.0)]))
            p = p_steps / len(t)
            ls = float(rng.uniform(0.35, 2.0))
            return np.exp(-2.0 * (np.sin(np.pi * adiff / p) ** 2) / (ls ** 2))
        if ktype == 1:  # RBF smooth
            ls = float(rng.uniform(0.08, 0.8))
            return np.exp(-0.5 * sqdiff / (ls ** 2))
        if ktype == 2:  # Matern 3/2 (rougher physical process)
            ls = float(rng.uniform(0.06, 0.5))
            r = np.sqrt(3.0) * adiff / ls
            return (1.0 + r) * np.exp(-r)
        # Linear drift
        c0 = float(rng.uniform(-0.2, 0.5))
        return (t[:, None] - c0) * (t[None, :] - c0)

    n_atoms = int(rng.integers(2, 4))
    K = _draw_atom()
    for _ in range(n_atoms - 1):
        K2 = _draw_atom()
        if rng.random() < 0.72:
            w = float(rng.uniform(0.25, 1.0))
            K = K + w * K2
        else:
            K = K * K2
    noise = float(rng.uniform(1e-3, 0.08))
    K = K + noise * np.eye(len(t))
    return K
