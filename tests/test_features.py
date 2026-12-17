"""Unit tests for causal feature extraction, 6-basis anchors, and CPSC shift augmentation."""
import numpy as np
import pytest

from tsfoundation.features import BASIS_NAMES, apply_cpsc_shifts, extract_causal_features, format_prompt


def test_feature_shapes_and_finiteness():
    rng = np.random.default_rng(7)
    x = rng.normal(loc=50.0, scale=10.0, size=(6, 96))
    for h in (3, 24):
        f = extract_causal_features(x, horizon=h)
        assert f['coarse'].shape == (6, 8, 104)
        assert f['fine'].shape == (6, 24, 44)
        assert f['recent'].shape == (6, 6, 22)
        assert f['stats'].shape == (6, 30)
        assert f['q_feat'].shape == (6, h, 22)
        assert f['basis'].shape == (6, h, len(BASIS_NAMES))
        for key in ('coarse', 'fine', 'recent', 'stats', 'q_feat', 'basis'):
            assert np.all(np.isfinite(f[key]))


def test_affine_scale_invariance():
    rng = np.random.default_rng(13)
    x = rng.normal(loc=250.0, scale=40.0, size=(5, 96))
    f1 = extract_causal_features(x, horizon=24)
    f2 = extract_causal_features(4.2 * x - 123.5, horizon=24)
    assert np.allclose(f1['basis'], f2['basis'], atol=1e-5)
    assert np.allclose(f1['q_feat'], f2['q_feat'], atol=1e-5)


def test_constant_series_handled_safely():
    x = np.full((3, 96), 7.5, dtype=np.float64)
    f = extract_causal_features(x, horizon=24)
    assert np.all(f['is_flat'])
    assert np.all(np.isfinite(f['basis']))
    assert np.allclose(f['basis'], 0.0)


def test_cpsc_shift_causality():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(4, 96))
    y = rng.normal(size=(4, 24))
    out = apply_cpsc_shifts(
        x, y, np.full(4, 'mobility'), np.full(4, 'm0'), np.array([f'w{i}' for i in range(4)])
    )
    assert out['x'].shape == (12, 96)
    assert out['y'].shape == (12, 24)
    # Shift s=1: y[:, 0] must equal original x[:, -1] and y[:, 1:] equal y[:, :-1]
    assert np.allclose(out['y'][4:8, 0], x[:, -1])
    assert np.allclose(out['y'][4:8, 1:], y[:, :-1])
    # Shift s=2: y[:, :2] must equal original x[:, -2:]
    assert np.allclose(out['y'][8:12, :2], x[:, -2:])


def test_prompt_formatting():
    meta = {'elec__s0': {'variable': 'power load', 'frequency': '15min', 'units': 'kW'}}
    dom_p = format_prompt('elec__s0', 'electricity', 24, meta, blank=False)
    blk_p = format_prompt('elec__s0', 'electricity', 24, meta, blank=True)
    assert '15min' in dom_p and 'electricity' in dom_p
    assert 'electricity' not in blk_p and '15min' not in blk_p


def test_invalid_lookback_raises():
    with pytest.raises(ValueError):
        extract_causal_features(np.zeros((2, 48)), horizon=24)
