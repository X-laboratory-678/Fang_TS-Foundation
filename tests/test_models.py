"""Unit tests for MatchedTransformerForecaster, TSFoundationForecaster, and losses."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from tsfoundation import TSFoundationForecaster
from tsfoundation.features import extract_causal_features
from tsfoundation.losses import quantile_trajectory_loss
from tsfoundation.sbg_llm import MatchedTransformerForecaster


@pytest.mark.parametrize('horizon', [3, 24])
def test_matched_transformer_forward_backward(horizon):
    rng = np.random.default_rng(horizon)
    x = rng.normal(loc=20.0, scale=5.0, size=(4, 96))
    y = rng.normal(loc=20.0, scale=5.0, size=(4, horizon))
    f = extract_causal_features(x, horizon=horizon)

    model = MatchedTransformerForecaster(horizon=horizon)
    pids = torch.zeros((4, 1), dtype=torch.long)
    pmask = torch.ones((4, 1), dtype=torch.long)
    q_out = model(
        pids, pmask,
        torch.from_numpy(f['fine']),
        torch.from_numpy(f['coarse']),
        torch.from_numpy(f['recent']),
        torch.from_numpy(f['stats']),
        torch.from_numpy(f['q_feat']),
        torch.from_numpy(f['basis']),
    )
    assert q_out.shape == (4, horizon, 5)
    assert model.last_w_gate.shape == (4, horizon, 6)
    assert torch.allclose(model.last_w_gate.sum(dim=-1), torch.ones(4, horizon), atol=1e-5)

    y_norm = torch.from_numpy(((y - f['win_mean']) / f['scale']).astype(np.float32))
    loss = quantile_trajectory_loss(
        q_out, y_norm, torch.from_numpy(f['z_last']),
        pref_negatives=[torch.from_numpy(f['neg_pers']), torch.from_numpy(f['neg_ema'])],
        pref_weight=0.15,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_high_level_forecaster_api():
    rng = np.random.default_rng(42)
    x = rng.normal(loc=100.0, scale=12.0, size=(3, 96))
    fc = TSFoundationForecaster(horizon=24, arch='no_llm', device='cpu')
    med = fc.predict(x)
    assert med.shape == (3, 24)

    q_out, gates = fc.predict(x[0], domains='electricity', return_quantiles=True, return_gates=True)
    assert q_out.shape == (24, 5)
    assert gates.shape == (24, 6)
    summary = fc.summarize_gates(gates)
    assert pytest.approx(sum(summary.values()), abs=1e-5) == 1.0
    # At initialization bias[n_quantiles] = 2.0 favors persistence anchor (basis 0)
    assert summary['last'] > 0.5
