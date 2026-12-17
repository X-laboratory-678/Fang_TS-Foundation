"""High-level estimator interface for TS-Foundation-Direct."""
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
import torch

from .adaptation import load_trainable_state, predict_quantiles
from .features import BASIS_NAMES, extract_causal_features
from .losses import Q_MEDIAN_IDX
from .sbg_llm import MatchedTransformerForecaster, SpectralBasisGatedLLM
from .train_direct import load_llama_4bit, precompute_prompts


class TSFoundationForecaster:
    """High-level wrapper around SBG-LLM (or the matched No-LLM ablation) for forecasting.

    Supports both the flagship 4-bit NF4 Llama-3-8B architecture (``arch="llama"``)
    and the lightweight CPU/GPU matched Transformer ablation (``arch="no_llm"``).
    """

    def __init__(
        self,
        horizon: int = 24,
        arch: str = 'llama',
        prompt_mode: str = 'domain',
        base_model_path: Optional[str] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: str = 'auto',
    ) -> None:
        if horizon not in (3, 24):
            raise ValueError(f'horizon must be 3 or 24, got {horizon}')
        if arch not in ('llama', 'no_llm'):
            raise ValueError(f'arch must be "llama" or "no_llm", got {arch}')
        if prompt_mode not in ('domain', 'blank'):
            raise ValueError(f'prompt_mode must be "domain" or "blank", got {prompt_mode}')

        self.horizon = horizon
        self.arch = arch
        self.prompt_mode = prompt_mode
        if device == 'auto':
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.tok = None
        if arch == 'llama':
            if not base_model_path:
                raise ValueError('base_model_path is required when arch="llama"')
            backbone, tok = load_llama_4bit(base_model_path)
            self.tok = tok
            self.model = SpectralBasisGatedLLM(backbone, horizon=horizon)
            for mod in (
                self.model.coarse_proj,
                self.model.fine_proj,
                self.model.recent_proj,
                self.model.stats_proj,
                self.model.query_proj,
                self.model.soft_norm,
                self.model.out_norm,
                self.model.head,
            ):
                mod.to(device=self.device, dtype=torch.float32)
            self.model.step_emb.data = self.model.step_emb.data.to(device=self.device, dtype=torch.float32)
        else:
            self.model = MatchedTransformerForecaster(horizon=horizon).to(self.device)

        if checkpoint_path is not None:
            load_trainable_state(self.model, checkpoint_path)

    def predict(
        self,
        history: np.ndarray,
        domains: Optional[Union[str, Sequence[str]]] = None,
        series_ids: Optional[Union[str, Sequence[str]]] = None,
        metadata: Optional[Mapping[str, Mapping[str, str]]] = None,
        batch_size: int = 64,
        return_quantiles: bool = False,
        return_gates: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, ...]]:
        """Generate median or 5-quantile forecasts from 96-step causal histories.

        Args:
            history: Array of shape ``(N, 96)`` or ``(96,)``.
            domains: Optional domain label (single string or length-``N`` sequence).
            series_ids: Optional series identifier (single string or length-``N`` sequence).
            metadata: Optional mapping ``series_id -> {variable, frequency, units}``.
            batch_size: Inference batch size.
            return_quantiles: If True, returns ``(N, H, 5)`` quantiles ``[0.1, 0.25, 0.5, 0.75, 0.9]``
                instead of the median forecast ``(N, H)``.
            return_gates: If True, also returns per-window spectral gate weights ``(N, H, 6)``
                ordered as ``BASIS_NAMES = (last, mean, lag7, lag24, med24, lag96)``.
        """
        x = np.asarray(history, dtype=np.float64)
        squeeze = x.ndim == 1
        if squeeze:
            x = x[None, :]
        n = x.shape[0]

        feats = extract_causal_features(x, self.horizon)
        if self.tok is not None:
            if isinstance(series_ids, str):
                sids = np.full(n, series_ids, dtype=str)
            elif series_ids is not None:
                sids = np.asarray(series_ids, dtype=str)
            else:
                sids = np.asarray([f's{i}' for i in range(n)], dtype=str)

            if isinstance(domains, str):
                doms = np.full(n, domains, dtype=str)
            elif domains is not None:
                doms = np.asarray(domains, dtype=str)
            else:
                doms = np.full(n, 'generic', dtype=str)

            pids, pmask, pidx = precompute_prompts(
                sids, doms, self.horizon, dict(metadata or {}), self.tok, blank=(self.prompt_mode == 'blank')
            )
        else:
            pids = torch.zeros((1, 1), dtype=torch.long)
            pmask = torch.ones((1, 1), dtype=torch.long)
            pidx = np.zeros(n, dtype=np.int64)

        if return_gates:
            y_q, gates = predict_quantiles(
                self.model, feats, pids, pmask, pidx, self.device, batch_size=batch_size, return_gates=True
            )
        else:
            y_q = predict_quantiles(
                self.model, feats, pids, pmask, pidx, self.device, batch_size=batch_size, return_gates=False
            )
            gates = None

        out = y_q if return_quantiles else y_q[:, :, Q_MEDIAN_IDX]
        if squeeze:
            out = out[0]
            if gates is not None:
                gates = gates[0]
        if return_gates:
            return out, gates
        return out

    @staticmethod
    def summarize_gates(gates: np.ndarray) -> Dict[str, float]:
        """Average spectral basis weights across windows and horizon steps."""
        arr = np.asarray(gates, dtype=np.float64)
        axes = tuple(range(arr.ndim - 1))
        means = arr.mean(axis=axes)
        return {name: float(means[i]) for i, name in enumerate(BASIS_NAMES)}
