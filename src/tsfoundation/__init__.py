from .features import BASIS_NAMES, DOMAINS, apply_cpsc_shifts, extract_causal_features, format_prompt

__version__ = '2.0.0'

__all__ = [
    'BASIS_NAMES',
    'DOMAINS',
    'apply_cpsc_shifts',
    'extract_causal_features',
    'format_prompt',
    'TSFoundationForecaster',
    'SpectralBasisGatedLLM',
    'MatchedTransformerForecaster',
    'quantile_trajectory_loss',
]


def __getattr__(name: str):
    if name == 'TSFoundationForecaster':
        from .forecaster import TSFoundationForecaster
        return TSFoundationForecaster
    if name in ('SpectralBasisGatedLLM', 'MatchedTransformerForecaster'):
        from . import sbg_llm
        return getattr(sbg_llm, name)
    if name == 'quantile_trajectory_loss':
        from .losses import quantile_trajectory_loss
        return quantile_trajectory_loss
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
