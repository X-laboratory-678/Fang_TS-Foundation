"""Minimal end-to-end usage example of TSFoundationForecaster on real test windows.

Runs on CPU using the lightweight matched Transformer architecture (arch="no_llm")
with real electricity load histories extracted from evidence/direct_predictions_evidence.zip.
For flagship Llama-3-8B inference, pass arch="llama", base_model_path=..., checkpoint_path=...
"""
import io
import zipfile
from pathlib import Path
import numpy as np

from tsfoundation import TSFoundationForecaster

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_ZIP = REPO_ROOT / 'evidence' / 'direct_predictions_evidence.zip'


def main() -> None:
    with zipfile.ZipFile(EVIDENCE_ZIP) as zf:
        with np.load(io.BytesIO(zf.read('joined/electricity_h24.npz')), allow_pickle=True) as z:
            history = z['history'][:4].astype(np.float64)
            truth = z['truth'][:4].astype(np.float64)

    forecaster = TSFoundationForecaster(horizon=24, arch='no_llm', device='cpu')
    quantiles, gates = forecaster.predict(history, return_quantiles=True, return_gates=True)

    print(f'Input history shape : {history.shape}')
    print(f'Quantile output     : {quantiles.shape}  (q10, q25, q50, q75, q90)')
    print(f'Spectral gate shape : {gates.shape}      (last, mean, lag7, lag24, med24, lag96)')
    print(f'Initial gate means  : {forecaster.summarize_gates(gates)}')
    print(f'Sample truth[0, :4] : {np.round(truth[0, :4], 2)}')
    print(f'Sample pred [0, :4] : {np.round(quantiles[0, :4, 2], 2)}')


if __name__ == '__main__':
    main()
