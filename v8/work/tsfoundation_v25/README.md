# Numerical forecasting implementation

The predictor uses Llama hidden states, three historical patch resolutions, a bank of 12 trajectories, a scalar residual and a five-quantile head. The tokenizer sees the description and horizon. Only the historical values enter the numerical feature builders. Stage 1 uses low-rank updates to the pretrained attention and feedforward layers and trains the numerical modules. The final numerical prediction requires no text decoding.

## Relevant entry points

* `features_v2.py` and `features_v25.py` implement the causal history features, bases, normalization and small-scale safeguard.
* `synth_prior_v25.py` samples analytical signals. The main initialization uses 96,000 windows in batches of 48.
* `model_v25.py` implements both the language-backbone predictor and the compact encoder. The suffix in source filenames is retained for compatibility with saved configurations.
* `train_v25.py` fits the pooled models and selects the epoch on validation MASE for the included domains. The compact encoder uses its own schedule. `stage1_controls.py` implements the extra single-factor controls.
* `stage2_igatpa_v25.py` uses the shared numerical forecast as its fallback. The inner folds remove training targets overlapping the held-out targets of a series. Overlapping histories are possible.
* `forecast.py` accepts a local, trusted checkpoint and unlabeled histories. Benchmark replay and unit changes are separate options.
* `../protocol.py` declares the schedules. Use it to print commands before starting a new fit.

The data preparation and environment settings appear in [the reproduction guide](../../README.md). The original research model and third-party base weights must be obtained or rebuilt independently. The project distributes the score inputs without those checkpoints.
