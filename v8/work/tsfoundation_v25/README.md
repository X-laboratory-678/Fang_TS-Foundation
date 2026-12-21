# Numerical forecasting implementation

## From the input to Figure 1B

The task prompt describes the variable, sampling interval, unit, domain, horizon and properties inferred from the 96 observed values. A summary token, eight 12-step patches, 24 four-step patches and six recent pairs encode the history. One query per forecast step follows these 39 tokens. Causal attention gives each query access to the prompt, the history and earlier queries. All queries are constructed before prediction.

For each lead, the [numerical head](model_v25.py) produces 12 mixture logits, a median correction and four spacing parameters. The softmax-weighted historical candidates and correction give the central forecast. [Ordered quantile assembly](model_v2.py) applies positive spacings and the history-dependent lower bound. The predictor returns the 10th, 25th, 50th, 75th and 90th percentiles in native units.

## Training and the two paths in Figure 2A

- [Synthetic initialization](synth_prior_v25.py) uses eight process families and 96,000 windows in the main schedule. [Pooled training](train_v25.py) retains synthetic replay and weight anchoring. The pretrained 8B backbone stays frozen while the rank-16 adapters and numerical modules learn from the pooled domains.
- [Familiar domains](stage2_igatpa_v25.py) keep the shared model fixed and fit 20 calibration parameters on 50 or 512 earlier windows. Validation selects whether to apply the calibration. An inactive update reuses the shared forecast.
- [External tasks](../extension/adapt.py) start from separate copies of the shared checkpoint. Each task updates the adapters and numerical modules using 512 earlier windows. The initial checkpoint is among the validation choices.

## Relevant entry points

* `features_v2.py` and `features_v25.py` implement the causal history features, bases, normalization and small-scale safeguard.
* `synth_prior_v25.py` samples analytical signals. The main initialization uses 96,000 windows in batches of 48.
* `model_v25.py` implements both the language-backbone predictor and the compact encoder. The suffix in source filenames is retained for compatibility with saved configurations.
* `train_v25.py` fits the pooled models and selects the epoch on validation MASE for the included domains. The compact encoder uses its own schedule. `stage1_controls.py` implements the extra single-factor controls.
* `stage2_igatpa_v25.py` uses the shared numerical forecast as its fallback. The inner folds remove training targets overlapping the held-out targets of a series. Overlapping histories are possible.
* `forecast.py` accepts a local, trusted checkpoint and unlabeled histories. Benchmark replay and unit changes are separate options.
* `../protocol.py` declares the schedules. Use it to print commands before starting a new fit.

The data preparation and environment settings appear in [the reproduction guide](../../README.md). The public scoring route uses stored forecasts. New inference requires fitted states and separate access to the pretrained backbone.
