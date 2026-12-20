# TS-Foundation

**A shared numerical forecaster for heterogeneous time series**

A language model reads the task description and numerical features of the last 96 observations. Its hidden states determine how much weight to give each of twelve candidate trajectories at every forecast step. A numerical head returns a median and four additional quantiles in the original measurement units.

![Numerical pathway from the history and instruction to a forecast](docs/assets/tsfoundation_architecture.svg)

## Reproduce the analysis

Use a clean checkout with Python 3.11, NumPy and pandas. Verification runs offline on CPU. Matplotlib is only needed to regenerate graphics.

```bash
python3 -m pip install -r v8/requirements-cpu.txt
python3 -I -B scripts/verify_reproducibility.py --out recomputed
```

The verifier checks the repository manifest and each input digest. It reconstructs the forecast averages, comparison tables, accuracy intervals, calibration choices and transfer results. To draw the figures locally, run `python3 -I -B v8/work/figures.py --out generated_figures`.

## Code and data

| Purpose | Start here |
| --- | --- |
| Rebuild the forecasts or repeat an evaluation | [Reproduction guide](v8/README.md) |
| Match an analysis to its inputs and outputs | [Evidence index](docs/REVIEWER_REPRODUCTION_MAP.md) |
| Inspect the numerical predictor and training code | [Model](v8/work/tsfoundation_v25) · [Training schedules](v8/work/protocol.py) |
| Reconstruct the six source datasets | [Source recipe](archives/TSF_source_recipe.zip) · [Window builder](v8/work/prepare_inputs.py) |
| Inspect the additional controls | [Comparison code](v8/work/extension) · [Tables](v8/work/scores) |

The primary comparison scores an average of three neural forecasts. Separate tables report the average of three independently computed errors. The 42 primary series come from six domains represented during pooled training. Domain exclusion and target-specific updating have separate evaluations.

The scored artifacts permit independent computation from stored forecasts and error arrays. New fitting requires provider data, compatible GPUs and separately obtained pretrained models. This repository contains no trained weights for the current predictor. See the [license](LICENSE) and [third-party notices](THIRD-PARTY-NOTICES.md).

<details>
<summary>Earlier implementations</summary>

The root `src`, `examples`, `results` and the older archives document earlier models. For those analyses, use `python3 -I -B scripts/verify_reproducibility.py --legacy`. The current analysis imports its own modules from `v8/work`. The historical package has different prediction mechanisms and score definitions. Use the [evidence index](docs/REVIEWER_REPRODUCTION_MAP.md) to identify the correct tables.
</details>
