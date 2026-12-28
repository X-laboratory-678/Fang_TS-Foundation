# TS-Foundation

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25692071.svg)](https://doi.org/10.5281/zenodo.25692071) · [Download Data S1 (ZIP, 1.19 MiB)](https://github.com/X-laboratory-678/Fang_TS-Foundation/releases/download/2026.12.28/Data_S1.zip)

**A unified framework for heterogeneous time-series forecasting and target-domain specialization**

TS-Foundation combines a task description with the latest 96 observations. At each forecast step the model weights 12 trajectories derived from that history, corrects the median and predicts four quantile spacings. It returns 3 or 24 steps in the original units.

![TS-Foundation learns across domains, adapts to local data and weights historical patterns to produce a median forecast and prediction intervals.](docs/assets/tsfoundation_architecture.svg)

On familiar domains, validation determines whether to calibrate the output of the shared model. For the seven external tasks, a separate copy updates the low-rank adapters and numerical layers on earlier target windows. The pretrained backbone stays frozen.

## Reproduce the primary scores

Run these commands from a clean checkout with Python 3.11. Once the dependencies are installed, verification runs offline on CPU using the stored forecasts.

```bash
python3 -m pip install -r v8/requirements-cpu.txt
python3 -I -B scripts/verify_reproducibility.py --out recomputed
```

Open `recomputed/paper/table_1.csv`. The `forecast` column gives six-domain seasonal MASE. TS-Foundation scores **0.5158 at 3 steps** and **0.8030 at 24 steps**. The forecast ensemble averages predictions before scoring. The separate `run_mean` column averages the individual fits' scores.

The public records cover TS-Foundation and 13 references. The verifier also rebuilds the paired intervals in Table 1, the public comparisons in Table S6B, the forecast bands in Figure 1B and the 1,078 paired error records in Figure 2B.

## Use the article supplement

Download [Data_S1.zip](https://github.com/X-laboratory-678/Fang_TS-Foundation/releases/download/2026.12.28/Data_S1.zip) from the [GitHub release](https://github.com/X-laboratory-678/Fang_TS-Foundation/releases/tag/2026.12.28). This article supplement is a separate file from the source archive on Zenodo. Save the ZIP in the repository root and leave it compressed. After installing the dependencies above, run the following command with a fresh output directory.

```bash
python3 -I -B scripts/verify_reproducibility.py --data-s1 Data_S1.zip --out paper_run --plot
```

The verifier checks the ZIP checksum and compares the reconstructed quantities with the plotting inputs. It adds the **Chronos-2 (4,000)** and **Compact + text** rows from the supplied summaries. The `source` column in `paper_run/paper/table_1.csv` identifies the origin of every row. Recomputing these two controls from their forecasts requires the complete analysis archive.

Find Figures 1–6 and S1–S3 in `paper_run/paper/figures/`. The [reproduction guide](v8/README.md) covers fonts, print sizing and access to the additional analyses. Running `--plot` alone reproduces the archived graphics from the initial scoring release.

## Cite the software

TS-Foundation Authors (2026). *TS-Foundation: Primary forecast records and scoring software*. Zenodo. [https://doi.org/10.5281/zenodo.25692071](https://doi.org/10.5281/zenodo.25692071)

The DOI identifies the [GitHub release](https://github.com/X-laboratory-678/Fang_TS-Foundation/releases/tag/2026.12.28) used for the article. Its source archive contains the primary forecasts and the CPU verification scripts.

## Code and records

| Goal | Where to start |
| --- | --- |
| Trace a figure or table to its inputs | [Evidence index](docs/REVIEWER_REPRODUCTION_MAP.md) · [Article checks](v8/work/paper_checks.py) |
| Inspect the predictor and training schedule | [Model](v8/work/tsfoundation_v25) · [Schedules](v8/work/protocol.py) |
| Reconstruct the six source datasets | [Source recipe](archives/TSF_source_recipe.zip) · [Window builder](v8/work/prepare_inputs.py) |
| Inspect the comparison protocols | [Comparison code](v8/work/extension) · [Reference tables](v8/work/scores) |

Fitting requires provider data, suitable GPUs and access to the relevant pretrained models. The complete analysis and trained-state archives are available through the lead contact under the terms described in the paper. See the [license](LICENSE) and [third-party notices](THIRD-PARTY-NOTICES.md).

<details>
<summary>Earlier implementations</summary>

The root `src` package, `examples`, `results` and older archives describe earlier models. Run `python3 -I -B scripts/verify_reproducibility.py --legacy` for those checks. The numerical study uses `v8/work` directly.

</details>
