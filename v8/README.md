# Reproducing TS-Foundation

Use a clean checkout and run the repository commands from its root. The `v8` and `v25` path components keep existing configurations and archived forecasts readable.

## 1. Verify scores and figures

### From the public records

Use Python 3.11 and a new or empty output directory. Leave Python assertions enabled.

```bash
python3 -m pip install -r v8/requirements-cpu.txt
python3 -I -B scripts/verify_reproducibility.py --out recomputed
```

Omit `--out recomputed` to use temporary storage. The verifier checks `SHA256SUMS` and [the data manifest](work/DATA_SHA256SUMS), then rebuilds 136 tables and figure inputs and checks the identities of 37 archived references. The source records include timings and historical controls. New timing measurements require running the corresponding fits or inference jobs.

The [article checks](work/paper_checks.py) write a separate `recomputed/paper/` directory after the original scoring checks pass.

| File | What to check |
| --- | --- |
| `table_1.csv` | One row per predictor and horizon. A blank run mean or SD identifies a single predictor. The TS-Foundation row has no comparison against itself. |
| `paired_intervals.csv` | All 26 public Table 1 comparisons. A positive difference means lower MASE for TS-Foundation. |
| `lodo_intervals.csv` | Paired comparisons for domain exclusion using the main and shorter training schedules. The five-domain summary omits rentals from the average. |
| `forecast_quartiles.json` | The inner band for Figure 1B. Match its window to `../examples.json` for the observations, median and outer band. |
| `paired_errors.csv` | The two signed errors per origin before and after adaptation, in the order used by Figure 2B. |

The article uses 30,000 paired draws. Each draw resamples 14-origin circular blocks from the single rental series and whole series in the other domains. The original `matched_intervals.csv` and `lodo_v25_paired.csv` retain the earlier whole-series method. Use the files in `paper/` for the intervals in Tables 1 and S6B.

### With Data S1

Download [Data_S1.zip](https://github.com/X-laboratory-678/Fang_TS-Foundation/releases/download/2026.12.28/Data_S1.zip) or use the original ZIP supplied with the article. Save it in the repository root. The [verifier](../scripts/verify_reproducibility.py) checks the ZIP's SHA-256 checksum before extracting any files. Repacking the ZIP changes the checksum.

**SHA-256** `a034755cecd1b00f33e5661ea73fdbe6fdc7658e7f3aa00ebddcd8eeb3f93693`

```bash
python3 -I -B scripts/verify_reproducibility.py --data-s1 Data_S1.zip --out paper_run --plot
```

Omit `--plot` to check the data and export the 16 predictors in Table 1 without rendering graphics. The reported scores and intervals for `nmae_4000` and `Prompt` come from `controlled_primary.csv` and `controlled_intervals.csv` in Data S1. Their original forecast arrays are in the separate analysis archive.

The article plots and their source values appear under `paper_run/paper/figures/`. For the submission typography use Liberation Sans regular and bold as system fonts and set `TSF_ARIAL_DIR` to a local directory with licensed Arial regular and bold fonts. On the submission system, Figures 1–2 and S2–S3 used Liberation Sans, while Figures 3–6 and S1 used Arial. Other font installations can change text metrics. The wrapper passes the extra font directory to the first group of plots and uses system fonts for S2–S3.

For the standalone plotting route in Table S10, run the following commands **inside the extracted `Data_S1/` directory**. The optional print step uses `pypdf` to scale the artwork to 174 mm.

```bash
sha256sum --check --quiet SHA256SUMS
python3 -I -B work/figures.py --out new_figures --values
python3 -m pip install pypdf
python3 -I -B prepare_figures.py new_figures print
```

The standalone renderer uses the same available font list for all nine figures. To apply the print step to the repository output, replace `new_figures` in the last command with the path to `paper_run/paper/figures`. The older [score plots](work/figures.py) remain available through `--plot` without `--data-s1`.

### With the complete analysis archive

Extract `Data_S1.zip` and `TS-Foundation_Analysis.zip` side by side. Run these commands **inside `analysis/`**, using the programs shipped with that archive.

```bash
sha256sum --check --quiet SHA256SUMS
python3 -I -B work/reproduce.py --out recomputed
python3 -I -B verify_counts.py recomputed checked_totals.json
python3 -I -B verify_figures.py recomputed checked_panels.json
python3 -I -B checks/rebuild.py --out paired
python3 -I -B ../Data_S1/diagram_data.py --analysis .
```

This route rebuilds the added controls and sensitivity checks and verifies the histories, weights and quantiles behind the diagrams. The [evidence index](../docs/REVIEWER_REPRODUCTION_MAP.md) maps each comparison to the relevant files. The paper's lead contact provides the analysis and two parameter archives under the stated access terms. The trained states are needed for checkpoint inference. All CPU scoring commands above run from saved records.

### Regression tests

From the repository root, install pytest and run the tests against the same public command. The optional article test uses the original supplement. Without it, the remaining tests still cover score reconstruction, training labels and the paired intervals.

```bash
python3 -m pip install "pytest>=7.4"
python3 -m pytest tests/test_reproducibility.py
TSF_DATA_S1=Data_S1.zip python3 -m pytest tests/test_reproducibility.py
```

## 2. Rebuild historical inputs

The [six-source recipe](../archives/TSF_source_recipe.zip) lists the provider URLs, retrieval dates, file names and checksums. Follow the providers’ terms and retain the archived versions. If the ECB source has changed, consult the exact derived-value tests in the recipe. Prepare a separate data environment with PyArrow and the recipe requirements.

```bash
python3 -m zipfile -e archives/TSF_source_recipe.zip reconstruction
python3 -I -B reconstruction/TSF_source_recipe/rebuild.py --sources
python3 -I -B reconstruction/TSF_source_recipe/rebuild.py --check /path/to/provider_archives
python3 -I -B reconstruction/TSF_source_recipe/rebuild.py --rebuild /path/to/provider_archives processed
python3 -I -B v8/work/prepare_inputs.py --prepared processed --gift /path/to/gift_shards --out training_inputs
```

Use the Arrow files from [Salesforce/GiftEval](https://huggingface.co/datasets/Salesforce/GiftEval). Match the seven directories, file digests and series identifiers in [gift_lock.json](work/inputs/index/gift_lock.json). The preparation step checks the original training and validation cohorts and the separate 24-step external records. The custom comparisons use seasonal MASE. They are outside the official leaderboard.

## 3. Inspect or fit a predictor

The tested forecasting environment uses Python 3.12, PyTorch 2.7.1, Transformers 4.57.1, PEFT 0.17.1, bitsandbytes 0.48.1, safetensors 0.6.2, NumPy 2.2.6 and pandas 2.3.1. Separate baseline environments may require other packages. Obtain the pretrained [Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) model under the applicable license. Match the [model digests](work/inputs/index/backbone.json). Set the following variables in a shell with access to one suitable GPU.

```bash
export TSF_REPO="$PWD"
export TSF_RUNS="$PWD/training_inputs"
export TSF_LLAMA=/path/to/Meta-Llama-3-8B-Instruct
export CUDA_VISIBLE_DEVICES=0
python3 -I -B v8/work/protocol.py
python3 -I -B v8/work/protocol.py --run stage2_h24 --out fitted
```

The second command prints the initializer, all three pooled models and the calibration command. To start that complete sequence in a fresh output directory append `--execute`. Replace `stage2_h24` with `stage2_h3` for short forecasts or use `--run all` for all numerical schedules. The registry contains a separate compact model, the exclusion folds, matched 96,000-window controls and the older half-length controls. The launcher refuses to overwrite earlier outputs and logs each new training process. Trained states are absent from the release.

To make predictions after fitting, use the following command. Supply only checkpoints from a trusted source.

```bash
python3 -I -B v8/work/tsfoundation_v25/forecast.py --horizon 24 --benchmark --rescale \
  --checkpoint fitted/llama_v25_h24_s11/stage1_best.pt \
  fitted/llama_v25_h24_s29/stage1_best.pt fitted/llama_v25_h24_s47/stage1_best.pt \
  --out predictions_24
```

For your own series, replace `--benchmark --rescale` with `--input new_histories.npz --metadata series.json`. The archive must contain finite histories `x` of shape (N,96), series identifiers `sid`, domain names `d` and unique origin identifiers `ids`. Use the fields in [series.json](work/inputs/reference/series.json). See the [model notes](work/tsfoundation_v25/README.md) for the modules. Quantized GPU computations may differ across devices. The replay controls measure this discrepancy explicitly.

## 4. Additional comparisons

* `extension/matched.py` recomputes individual-run, ensemble and earlier-data comparisons. `extension/robustness.py` handles ordered bicycle blocks and error groups. `extension/report.py` reconstructs the earlier references and disjoint series checks.
* `extension/adapt.py` and `extension/native_update.py` describe the supervised updates for the numerical models and dedicated forecasters. Each updated task has its own copy of the pooled predictor. The required upstream code, third-party weights, earlier data and fitted source states must be provided separately.
* The four extra Time-LLM fits retain the first 2,200 updates. The [budget note](work/inputs/matched/time_limit.md) records the amendment. The repeat script makes this limit explicit for new runs. It requires the earlier training project and the upstream Time-LLM implementation. Its historical hash identifies the original launcher, which used a longer ceiling. Score replay needs neither launcher nor the upstream weights.
* `extension/holdout.py`, `products.py`, `history_views.py`, `occurrence.py` and `readout.py` define the additional series and optional adjustments. Decisions use historical or validation data. A forecast modified by a separate estimator has additional training and inference costs.

## 5. Two-day hourly panel

The [local evaluation plan](work/inputs/forward48/plan.md) specifies the full task set, eligibility, two-day forecast, alternative correction and quantities to report. [File identities](work/inputs/forward48/locked.sha256) specify the separate [GIFT-Eval snapshot](https://huggingface.co/datasets/Salesforce/GiftEval/tree/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0). Place each file under its task and frequency subdirectories.

```bash
python3 -I -B v8/work/extension/forward_data.py --raw /path/to/hourly_shards \
  --out hourly_inputs --outcome hourly_outcomes.npz
```

The training, selection and forecast programs use the input directory. The paired replay receipts record a separate check of unrounded output arrays on two machines. Container hashes can differ for arrays with identical numerical values. Withhold the separate outcome archive from those stages. `forward_predict.py` recursively uses each model’s first 24 predictions as part of its next input. `forward_pack.py lock` verifies the complete grid and commits selection records and forecast hashes before `forward_pack.py score` loads the outcomes. `forward_score.py` checks the identities, training and selection records, then recomputes the comparison from stored signed scaled residuals. The optional day-two adjustment has access to additional validation observations and is always reported separately.

## Reproducibility boundary

The repository supports CPU replay from saved forecasts. Data S1 supplies the article renderer and additional summaries. The complete analysis archive provides the remaining records for the controlled comparisons. New fitting requires the provider data and compatible upstream environments. The available records cannot establish whether upstream pretraining included a particular series. Match window and predictor identifiers before comparing any earlier release to this study.
