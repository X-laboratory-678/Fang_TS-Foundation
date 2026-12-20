# Reproducing TS-Foundation

Run the examples below from the repository root, in a clean checkout. The companion archive places the same analysis in `work/` and the source recipe in `evidence/`. The CPU scoring path requires no authentication or network after installation.

## 1. Check the saved evidence

```bash
python3 -m pip install -r v8/requirements-cpu.txt
sha256sum --check --quiet SHA256SUMS
python3 -I -B scripts/verify_reproducibility.py --out recomputed
python3 -I -B v8/work/figures.py --out generated_figures
```

Use a new or empty directory for `--out`. The shorter command `python3 -I -B scripts/verify_reproducibility.py` uses a temporary directory. Leave Python assertions enabled. The [evidence index](../docs/REVIEWER_REPRODUCTION_MAP.md) links the scientific comparisons to the regenerated tables.

* `work/DATA_SHA256SUMS` covers every score, input record and calibration artifact, plus the two prediction archives under `evidence/`.
* `work/reproduce.py` checks these digests, runs `rescore.py` and compares the new values to the supplied tables. It also checks the schedule inventory, chronological boundaries, decision records and complete outcome coverage.
* `work/inputs/reference` contains fixed source records, including hardware measurements and historical controls. Their checks establish file identity. They cannot reproduce elapsed time or a training trajectory. Recalculated comparisons use archived point or quantile forecasts, errors, validation records and aggregation weights.
* For the main comparison use the files prefixed `matched_`. The unprefixed tables preserve the original reference fits and secondary controls. Paired comparisons of individual model fits and forecasts averaged before scoring answer different questions.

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

The public materials are sufficient for the offline score and plot commands and for inspecting the numerical model training code. They do not replace the provider datasets, reproduce each proprietary or gated upstream environment, regenerate the previously trained model states, or establish that upstream pretraining excluded these data. The repository’s earlier demos, checkpoint identifiers and logs are retained solely for tracing their respective analyses. Do not combine those predictions with the primary evaluation without matching the window and predictor identifiers.
