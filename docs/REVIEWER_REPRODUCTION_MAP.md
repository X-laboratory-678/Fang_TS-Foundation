# From the paper to the records

Run the [reproduction commands](../v8/README.md) from the repository root. The paths below refer to the output directory chosen with `--out`. The [original tables](../v8/work/scores) remain available for comparison.

## Which records support each result?

| Paper item | Public reconstruction | Additional records |
| --- | --- | --- |
| Table 1 and Figure 3B | `paper/table_1.csv` joins run means, ensemble scores and `paper/paired_intervals.csv`. The public forecasts cover 14 predictors at both horizons. | With `--data-s1` the two further predictors come from the supplied summaries. For a fresh calculation of these controls, use `checks/rebuild.py` in the analysis archive. |
| Figure 1 | [History features](../v8/work/tsfoundation_v25/features_v25.py), [model](../v8/work/tsfoundation_v25/model_v25.py), `examples.json` and `paper/forecast_quartiles.json`. The five curves come from one 24-step origin averaged over three fits. | Data S1 supplies the histories and pattern weights in `work/diagrams/profiles.json`. Its `diagram_data.py` checks the original training and forecast windows against the analysis archive. |
| Figure 2A and Table S4 | [Familiar-domain calibration](../v8/work/tsfoundation_v25/stage2_igatpa_v25.py) and [external updates](../v8/work/extension/adapt.py) have separate training and validation records. | The full archive includes additional rate-selection and calibration checks. |
| Figure 2B and Figure 6B | `paper/paired_errors.csv` holds signed errors for each external origin. `matched_external_series.csv`, `matched_external_tasks.csv` and `matched_external_overall.csv` score absolute errors. | The same origins appear in Data S1's `work/diagrams/paired_errors.csv`. The verifier matches them in order, including series and task identifiers. |
| Figures 3A, 3C and 3D | `matched_run_mean_domain.csv` and `matched_run_mean_series.csv` compare individual fits. `matched_profile.csv` records forecast changes. | Data S1 supplies the hourly profiles, clock bands and additional change errors. |
| Figure 4 and Table S2 | `dynamic_examples.json`, `matched_paths.csv`, `gates.csv` and `matched_profile.csv` identify the illustrated origins and the full test comparisons. | The selected daily-cycle examples differ from the forecast used in Figure 1B. |
| Figure 5 | `matched_member_macro.csv`, `paired_ablation.csv` and `ablation_summary.csv` identify fits with matched training budgets. | Data S1 includes controlled fits and cumulative lead-wise differences under `work/journal/checks/`. |
| Figure 6A and Tables S6B and S20 | `paper/lodo_intervals.csv` reconstructs the numeric compact and fixed-rule comparisons, including the shorter compact schedule. | `prompt_lodo_intervals.csv` in the complete analysis adds the compact text, simulation-only and frozen reference comparisons. |
| Figure 6C and Table S21 | `matched_target_update_runs.csv` and `matched_external_overall.csv` describe the original single-rate schedule. | Use `search_means.csv` and `search_intervals.csv` in Data S1 for the validation-based rate search. |
| Figures S1–S3 | `gates.csv`, `interval_dynamics.csv`, `stage2_readout_overall.csv` and `cv_replay.csv` provide supporting summaries. | Data S1 contains the exact lead-wise weights, coverage, calibration and separate text-control inputs. The plot command exports panel values under `paper/figures/Values/`. |

### Reading the comparisons

- **Table 1.** Each domain receives equal weight after averaging within series and then across series. The difference is reference MASE minus TS-Foundation MASE. The 95% intervals use 30,000 paired draws of 14 consecutive origins with wraparound for rentals, and whole series elsewhere. Fit uncertainty and forecast averaging are reported separately.
- **Figure 2B.** For each of 1,078 origins from 262 series and seven tasks, scale forecast minus observation by the seasonal error scale. Average steps 1–12 and 13–24 separately, then map each coordinate `e` to `e / (1 + abs(e))` for display. The dashed circle uses the initial median radius. The solid circle uses the adapted median radius. Each arrow is twice the mean paired displacement within an initial grid cell. Use Figure 6B for the task-level MASE comparison.
- **Domain exclusion.** `target excluded` identifies the two five-domain refits. `pooled all domains` identifies the five fitted references that saw all six domains. Only persistence and seasonal lag use `context only`. The training labels were corrected after [the primary scoring revision](https://github.com/X-laboratory-678/Fang_TS-Foundation/tree/9d17cb9e1bf9413e04f2939985f4d39a94291805). This correction affects the training column at domain, series and unit level for both schedules.

## Further public records

| Comparison | Relevant files | Interpretation |
| --- | --- | --- |
| Predictor and forecast path | [features](../v8/work/tsfoundation_v25/features_v25.py), [head](../v8/work/tsfoundation_v25/model_v25.py), [inference](../v8/work/tsfoundation_v25/forecast.py) | Numerical points and ordered intervals without parsing text |
| Data and time splits | dataset_inventory.csv, phase_boundaries.csv, split_timestamps.csv, temporal_overlap.csv, augmented_separation.csv, matched_inside.csv | Disjoint targets and a separate restriction on histories |
| Overall accuracy and native units | matched_overall.csv, matched_domain.csv, matched_unit.csv, matched_series.csv | Average the forecasts and then score |
| Individual fits and uncertainty | matched_member_macro.csv, matched_run_mean_macro.csv, matched_run_mean_wins.csv, matched_intervals.csv, matched_bike_blocks.csv | Average errors, and resample paired series or blocks |
| Reference budgets | fit_record.csv, peer_cost.csv, matched_checkpoints.csv, matched_language_epochs.csv | Original searches and shorter additional fits |
| Forecast shapes and intervals | matched_shapes.csv, shape_audit.csv, interval_dynamics.csv, output_sign.csv, replay_units.csv, replay_units_domain.csv | Distinguish constant outputs, parsing failures and low variation |
| History contributions | gates.csv, matched_examples.csv, matched_profile.csv, matched_halves.csv | Weight summaries and the performance of the illustrated series |
| Calibration | stage2_readout_overall.csv, stage2_readout_by_seed.csv, cv_replay.csv, cv_support.csv | Earlier labels and the unchanged forecast option |
| Paired controls | v25_run_table.csv, ablation_summary.csv, paired_ablation.csv | Synthetic budgets and differences at the same training seed |
| Domain exclusion (Table S6A–C) | lodo_v25.csv, lodo_v25_paired.csv, lodo_v25_by_unit.csv, lodo_v25_series.csv | The training column separates refits, pooled references and fixed rules. Files beginning with lodo_short hold the shorter schedule. For the paired block intervals use paper/lodo_intervals.csv. |
| Text transfer (Table S6D–I) | lodo.csv, lodo_units.csv, lodo_series.csv, exact_test_check.csv | Three-step text generation, ordering checks and the separate donor comparison |
| Text-generating controls | pair_check.csv, atpo_by_run.csv, h3_controls.csv, h24_block_pairs.csv, exact_test_check.csv | Separate validation comparisons, preference ordering and descriptive similarity |
| Earlier labels on new tasks | matched_earlier_data.csv, matched_external_tasks.csv, matched_external_intervals.csv, matched_target_update_runs.csv | Shared versus updated forecasts on the same 24-step tasks |
| Additional estimators | matched_ranks.csv, matched_weights.csv, extension_weights.csv, matched_bias.csv | Base and equally augmented comparisons, with ties in denominators |
| Additional series | extension_ranks.csv, product_cells.csv, product_occurrence.csv, target_tasks.csv | Separate source, item and history-view checks |
| Two-day hourly forecasts | forward_tasks.csv, forward_overall.csv, forward_selection.csv | Within-system transfer and the optional day-two adjustment |

The earlier models under the repository root use separate releases. Their original documentation is indexed under [historical models](MODEL_REGISTRY.md) and [historical reconstruction](LEGACY_TO_REBUILT_MAP.md).
