# Numerical evidence index

Run the [score reconstruction](../v8/README.md). The regenerated filenames below are relative to the output folder. The [reference tables](../v8/work/scores) supply the expected values.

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
| Domain exclusion (Table S6A–C) | lodo_v25.csv, lodo_v25_paired.csv, lodo_v25_by_unit.csv, lodo_v25_series.csv | Numerical forecasters trained on five domains at 24 steps. Files beginning with lodo_short hold the shorter training schedule. |
| Text transfer (Table S6D–I) | lodo.csv, lodo_units.csv, lodo_series.csv, exact_test_check.csv | Three-step text generation, ordering checks and the separate donor comparison |
| Text-generating controls | pair_check.csv, atpo_by_run.csv, h3_controls.csv, h24_block_pairs.csv, exact_test_check.csv | Separate validation comparisons, preference ordering and descriptive similarity |
| Earlier labels on new tasks | matched_earlier_data.csv, matched_external_tasks.csv, matched_external_intervals.csv, matched_target_update_runs.csv | Shared versus updated forecasts on the same 24-step tasks |
| Additional estimators | matched_ranks.csv, matched_weights.csv, extension_weights.csv, matched_bias.csv | Base and equally augmented comparisons, with ties in denominators |
| Additional series | extension_ranks.csv, product_cells.csv, product_occurrence.csv, target_tasks.csv | Separate source, item and history-view checks |
| Two-day hourly forecasts | forward_tasks.csv, forward_overall.csv, forward_selection.csv | Within-system transfer and the optional day-two adjustment |

The earlier models under the repository root use separate releases. Their original documentation is indexed under [historical models](MODEL_REGISTRY.md) and [historical reconstruction](LEGACY_TO_REBUILT_MAP.md).
