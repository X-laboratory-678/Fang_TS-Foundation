> Historical documentation. For the current models and scoring commands, use the [reproduction guide](../v8/README.md).

# Model Registry and Experimental Specifications

This document summarizes every model family, mechanistic ablation, and baseline evaluated in the revised study, clarifying the exact relationship between the text-mode diagnostic branch (`TS-Foundation`) and the continuous multimodal branch (`TS-Foundation-Direct`).

## 1. Proposed Framework Branches

The framework investigates LLM-based heterogeneous time-series forecasting through two complementary branches built on the same frozen base LLM (`meta-llama/Meta-Llama-3-8B-Instruct`) and identical chronological training/validation/test splits:

| Model / Branch | Backbone & Precision | Adapter / Head | Training Objective | Role in Study | Source Code |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TS-Foundation-Direct** (`SBG-LLM + CPSC + IG-ATPA`) | `Llama-3-8B-Instruct` (4-bit NF4, bfloat16 compute) | LoRA (`r=16, alpha=32`, 41.9M) + 3-scale patch projections + 6-basis spectral gate + 5-quantile residual head (12.8M; 0.68% total trainable) | Stage 1: Weighted Pinball + first-difference L1 + CPSC intra-window shift augmentation (`s in {0,1,2}`). Stage 2: IG-ATPA (80/20 inner holdout + L2 prior anchor + trajectory margin). | Primary flagship forecaster. Eliminates parse/flatline failure (`0%` parse failures), speeds inference ~1,000x (`14–19 ms/window`), and outperforms all TSFM baselines on both H=3 and H=24. | `src/tsfoundation/sbg_llm.py`, `src/tsfoundation/features.py`, `src/tsfoundation/adaptation.py`, `src/tsfoundation/forecaster.py`, `src/tsfoundation/train_direct.py` |
| **TS-Foundation (Text / ATPO)** (`shared`, `full50`) | `Llama-3-8B-Instruct` (8-bit) | LoRA (`r=8, alpha=16`, 7 proj. modules) | Stage 1: Next-token SFT (`lr=8e-5`). Stage 2: Anchored Trajectory Preference Optimization (frozen-ref DPO `beta=0.5, eta=0.2, anchor=1.0`, `lr=3e-6`, real deduplicated rollouts only). | Mechanistic diagnostic & causal branch proving that autoregressive digit-token flatline collapse is resolved by trajectory preference optimization (`F11` flipped-pair placebo `+21.00 kW`) and verifying 6-domain LODO & external GIFT-Eval transfer. | `archives/TSF_code.zip`, `archives/TSF_trajectory_audit.zip` |

*Note on quantization and LoRA rank*: The text-mode branch retains 8-bit base loading (`r=8, alpha=16`) to preserve exact bit-for-bit continuity with the audited chronological replay archives (`archives/TSF_chronological_replay.zip`). The continuous `TS-Foundation-Direct` branch adopts 4-bit NF4 double quantization (`r=16, alpha=32`) with non-reentrant gradient checkpointing so multimodal sequence batches (`bs=32`) train cleanly on a single 24 GB RTX 4090 GPU.

## 2. Mechanistic Ablations (Controlled Component Isolation)

Each ablation removes exactly one component from `TS-Foundation-Direct` under identical data splits and seeds:

| Ablation | Removed Component | Key Result (`MASE_s`, H=3 / H=24) | Scientific Conclusion |
| :--- | :--- | :---: | :--- |
| **`MatchedTransformerForecaster` (`No-LLM`)** | Replaces `Llama-3-8B` with a 4-layer Transformer encoder (`d=256`, 8 heads); keeps identical 3-scale patches, 6-basis gate, CPSC, and loss. | `0.5611 ± 0.0145` / `0.8535 ± 0.0075` (3 seeds) | Degrades **6/6** matched seed x horizon pairs (`p < 0.0001` at H=3, `p = 0.0176` at H=24); without `Llama-3-8B`, H=3 falls behind `Chronos-2 (0.5565)`. |
| **`Blank-Prompt`** | Replaces domain/variable/cadence prompt with generic `"Forecast the next H values..."`; keeps `Llama-3-8B`, 6-basis gate, and CPSC. | `0.5355` (`s11`) / `0.8497` (`s11`), `0.8504` (`s47`) | Drops electricity `lag96` gate weight from `0.559` to `0.378` (H=24) and degrades all **6/6** domains on matched seed 47 (`0.8316 -> 0.8504`). |
| **`No-CPSC` (`v4_llama_domain`)** | Disables intra-window phase-shift augmentation (`s in {1,2}`). | `0.6691` / `0.8573` (`s11`) | Severe H=3 periodic degradation (`+20.1%` error, `p < 0.0001`), confirming stride-3 clock-phase aliasing. |
| **`Dual-Anchor` (`v3_llama_domain`)** | Removes 6-basis spectral gate (retains only `last` + `mean` dual anchor) and CPSC. | `0.6950` / `0.8601` (`s11`) | Demonstrates that explicit multi-lag spectral basis gating resolves cross-regime anchor conflict. |
| **Flipped-Pair Placebo (`F11`)** | Text-mode ATPO with identical step budget and candidate pool, but swapped `(chosen, rejected)` labels. | Electricity H=24: `66.72 kW` vs ATPO `45.72 kW` | Proves ATPO gains (`+21.00 kW`, `24/25` days) stem causally from preference ordering rather than extra optimization steps or regularization. |
| **Equal-Step (`S`) & Time-Matched (`T`) SFT** | Text-mode continued SFT matched in gradient steps (`S`) or wall-clock time (`T`) to ATPO (`P`). | `S: 59.45 kW`, `T: 52.89 kW` vs `P: 45.67 kW` (3 seeds) | ATPO outperforms both equal-step (`+13.78 kW`) and time-matched (`+7.22 kW`) SFT across 3/3 seeds (all 95% CIs > 0). |

## 3. External Baselines (All Evaluated on Identical Windows & Causal `MASE_s`)

### Dedicated Zero-Shot Time-Series Foundation Models (TSFMs)
- **`Chronos-2`** (`amazon/chronos-2`, commit `29ec3766`): Zero-shot evaluation on all 5,093 Main Test windows and 1,078 GIFT-Eval windows; also audited under target-domain fine-tuning (`results/baseline_target_adaptation_val.csv`).
- **`Moirai-2`** (`Salesforce/moirai-2.0-R-small`, commit `30f43ff0`): Zero-shot evaluation on identical Main Test and GIFT-Eval cohorts.
- **`TimesFM-2.5`** (`google/timesfm-2.5-200m-transformers`, commit `5a9806b9`): Zero-shot evaluation on Main Test and GIFT-Eval; target-domain fine-tuning audited (`10/12` domain x horizon settings degrade relative to pooled).

### Pooled Multi-Domain Neural, LLM, and Classical Baselines
All trained on the exact same 6-domain `sft` cohort (`archives/TSF_code.zip`) and evaluated zero-shot on GIFT-Eval (`results/gifteval_7task_overall.csv`):
- **`Time-LLM`**: Reprogramming-based LLM forecaster trained on the pooled 6-domain SFT cohort.
- **`PatchTST`**: Channel-independent patched Transformer (also audited under target-domain adaptation: `7/12` settings degrade).
- **`DLinear`**: Decomposition linear model.
- **`LSTM`** & **`Transformer`**: Sequence-to-sequence recurrent and encoder-decoder baselines.
- **`LightGBM`** & **`Ridge`**: Lag-feature gradient-boosted trees and regularized linear regression.

### Naive Reference Baselines
- **`Persistence`**: Repeats the final observed value `x_{t-1}` across all `H` forecast steps.
- **`Seasonal`**: Repeats the historical seasonal cycle at domain period `m` (`electricity: 96`, `environment: 24`, `finance: 5`, `industrial: 12`, `mobility: 24`, `retail: 7`).

## 4. Mapping Internal Artifact Keys in `evidence/direct_predictions_evidence.zip`

Raw `.npz` archives in `evidence/direct_predictions_evidence.zip` retain their original run folder identifiers to preserve unmodified SHA-256 provenance from training logs:

| Paper Model Name | Run Folder Key in `evidence/direct_predictions_evidence.zip` |
| :--- | :--- |
| `TS-Foundation-Direct` (H=3, 3 seeds) | `v4shift_llama_domain_h3_s11`, `v4shift6_llama_domain_h3_s29`, `v4shift_llama_domain_h3_s47` |
| `TS-Foundation-Direct` (H=24, 3 seeds) | `v4shift_llama_domain_h24_s11`, `v4shift_llama_domain_h24_s29`, `v4shift_llama_domain_h24_s47` |
| Ablation: `No-LLM` (H=3 & H=24, 3 seeds) | `v4shift_no_llm_domain_h{3,24}_s{11,29,47}` |
| Ablation: `Blank-Prompt` (H=3 & H=24) | `v4shift_llama_blank_h3_s11`, `v4shift_llama_blank_h24_s{11,47}` |
| Ablation: `No-CPSC` | `v4_llama_domain_h{3,24}_s11` |
| Ablation: `Dual-Anchor` | `v3_llama_domain_h{3,24}_s11` |
