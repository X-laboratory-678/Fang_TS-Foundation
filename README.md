# TS-Foundation: Reproducibility Code and Evidence Release

This repository contains the modular model implementation, data-reconstruction recipes, packaged raw predictions, and offline CPU verification suite for **TS-Foundation** (revised for Cell Press *Patterns*).

## Scientific Summary

We diagnose three structural failure modes in heterogeneous LLM time-series forecasting and evaluate targeted architectural and training mechanisms across six physical domains (electricity, air quality, foreign exchange, industrial sensors, urban mobility, retail) and seven external GIFT-Eval tasks:

1. **Autoregressive Digit-Token Flatline Collapse** -> Addressed in token space by **Anchored Trajectory Preference Optimization (ATPO)** (causally verified against equal-step SFT, wall-clock time-matched SFT, and a flipped-pair placebo on Electricity H=24) and resolved structurally by a continuous multi-quantile residual readout (`0%` parse failure, `14–18 ms/window` inference).
2. **Dynamical Regime Anchor Conflict & Stride-3 Phase Aliasing** -> Addressed by **SBG-LLM** (semantic-conditioned 6-basis spectral anchor gating over `[last, mean, lag7, lag24, med24, lag96]` in `tsfoundation/sbg_llm.py`) combined with **CPSC** (causal intra-window phase-shift consistency in `tsfoundation/features.py`).
3. **Target-Domain Adaptation Overfit Collapse** -> Addressed by **IG-ATPA** (inner-guarded anchored trajectory-preference adaptation with an internal 80/20 interleaved holdout in `tsfoundation/adaptation.py`).

For full specifications of all 18 evaluated models and ablations (including reconciliation of the text-mode 8-bit LoRA `r=8` branch and the continuous 4-bit NF4 LoRA `r=16` branch), see [`docs/MODEL_REGISTRY.md`](docs/MODEL_REGISTRY.md). For a point-by-point mapping to every reviewer comment (`R1.1–R2.9`), see [`docs/REVIEWER_REPRODUCTION_MAP.md`](docs/REVIEWER_REPRODUCTION_MAP.md). For legacy-to-rebuilt table reconciliation, see [`docs/LEGACY_TO_REBUILT_MAP.md`](docs/LEGACY_TO_REBUILT_MAP.md).

## Repository Layout

```text
.
├── tsfoundation/                  # Core Python package (SBG-LLM, No-LLM ablation, CPSC, IG-ATPA)
│   ├── features.py                # Scale-invariant 3-scale patches, 6-basis anchors, CPSC shifts
│   ├── sbg_llm.py                 # SpectralBasisGatedLLM and MatchedTransformerForecaster
│   ├── losses.py                  # Weighted pinball, first-difference trajectory, and margin losses
│   ├── adaptation.py              # Inner-guarded Stage-2 adaptation (IG-ATPA)
│   └── train_direct.py            # CLI training/evaluation entry point
├── scripts/
│   ├── verify_reproducibility.py  # Standalone 12-check offline CPU verifier (no GPU required)
│   └── plot_figures.py            # Optional manuscript figure generator (invoked via --plot)
├── results/                       # Verified CSV summary tables (main test, bootstrap CIs, gates, ATPO, LODO, GIFT-Eval)
├── evidence/                      # Packaged raw prediction arrays and control rollouts (< 41 MB/file)
│   ├── direct_predictions_evidence.zip
│   └── benchmark_controls_evidence.zip
├── archives/                      # Original audited text-mode code, recipes, and chronological replay archives
│   ├── TSF_source_recipe.zip
│   ├── TSF_code.zip
│   ├── TSF_chronological_replay.zip
│   ├── TSF_review_tables.zip
│   ├── TSF_experiments.zip
│   ├── TSF_trajectory_audit.zip
│   ├── TSF_training_signal.zip
│   └── TSF_main_reference.zip
├── docs/                          # Model registry, reviewer reproduction map, legacy table map
├── EXTERNAL_WEIGHTS_SHA256SUMS    # SHA-256 digests for external Zenodo/HF adapter archives (> 100 MB)
└── SHA256SUMS                     # SHA-256 manifest for all files in this release
```

## Quickstart Verification (CPU Only, ~35 s)

Requirements: Python 3.10+, `numpy`, `pandas`, `torch` (CPU build suffices for package smoke test).

```bash
sha256sum -c SHA256SUMS
python3 -I -B scripts/verify_reproducibility.py
```

This standalone script uses no external paths and performs 12 checks from raw packaged predictions:
- Cryptographic integrity (`SHA256SUMS`) and `tsfoundation` module unit tests (affine basis invariance, CPSC shift causality, forward/backward pass).
- Unified causal `MASE_s` denominator audit across 72 baseline cells (`max |diff| < 1e-15`).
- Flagship `TS-Foundation-Direct` 3-seed and ensemble recomputation (`H=3: 0.5347 ± 0.0034 / 0.5246`; `H=24: 0.8437 ± 0.0143 / 0.8264`).
- 10,000-resample paired bootstrap CIs against `Chronos-2`, `Moirai-2`, `TimesFM-2.5`, 3-seed `No-LLM` (`6/6` matched seed x horizon wins), and `No-CPSC`.
- Stage-2 `IG-ATPA` (`4/4` wins over matched SFT) and 6-basis spectral gate interpretability (`electricity lag96`: Domain `0.559` vs Blank `0.378`; matched seed-47 Domain > Blank on `6/6` domains).
- Text-mode ATPO 3-seed and flipped-pair placebo `F11` (`+21.00 kW`, `24/25` days), H=3 multi-seed (`0` failures), complete 6/6-domain LODO & permutation diagnostics, and 7-task GIFT-Eval (`1,078` windows).
- Full CPU replay of the original chronological split, table, and trajectory audits (`audit_calendar.py`, `rescore.py`, `check_tables.py`, `audit.py`).

To additionally regenerate manuscript figures from `results/*.csv` (requires `matplotlib`):

```bash
python3 -I -B scripts/verify_reproducibility.py --plot
```

## Training from Scratch (Single 24 GB GPU)

Obtain `meta-llama/Meta-Llama-3-8B-Instruct` under the Meta Llama 3 Community License and reconstruct datasets using `archives/TSF_source_recipe.zip`. Then run:

```bash
python3 -m tsfoundation.train_direct \
  --data_dir /path/to/prepared_splits \
  --test_dir /path/to/joined_test \
  --output_dir runs/direct_h24_s11 \
  --base_model /path/to/Meta-Llama-3-8B-Instruct \
  --horizon 24 --arch llama --prompt domain --cpsc --epochs 6 --batch_size 32 --seed 11
```

For the matched `No-LLM` ablation, pass `--arch no_llm` (no `--base_model` required). For the `Blank-Prompt` ablation, pass `--prompt blank`.

## Dataset and External Model Provenance

| Dataset / Model | Source / Identifier | Scope |
| :--- | :--- | :--- |
| ElectricityLoadDiagrams20112014 | UCI (`10.24432/C58C86`) | 12 series, 15 min |
| Beijing Multi-Site Air Quality | UCI (`10.24432/C5RK5G`) | 6 series, 1 hour |
| ECB Euro Foreign Exchange Rates | European Central Bank (`ecb.europa.eu`) | 7 series, daily |
| MetroPT-3 | UCI (`10.24432/C5VW3R`) | 4 series, 5 min |
| Bike Sharing Dataset | UCI (`10.24432/C5W894`) | 1 series, 1 hour |
| Online Retail II | UCI (`10.24432/C5CG6D`) | 12 series, daily |
| GIFT-Eval (7 tasks) | `Salesforce/GiftEval` (rev `30841734`) | 262 series, 1,078 windows |
| Base LLM | `meta-llama/Meta-Llama-3-8B-Instruct` | Obtained directly from Meta/HF |
| TSFM Baselines | `amazon/chronos-2` (`29ec3766`), `Salesforce/moirai-2.0-R-small` (`30f43ff0`), `google/timesfm-2.5-200m-transformers` (`5a9806b9`) | Zero-shot & target-adaptation controls |
