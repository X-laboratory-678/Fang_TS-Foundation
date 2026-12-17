# TS-Foundation

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-0F4C81.svg)](LICENSE)
[![Offline Audit](https://img.shields.io/badge/Offline_CPU_Audit-12%2F12_Pass-0D9488.svg)](scripts/verify_reproducibility.py)
[![Patterns Revision](https://img.shields.io/badge/Patterns-PATTERNS--D--26--00666-475569.svg)](docs/REVIEWER_REPRODUCTION_MAP.md)

**TS-Foundation** is a spectral basis-gated language model framework for heterogeneous multi-domain time-series forecasting (`TS-Foundation-Direct`: **SBG-LLM + CPSC + IG-ATPA**), accompanied by its text-mode causal diagnostic branch (**ATPO**) and a self-contained offline verification suite for our *Patterns* revision (`PATTERNS-D-26-00666`).

Rather than tokenizing numerical targets as free-form decimal strings—where autoregressive LLMs suffer from flatline collapse, parse failures, and slow decoding—**TS-Foundation-Direct** pairs a frozen 4-bit `Llama-3-8B-Instruct` backbone (adapted via LoRA) with:

1. **Horizon-Adaptive 6-Basis Spectral Gate (`SBG-LLM`)**: routes each forecast step across six affine-invariant causal anchors (`last`, `mean`, `lag-7`, `lag-24`, `med-24`, `lag-96`), resolving cross-regime anchor conflict between martingale, stationary, and periodic domains.
2. **Causal Phase-Shift Consistency (`CPSC`)**: intra-window shift augmentation (`s in {0, 1, 2}`) that eliminates stride-aligned clock-phase aliasing in short-horizon periodic forecasting.
3. **Inner-Guarded Anchored Trajectory Preference Adaptation (`IG-ATPA`)**: leak-free target-domain adaptation combining an 80/20 inner-validation gate, an L2 prior anchor to pooled Stage-1 weights, and a trajectory margin against naive persistence.

<p align="center">
  <img src="docs/assets/tsfoundation_architecture.svg" alt="TS-Foundation-Direct architecture diagram" width="100%">
</p>

## Quick Start

> [!TIP]
> **For Reviewers and Reproducers (No GPU Required)**: Every metric, paired bootstrap confidence interval, spectral gate weight, ATPO placebo contrast, 6-domain LODO transfer table, and 7-task GIFT-Eval score reported in the manuscript can be independently re-verified from packaged raw predictions in ~35 seconds on CPU:
> ```bash
> python3 -I -B scripts/verify_reproducibility.py
> ```

### Installation

Clone the repository and install the `tsfoundation` package in editable mode:

```bash
git clone https://github.com/X-laboratory-678/Fang_TS-Foundation.git
cd Fang_TS-Foundation

# Minimal CPU install (NumPy/Pandas feature extraction + offline 12/12 verifier)
pip install -e .

# With PyTorch support (TSFoundationForecaster, MatchedTransformerForecaster, unit tests)
pip install -e ".[torch,dev]"

# Full GPU training stack (4-bit NF4 Llama-3-8B + LoRA + optional figure plotting)
pip install -e ".[train,plot]"
```

### Basic Usage

`TSFoundationForecaster` exposes a scikit-learn-style inference interface returning median point forecasts, calibrated multi-quantile intervals, and per-step 6-basis spectral gate weights. It runs out of the box on CPU using the matched Transformer ablation (`arch="no_llm"`), or with a trained `Llama-3-8B-Instruct` backbone (`arch="llama"`) on GPU:

```python
import numpy as np
from tsfoundation import TSFoundationForecaster

# 96-step lookback window (e.g., 15-min electricity load with daily period 96)
t = np.arange(96, dtype=np.float64)
history = (120.0 + 25.0 * np.sin(2.0 * np.pi * t / 96.0))[None, :]

# Use arch="llama", base_model_path=..., checkpoint_path=... for the flagship GPU model
forecaster = TSFoundationForecaster(horizon=24, arch="no_llm", device="cpu")
quantiles, gates = forecaster.predict(
    history,
    domains=["electricity"],
    return_quantiles=True,
    return_gates=True,
)

print("Quantile output shape:", quantiles.shape)       # (1, 24, 5): q10..q90
print("Median forecast (q50):", quantiles[0, :4, 2])
print("Mean 6-basis gates:", forecaster.summarize_gates(gates))
```

See runnable scripts in [`examples/`](examples/):
- [`examples/quickstart_forecast.py`](examples/quickstart_forecast.py) — loads real held-out electricity windows from `evidence/direct_predictions_evidence.zip` and runs `TSFoundationForecaster` multi-quantile & spectral-gate inference on CPU.
- [`examples/inspect_spectral_gates.py`](examples/inspect_spectral_gates.py) — prints the 6-domain spectral gate matrix across `H=24` Domain-Prompt, `H=24` Blank-Prompt, and `H=3` Domain-Prompt (horizon phase transition) from raw packaged logs.
- [`examples/reproduce_benchmarks.py`](examples/reproduce_benchmarks.py) — prints the H=3 and H=24 unified causal `MASE_s` leaderboards with 3-seed uncertainty and 10,000-draw paired bootstrap intervals.

---

## Benchmark Summary & Scientific Findings

All primary evaluations use a single unified causal seasonal `MASE_s` denominator estimated strictly on the training split (`PERIODS = {electricity: 96, environment: 24, finance: 5, industrial: 12, mobility: 24, retail: 7}`) across identical chronological test windows (**3,000 windows** at `H=3`, **2,093 windows** at `H=24`, 6 domains, 42 series).

| Model / Family | H = 3 `MASE_s` (3,000 win) | H = 24 `MASE_s` (2,093 win) | Bootstrap `p` vs. `Ours (3-seed)` | Inference Latency |
| :--- | :---: | :---: | :---: | :---: |
| **TS-Foundation-Direct (3-seed ensemble)** | **0.5246** | **0.8264** | `< 0.0001` vs. all TSFMs (H=3 & H=24) | ~45–54 ms / win (3x) |
| **TS-Foundation-Direct (3-seed mean ± SD)** | **0.5347 ± 0.0034** | **0.8437 ± 0.0143** | Reference (0% parse failures) | **14–18 ms / win** |
| Ablation: `No-LLM` (3-seed matched Transformer) | 0.5611 ± 0.0145 | 0.8535 ± 0.0075 | `< 0.0001` (H=3) / `0.0176` (H=24) | 2–3 ms / win |
| `Chronos-2` (Zero-shot TSFM) | 0.5565 | 0.8575 | `< 0.0001` (H=3) / `0.0414` (H=24) | ~12 ms / win |
| `Moirai-2` (Zero-shot TSFM) | 0.5793 | 0.8729 | `< 0.0001` (H=3 & H=24) | ~15 ms / win |
| `TimesFM-2.5` (Zero-shot TSFM) | 0.6304 | 0.9737 | `< 0.0001` (H=3 & H=24) | ~18 ms / win |
| Ablation: `No-CPSC` (`s11`, no phase shifts) | 0.6691 | 0.8573 | `< 0.0001` (H=3) / `0.0012` (H=24) | 14–18 ms / win |
| Ablation: `Dual-Anchor` (`s11`, no 6-basis gate) | 0.6950 | 0.8601 | `< 0.0001` (H=3) / `0.0001` (H=24) | 14–18 ms / win |
| `TS-Foundation` Text Mode (`full50`, ATPO) | 0.5966 | 1.0491 | `< 0.0001` (H=3 & H=24) | ~12–16 s / win |
| `PatchTST` (Pooled 6-domain neural) | 0.8951 | 1.2225 | `< 0.0001` (H=3 & H=24) | ~1 ms / win |
| `Time-LLM` (Pooled 6-domain LLM) | 1.1448 | 1.3942 | `< 0.0001` (H=3 & H=24) | ~35 ms / win |

<p align="center">
  <img src="docs/assets/spectral_routing_overview.svg" alt="Benchmark leaderboard and learned 6-basis spectral routing heatmap" width="100%">
</p>

### Key Empirical Findings

1. **LLM Backbone & Semantic Prompt Causality**: Holding the 3-scale patches, 6-basis spectral gate, CPSC augmentation, and loss strictly identical, `Llama-3-8B` outperforms the matched 4-layer Transformer (`No-LLM`) on **6/6** matched seed-by-horizon pairs (`H=3` and `H=24`, seeds `11, 29, 47`; `p < 0.0001` at H=3, `p = 0.0176` at H=24). Replacing domain/cadence prompts with a blank prompt shifts electricity `lag-96` routing down from `0.559 ± 0.111` to `0.378` (2-seed blank mean; `0.383` on `s11`) and degrades all **6/6** domains on matched seed `47` H=24 (`0.8316` vs. `0.8504`).
2. **Horizon Phase Transition & Clock-Phase Aliasing**: On 15-minute electricity load, the same architecture routes `0.909` weight to `last` at `H=3` (short-horizon inertia) and transitions to `0.559` weight on `lag-96` at `H=24` (24-hour diurnal cycle). Disabling CPSC intra-window shift augmentation degrades H=3 error by `+20.1%` (`0.5347 -> 0.6691`, `p < 0.0001`) due to stride-3 phase aliasing.
3. **Preference Causality & Safe Target Adaptation**: On Electricity H=24 (text branch, 3 seeds), real-rollout ATPO (`45.675 ± 0.703 kW`) improves over equal-step SFT (`+13.78 ± 1.09 kW`), wall-clock time-matched SFT (`+7.22 ± 2.17 kW`), and a **flipped-pair placebo `F11`** (`+21.00 kW`, 95% CI `[+10.23, +32.48]`, `24/25` days, `11/12` series). In continuous target adaptation, **IG-ATPA** beats matched SFT on **4/4** horizon-by-budget regimes (`k=50, 512`), whereas standard target fine-tuning degrades `TimesFM-2.5` on `10/12` and `PatchTST` on `7/12` domain-horizon settings (`results/baseline_target_adaptation_val.csv`).
4. **Scope & External Boundaries (LODO & GIFT-Eval)**: Across all **6/6** Leave-One-Domain-Out folds (H=3), cross-domain pre-training cuts zero-shot error by `-16.9%` to `-81.2%` relative to the blank base model, and history-permutation diagnostics trigger sharp degradation (`3.05x` on electricity, `1.71x` on mobility). On the official 7-task **GIFT-Eval** benchmark (1,078 zero-shot H=24 windows), text `TS-Foundation (shared)` (`2.2527`, `5` parse failures) outperforms all 7 non-TSFM pooled baselines (`3.13–3.70`), and `TS-Foundation-Direct` achieves the best non-TSFM task-median `MASE_s` (`0.8271`), while large-scale zero-shot TSFMs (`Chronos-2 1.5694`, `TimesFM-2.5 1.7697`, `Moirai-2 1.7709`) remain stronger on out-of-distribution extreme bursts such as `covid_deaths`.

---

## Framework Components

| Component | Path | Description |
| :--- | :--- | :--- |
| **Core Python Package** | [`src/tsfoundation/`](src/tsfoundation/) | Modular implementation of causal feature & CPSC extraction (`features.py`), 6-basis gated `Llama-3-8B` & `No-LLM` models (`sbg_llm.py`), Pinball/trajectory losses (`losses.py`), `IG-ATPA` adaptation (`adaptation.py`), high-level API (`forecaster.py`), and CLI training entry point (`train_direct.py`). |
| **Offline Verification Suite** | [`scripts/verify_reproducibility.py`](scripts/verify_reproducibility.py) | Standalone 12-check CPU audit validating `SHA256SUMS`, package invariants, unified causal `MASE_s` across 72 baseline cells, 3-seed flagship metrics, 10k paired bootstrap CIs, IG-ATPA, spectral gates, ATPO placebo contrasts, 6/6 LODO, 7-task GIFT-Eval, and audited legacy replay archives. |
| **Optional Plotting Script** | [`scripts/plot_figures.py`](scripts/plot_figures.py) | Regenerates the four publication figures (`PNG` + `PDF`) directly from [`results/`](results/) when invoked with `python3 -I -B scripts/verify_reproducibility.py --plot`. Pre-rendered binaries are intentionally excluded from git. |
| **Model & Reviewer Maps** | [`docs/`](docs/) | Complete architectural specs ([`MODEL_REGISTRY.md`](docs/MODEL_REGISTRY.md)), point-by-point reviewer mapping ([`REVIEWER_REPRODUCTION_MAP.md`](docs/REVIEWER_REPRODUCTION_MAP.md)), and legacy-to-rebuilt audit trail ([`LEGACY_TO_REBUILT_MAP.md`](docs/LEGACY_TO_REBUILT_MAP.md)). |
| **Raw Evidence & Archives** | [`results/`](results/), [`evidence/`](evidence/), [`archives/`](archives/) | Aggregated CSV tables, raw prediction `.npz` bundles, and cryptographically hashed provenance archives verified against [`SHA256SUMS`](SHA256SUMS) and [`EXTERNAL_WEIGHTS_SHA256SUMS`](EXTERNAL_WEIGHTS_SHA256SUMS). |
| **Examples & Tests** | [`examples/`](examples/), [`tests/`](tests/) | Runnable quickstart scripts and `pytest` unit/regression tests covering affine invariance, CPSC shift causality, non-crossing quantiles, `TSFoundationForecaster`, and the 12/12 verifier. |

---

## License

- **Source Code**: Licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).
- **Third-Party Model Weights & Datasets**: Pretrained weights (`meta-llama/Meta-Llama-3-8B-Instruct`, `amazon/chronos-2`, `Salesforce/moirai-2.0-R-small`, `google/timesfm-2.5-200m-transformers`) and public benchmark datasets are **not redistributed** in this repository and remain governed by their respective upstream licenses (including the Meta Llama 3 Community License). See [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) and [`EXTERNAL_WEIGHTS_SHA256SUMS`](EXTERNAL_WEIGHTS_SHA256SUMS) for exact commit hashes and attribution.

---

## Citation

If you build upon this codebase or reproduce experiments from our *Patterns* study, please cite:

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@article{fang2026tsfoundation,
  title   = {TS-Foundation: Spectral Basis-Gated Language Models for Heterogeneous Time-Series Forecasting},
  author  = {Fang, Xin and Li, Dongdong and others},
  journal = {Patterns (Cell Press, Revision PATTERNS-D-26-00666)},
  year    = {2026},
  url     = {https://github.com/X-laboratory-678/Fang_TS-Foundation}
}
```

</details>

---

## Usage Tips

- **Inspect spectral gate weights first**: When deploying to a new cadence or sensor family, call `forecaster.summarize_gates(out["gates"])` to verify whether routing concentrates on `last` (short-horizon inertia), `mean` (stationary mean-reversion), or seasonal lags (`lag-7`, `lag-24`, `lag-96`).
- **Enable CPSC when training on strided windows**: If your training windows are sampled at fixed strides (e.g., stride 3 or 24), keep `apply_cpsc_shifts(..., shifts=(0, 1, 2))` enabled to prevent clock-phase overfitting.
- **Prefer `IG-ATPA` over unconstrained fine-tuning on scarce target data**: Standard Stage-2 fine-tuning can overfit short target validation splits; `ig_atpa_adapt` enforces an 80/20 inner-holdout checkpoint and an L2 prior anchor toward pooled Stage-1 weights.
- **Keep external model weight hashes pinned**: When reproducing full GPU training or TSFM zero-shot runs, match the upstream Hugging Face revisions documented in [`EXTERNAL_WEIGHTS_SHA256SUMS`](EXTERNAL_WEIGHTS_SHA256SUMS).

---

## FAQ

<details>
<summary><b>1. What is the difference between TS-Foundation-Direct and text-mode TS-Foundation?</b></summary>
<p>
Both branches share the exact same frozen <code>Llama-3-8B-Instruct</code> backbone and chronological splits. Text-mode <code>TS-Foundation</code> (<code>shared</code>, <code>full50</code>) generates decimal strings autoregressively and serves as the mechanistic diagnostic branch proving trajectory preference causality (ATPO vs. equal-step SFT, time-matched SFT, and flipped-pair placebo <code>F11</code>). <code>TS-Foundation-Direct</code> (<code>SBG-LLM + CPSC + IG-ATPA</code>) replaces text decoding with continuous 6-basis spectral routing and a monotonic 5-quantile residual head, eliminating parse failures (<code>0%</code>), speeding inference ~1,000x (<code>14–18 ms/window</code>), and surpassing all evaluated TSFM baselines on both H=3 and H=24.
</p>
</details>

<details>
<summary><b>2. Does the Llama-3-8B backbone actually contribute beyond the 6-basis spectral gate?</b></summary>
<p>
Yes. <code>MatchedTransformerForecaster</code> (<code>No-LLM</code>) retains the exact same 3-scale patch tokenization, 6-basis spectral gate, CPSC shift augmentation, and loss, replacing only <code>Llama-3-8B</code> with a 4-layer Transformer encoder. Across 3 seeds and 2 horizons, <code>Llama-3-8B</code> outperforms <code>No-LLM</code> on <b>6/6</b> matched runs (H=3: <code>0.5347</code> vs. <code>0.5611</code>, <code>p &lt; 0.0001</code>; H=24: <code>0.8437</code> vs. <code>0.8535</code>, <code>p = 0.0176</code>). Removing semantic domain/cadence prompts (<code>Blank-Prompt</code>) reduces electricity <code>lag-96</code> routing from <code>0.559</code> to <code>0.378</code> and degrades 6/6 domains on matched seed 47 H=24.
</p>
</details>

<details>
<summary><b>3. How does TS-Foundation compare to Chronos-2, Moirai-2, and TimesFM-2.5 on external GIFT-Eval tasks?</b></summary>
<p>
On our 6-domain Main Test suite (5,093 windows), <code>TS-Foundation-Direct</code> achieves the lowest 6-domain macro <code>MASE_s</code> at both H=3 and H=24. On the unseen 7-task external GIFT-Eval benchmark (1,078 windows, H=24), text <code>shared</code> (<code>2.2527</code>) beats all 7 non-TSFM pooled baselines (<code>3.13–3.70</code>), and <code>TS-Foundation-Direct</code> achieves the best non-TSFM task-median <code>MASE_s</code> (<code>0.8271</code>), while pretrained zero-shot TSFMs (<code>Chronos-2 1.5694</code>, <code>TimesFM-2.5 1.7697</code>, <code>Moirai-2 1.7709</code>) retain an advantage on out-of-distribution extreme bursts such as <code>covid_deaths</code>.
</p>
</details>

<details>
<summary><b>4. Can I verify every paper table and p-value without a GPU or Llama-3 access?</b></summary>
<p>
Yes. Run <code>python3 -I -B scripts/verify_reproducibility.py</code> from the repository root (requires only Python 3.10+, NumPy, and Pandas). It validates <code>SHA256SUMS</code> and independently recomputes all 12 empirical verification checks directly from raw prediction arrays in <code>evidence/</code> and <code>archives/</code>.
</p>
</details>

<details>
<summary><b>5. Why are pre-rendered PNG/PDF plots not committed to this repository?</b></summary>
<p>
To keep the repository clean, lightweight, and code-first, only two small vector SVG overview diagrams are stored in <code>docs/assets/</code>. All four manuscript figures can be generated locally at 300 DPI at any time by running <code>python3 -I -B scripts/verify_reproducibility.py --plot</code> (or <code>python3 scripts/plot_figures.py</code>), which reads directly from <code>results/*.csv</code>.
</p>
</details>

<details>
<summary><b>6. How do I train TS-Foundation-Direct from scratch on a GPU?</b></summary>
<p>
Install the training extras (<code>pip install -e ".[train]"</code>), authenticate with Hugging Face for <code>meta-llama/Meta-Llama-3-8B-Instruct</code>, and invoke the CLI module:
<br><code>python3 -m tsfoundation.train_direct --horizon 24 --seed 11 --use-shift-aug --prompt-mode domain --data-dir /path/to/splits --llm-path meta-llama/Meta-Llama-3-8B-Instruct --out-dir ./runs/h24_s11</code>
<br>Single-seed Stage-1 + Stage-2 training fits on a single 24 GB GPU (RTX 4090) using 4-bit NF4 base weights and non-reentrant gradient checkpointing.
</p>
</details>

<details>
<summary><b>7. How do these results relate to the earlier submission (PATTERNS-D-26-00666)?</b></summary>
<p>
All unauthenticated legacy tables (including the retired Battery 2-decimal table and mixed-domain reuse figures) have been retired and replaced by cryptographically verifiable chronological experiments. See <a href="docs/LEGACY_TO_REBUILT_MAP.md"><code>docs/LEGACY_TO_REBUILT_MAP.md</code></a> for the complete 1-to-1 reconciliation table and <a href="docs/REVIEWER_REPRODUCTION_MAP.md"><code>docs/REVIEWER_REPRODUCTION_MAP.md</code></a> for the reviewer-item index.
</p>
</details>
