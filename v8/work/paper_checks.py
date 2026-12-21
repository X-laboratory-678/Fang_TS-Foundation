"""Rebuild manuscript comparisons from the public forecast records on CPU.

Keep these exports separate from the frozen primary scoring tables. The article
resamples 14 consecutive rental origins and whole series in every other domain.
"""
import json
import zipfile

import numpy as np
import pandas as pd

from extension import external, matched, robustness
from protocol import DOMS, RUNS, SEEDS
from rescore import get_npz_from_zip

DRAWS = 30_000
BLOCK = 14
# Keep the article's row order alongside the original forecast identifiers.
ORDER = ["TSF", "Chronos-2", "nmae_4000", "Moirai-2", "TimesFM-2.5", "Time-LLM", "Small", "Prompt",
         "PatchTST", "DLinear", "LSTM", "Transformer", "LightGBM", "Ridge", "Persistence", "Seasonal"]
EXTRA = ("nmae_4000", "Prompt")
PEERS = [name for name in ORDER if name != "TSF" and name not in EXTRA]
LABELS = {"TSF": "TS-Foundation", "Chronos-2": "Chronos-2 (1,000)", "nmae_4000": "Chronos-2 (4,000)",
          "Small": "Compact, numeric", "Prompt": "Compact + text", "Persistence": "Last value",
          "Seasonal": "Seasonal lag"}


def paired_draws(h, series, rentals):
    """Share every sampled index across columns, including the rental blocks."""
    assert series.index.is_unique and len(series) == 42
    assert set(series.index.get_level_values("d")) == set(DOMS)
    n = len(rentals)
    assert n == {3: 500, 24: 136}[h]
    assert len(series.loc["mobility"]) == 1
    np.testing.assert_allclose(rentals.mean(axis=0), series.loc["mobility"].iloc[0], rtol=1e-9, atol=5e-10)
    rng = np.random.default_rng(20261219 + h + BLOCK)
    rental_draws = np.empty((DRAWS, len(series.columns)))
    # Limit the size of the temporary array for the 500-origin horizon.
    for start in range(0, DRAWS, 1000):
        batch = rental_draws[start:start + 1000]
        offsets = rng.integers(0, n, size=(len(batch), (n + BLOCK - 1) // BLOCK, 1))
        indices = ((offsets + np.arange(BLOCK)) % n).reshape(len(batch), -1)[:, :n]
        batch[:] = rentals[indices].mean(axis=1)
    samples = {"mobility": rental_draws}
    for domain in sorted(set(DOMS) - {"mobility"}):
        values = series.loc[domain].to_numpy()
        ix = rng.integers(0, len(values), size=(DRAWS, len(values)))
        samples[domain] = values[ix].mean(axis=1)
    return samples


def primary_intervals(scores):
    """Table 1 and Figure 3B use reference minus TS-Foundation seasonal MASE."""
    series = pd.read_csv(scores / "matched_series.csv")
    sensitivity = pd.read_csv(scores / "matched_bike_blocks.csv")
    weights, _ = matched.select(matched.MATCHED)
    tables = []
    for h in (3, 24):
        a, points, _ = matched.main_points(matched.MATCHED, h, weights, True)
        frame = series[series.h == h].set_index(["d", "sid"]).sort_index()
        gaps = frame[PEERS].sub(frame.TSF, axis=0)
        origin, _ = robustness.aligned_support(matched.ARCHIVE, DOMS, h, a["w"])
        ix = np.flatnonzero(a["d"] == "mobility")
        ix = ix[np.argsort(origin[ix])]
        assert np.all(np.diff(origin[ix]) >= h)
        tsf = np.abs(points["TSF"][ix] - a["y"][ix]).mean(axis=1)
        errors = np.column_stack([np.abs(points[k][ix] - a["y"][ix]).mean(axis=1) for k in PEERS])
        draws = paired_draws(h, gaps, (errors - tsf[:, None]) / a["sm"][ix, None])
        low, high = np.quantile(np.mean(list(draws.values()), axis=0), [0.025, 0.975], axis=0)
        delta = gaps.groupby(level=0).mean().mean().to_numpy()
        ref = sensitivity[(sensitivity.h == h) & (sensitivity.block == BLOCK)].iloc[0]
        np.testing.assert_allclose([delta[0], low[0], high[0]],
                                   [ref.macro_diff, ref.macro_low, ref.macro_high], atol=1e-9)
        tables.append(pd.DataFrame(dict(h=h, model=PEERS, block=BLOCK, draws=DRAWS,
                                        delta=delta, low=low, high=high)))
    return pd.concat(tables, ignore_index=True)


def public_table(scores, intervals):
    means = pd.read_csv(scores / "matched_run_mean_macro.csv")
    overall = pd.read_csv(scores / "matched_overall.csv").set_index(["h", "model"])
    index = pd.MultiIndex.from_product([(3, 24), ["TSF", *PEERS]], names=["h", "model"])
    result = overall.loc[index, ["macro"]].rename(columns={"macro": "forecast"})
    result = result.join(means.set_index(["h", "model"])[["mean", "std"]])
    result = result.rename(columns={"mean": "run_mean", "std": "run_sd"})
    result = result.join(intervals.set_index(["h", "model"])[["delta", "low", "high"]])
    for h in (3, 24):
        block = result.loc[h]
        np.testing.assert_allclose(block.loc[PEERS, "delta"],
                                   block.loc[PEERS, "forecast"] - block.loc["TSF", "forecast"], atol=1e-9)
    return result.reset_index().assign(source="public forecasts")


def holdout_intervals(scores):
    """Table S6B uses refits on five domains, with full-precision ties."""
    a, _ = matched.original(24, targets=True)
    rental = a["d"] == "mobility"
    rows = []
    for schedule, kind, prefix in [("main", "lodo", "lodo_v25"), ("short", "legacy_lodo", "lodo_short")]:
        points = {k: np.full(a["y"].shape, np.nan) for k in ("TSF", "Small")}
        for run in RUNS:
            if run.kind != kind:
                continue
            mask = a["d"] == run.exclude_domain
            path = matched.WORK / "inputs/predictions" / run.name / "test_stage1.npz"
            q, origin = matched.aligned(path, ["y_q", "origin"], a["w"][mask])
            if run.exclude_domain == "mobility":
                assert np.all(np.diff(origin) > 0)
            points["TSF" if run.arch == "llama" else "Small"][mask] = q[:, :, 2]
        if schedule == "main":
            matched.simple(a, points, 24)
        errors = pd.DataFrame({k: np.abs(x - a["y"]).mean(axis=1) / a["sm"] for k, x in points.items()})
        assert np.isfinite(errors.to_numpy()).all()
        series = errors.groupby([a["d"], a["sid"]]).mean().rename_axis(["d", "sid"])
        saved = pd.read_csv(scores / f"{prefix}_series.csv").pivot(index=["d", "sid"], columns="method", values="mase")
        assert saved.index.equals(series.index)
        np.testing.assert_allclose(series[["TSF", "Small"]], saved[["TSF_v25_LODO", "Small_v25_LODO"]], atol=1e-9)
        draws = paired_draws(24, series, errors.loc[rental].to_numpy())
        domain = series.groupby(level="d").mean()
        for group, domains in [("six", sorted(DOMS)), ("five", sorted(set(DOMS) - {"mobility"}))]:
            sampled = pd.DataFrame(np.mean([draws[d] for d in domains], axis=0), columns=series.columns)
            mean = domain.loc[domains].mean()
            for name in series.columns.drop("TSF"):
                low, high = np.quantile(sampled[name] - sampled.TSF, [0.025, 0.975])
                pct_low, pct_high = np.quantile(100 * (1 - sampled.TSF / sampled[name]), [0.025, 0.975])
                rows.append(dict(schedule=schedule, group=group, model=name, tsf=mean.TSF,
                                 reference=mean[name], delta=mean[name] - mean.TSF, low=low, high=high,
                                 pct=100 * (1 - mean.TSF / mean[name]), pct_low=pct_low, pct_high=pct_high,
                                 series=int(((series[name] - series.TSF).loc[domains] > 1e-12).sum()),
                                 domains=int(((domain[name] - domain.TSF).loc[domains] > 1e-12).sum())))
    return pd.DataFrame(rows)


def forecast_quartiles(scores):
    """Recover Figure 1B's inner band for the same window as the outer band."""
    examples = json.loads((scores / "examples.json").read_text())
    example, = [e for e in examples if e["domain"] == "mobility"]
    window = example["window"]
    forecasts = []
    for seed in SEEDS:
        path = matched.WORK / f"inputs/predictions/llama_v25_h24_s{seed}/test_stage1.npz"
        with np.load(path, allow_pickle=False) as data:
            index = np.flatnonzero(data["ids"] == window).item()
            forecasts.append(data["y_q"][index])
    q = matched.join(forecasts)
    assert q.shape == (24, 5) and np.all(np.diff(q, axis=1) >= 0)
    for key, index in [("lower", 0), ("median", 2), ("upper", 4)]:
        np.testing.assert_allclose(q[:, index], example[key], rtol=1e-12, atol=1e-12)
    return dict(window=window, q25=q[:, 1].tolist(), q75=q[:, 3].tolist())


def paired_errors(scores):
    """Recover Figure 2B's signed half-horizon errors before the display transform."""
    with zipfile.ZipFile(matched.ARCHIVE / "benchmark_controls_evidence.zip") as archive:
        targets = get_npz_from_zip(archive, "wave2/gift_eval/targets_sealed.npz")
    w, sid, task = (targets[k] for k in ("w", "sid", "task"))
    assert len(w) == len(set(w)) == 1078 and len(set(sid)) == 262 and len(set(task)) == 7
    assert (targets["sm"] > 0).all()
    shared = []
    for seed in SEEDS:
        path = matched.WORK / f"inputs/predictions/llama_v25_h24_s{seed}/gift_stage1.npz"
        with np.load(path, allow_pickle=False) as data:
            shared.append(external.alignment(data, w))
    updated = matched.aligned(matched.MATCHED / "target_512.npz", [f"TSF|{s}" for s in SEEDS], w)
    frame = pd.DataFrame(dict(task=task, series=sid, origin=w))
    ref = pd.read_csv(scores / "matched_external_series.csv").set_index(["task", "sid"])
    for label, model, runs in [("shared", "TSF", shared), ("local", "TSF 512", updated)]:
        error = (matched.join(runs) - targets["y"]) / targets["sm"][:, None]
        assert error.shape == (1078, 24) and np.isfinite(error).all()
        absolute = pd.Series(np.abs(error).mean(axis=1)).groupby([task, sid]).mean()
        np.testing.assert_allclose(absolute.reindex(ref.index), ref[model], rtol=1e-8, atol=2e-9)
        frame[[label + "_early", label + "_late"]] = error.reshape(len(w), 2, 12).mean(axis=2)
    return frame


def check_supplement(work, scores, intervals, holdouts, bands, pairs):
    """Compare the same origins and contrasts as the supplied plotting inputs."""
    checks = work / "journal/checks"
    reference = pd.read_csv(checks / "paired_intervals.csv")
    pd.testing.assert_frame_equal(intervals, reference, rtol=1e-9, atol=1e-10)
    folds = pd.read_csv(checks / "prompt_lodo_intervals.csv")
    keys = ["schedule", "group", "model"]
    test = holdouts.set_index(keys)
    pd.testing.assert_frame_equal(test, folds.set_index(keys).loc[test.index], rtol=1e-9, atol=1e-10)
    reference = json.loads((work / "diagrams/forecast_quartiles.json").read_text())
    assert bands["window"] == reference["window"]
    current, archived = [
        next(e for e in json.loads(path.read_text()) if e["window"] == bands["window"])
        for path in (scores / "examples.json", work / "scores/examples.json")
    ]
    for key in ("history", "truth", "lower", "median", "upper"):
        np.testing.assert_allclose(current[key], archived[key], rtol=1e-12, atol=1e-12)
    for key in ("q25", "q75"):
        np.testing.assert_allclose(bands[key], reference[key], rtol=1e-12, atol=1e-12)
    expected = pd.read_csv(work / "diagrams/paired_errors.csv")
    pd.testing.assert_frame_equal(pairs, expected, rtol=1e-12, atol=1e-12)


def supplement_rows(work, table):
    """Read the two additional comparison summaries supplied with Data S1."""
    checks = work / "journal/checks"
    primary = pd.read_csv(checks / "controlled_primary.csv")
    ci = pd.read_csv(checks / "controlled_intervals.csv")
    ci = ci[ci.group == "six"].set_index(["h", "model"])
    rows = []
    for h in (3, 24):
        tsf = table.loc[(table.h == h) & (table.model == "TSF"), "forecast"].item()
        for model in EXTRA:
            records = primary[(primary.h == h) & (primary.model == model)].set_index("s").six
            fits = records.loc[[str(s) for s in SEEDS]]
            forecast = records.loc["ensemble"]
            comparison = ci.loc[(h, model)]
            assert comparison.replicates == DRAWS
            np.testing.assert_allclose(forecast - tsf, comparison.delta, atol=1e-9)
            rows.append(dict(h=h, model=model, forecast=forecast, run_mean=fits.mean(), run_sd=fits.std(),
                             delta=comparison.delta, low=comparison.low, high=comparison.high,
                             source="Data S1 summaries"))
    return pd.concat([table, pd.DataFrame(rows)], ignore_index=True)


def rebuild(scores, supplement=None):
    out = scores / "paper"
    out.mkdir()
    intervals = primary_intervals(scores)
    intervals.to_csv(out / "paired_intervals.csv", index=False, float_format="%.12g")
    table = public_table(scores, intervals)
    print(f"Rebuilt {table.model.nunique()} predictors in Table 1 with {len(intervals)} paired intervals "
          f"({DRAWS:,} draws, {BLOCK}-origin rental blocks).")
    holdouts = holdout_intervals(scores)
    holdouts.to_csv(out / "lodo_intervals.csv", index=False, float_format="%.12g")
    bands = forecast_quartiles(scores)
    (out / "forecast_quartiles.json").write_text(json.dumps(bands, indent=2) + "\n")
    pairs = paired_errors(scores)
    pairs.to_csv(out / "paired_errors.csv", index=False, float_format="%.15g")
    print(f"Rebuilt the five quantiles in Figure 1B and {len(pairs):,} paired external origins in Figure 2B.")
    if supplement is not None:
        check_supplement(supplement, scores, intervals, holdouts, bands, pairs)
        table = supplement_rows(supplement, table)
        print("Data S1 matched. Added the Chronos-2 (4,000) and compact + text summary rows.")
    table.insert(2, "predictor", table.model.replace(LABELS))
    table["model"] = pd.Categorical(table.model, categories=ORDER, ordered=True)
    table.sort_values(["h", "model"]).to_csv(out / "table_1.csv", index=False, float_format="%.12g")
