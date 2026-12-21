"""Test both the current and the historical, separately labelled score checks."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def replay(*args):
    result = subprocess.run([sys.executable, "-I", "-B", "scripts/verify_reproducibility.py", *args],
                            cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture(scope="module")
def recomputed(tmp_path_factory):
    dst = tmp_path_factory.mktemp("scores") / "recomputed"
    out = replay("--out", str(dst))
    assert "Primary forecast ensembles" in out
    assert "PASS." in out
    return dst


def test_primary_evidence(recomputed):
    for table in ["matched_overall", "matched_ranks", "paired_ablation", "matched_external_tasks",
                  "replay_units", "matched_language_epochs"]:
        assert (recomputed / (table + ".csv")).is_file()


def test_holdout_training_scope(recomputed):
    # The two five-domain fits, fixed rules and pooled references have different
    # access to the target domain, even when they share the same test origins.
    scope = {
        "target excluded": {"TSF_v25_LODO", "Small_v25_LODO"},
        "context only": {"persistence", "seasonal"},
        "pooled all domains": {"Chronos-2", "Moirai-2", "TimesFM-2.5", "PatchTST", "DLinear"},
    }
    expected = {(method, label) for label, methods in scope.items() for method in methods}
    for schedule in ("lodo_v25", "lodo_short"):
        for level in ("", "_series", "_by_unit"):
            table = recomputed / f"{schedule}{level}.csv"
            with table.open(newline="") as stream:
                assert {(r["method"], r["training"]) for r in csv.DictReader(stream)} == expected, table


def test_table_1_forecasts_and_paired_intervals(recomputed):
    with (recomputed / "paper/table_1.csv").open(newline="") as stream:
        rows = {(int(r["h"]), r["model"]): r for r in csv.DictReader(stream)}
    assert len(rows) == 28  # TSF and 13 public references, at both horizons
    for h, score, mean in [(3, "0.5158", "0.5213"), (24, "0.8030", "0.8109")]:
        row = rows[h, "TSF"]
        assert f'{float(row["forecast"]):.4f}' == score
        assert f'{float(row["run_mean"]):.4f}' == mean
        assert not any(row[k] for k in ("delta", "low", "high"))
        assert not rows[h, "Seasonal"]["run_sd"]
    for key, expected in [((3, "Chronos-2"), ["0.0395", "0.0293", "0.0498"]),
                          ((24, "Small"), ["0.0281", "0.0180", "0.0384"])]:
        assert [f"{float(rows[key][k]):.4f}" for k in ("delta", "low", "high")] == expected


def test_paired_holdout_intervals(recomputed):
    # Table S6B uses the same circular block design as Table 1.
    with (recomputed / "paper/lodo_intervals.csv").open(newline="") as stream:
        rows = {(r["schedule"], r["group"], r["model"]): r for r in csv.DictReader(stream)}
    main = rows["main", "six", "Small"]
    assert [f"{float(main[k]):.4f}" for k in ("tsf", "reference", "low", "high")] == [
        "1.0398", "1.2411", "0.1593", "0.2447"]
    assert (main["series"], main["domains"]) == ("30", "5")
    assert rows["short", "five", "Small"]["series"] == "31"
    assert {model for _, _, model in rows} == {"Small", "Persistence", "Seasonal"}


def test_figure_records(recomputed):
    paper = recomputed / "paper"
    bands = json.loads((paper / "forecast_quartiles.json").read_text())
    examples = json.loads((recomputed / "examples.json").read_text())
    example, = [r for r in examples if r["window"] == bands["window"]]
    assert len(bands["q25"]) == len(bands["q75"]) == 24
    for lo, inner_lo, median, inner_hi, hi in zip(example["lower"], bands["q25"], example["median"],
                                                 bands["q75"], example["upper"], strict=True):
        assert lo <= inner_lo <= median <= inner_hi <= hi

    with (paper / "paired_errors.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == len({r["origin"] for r in pairs}) == 1078
    assert len({r["series"] for r in pairs}) == 262
    assert len({r["task"] for r in pairs}) == 7
    # Signed averages in Data S1, before the display transform.
    row, = [r for r in pairs if r["origin"] == "b421cfff00210d9eb35b53b7"]
    columns = ["shared_early", "shared_late", "local_early", "local_late"]
    assert [float(row[k]) for k in columns] == pytest.approx([0.58313109, -1.52470923, 0.17030822, -1.60580123])


def test_wrong_supplement_stops_before_scoring(tmp_path):
    wrong = tmp_path / "Data_S1.zip"
    wrong.write_bytes(b"unrecognized release")
    dst = tmp_path / "run"
    result = subprocess.run([sys.executable, "-I", "-B", "scripts/verify_reproducibility.py",
                             "--out", str(dst), "--data-s1", str(wrong), "--plot"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 2 and "Data S1 checksum mismatch" in result.stderr
    assert not dst.exists()


@pytest.mark.skipif(not os.getenv("TSF_DATA_S1"), reason="Set TSF_DATA_S1 to the article ZIP to verify the plots")
def test_supplement_and_article_figures(tmp_path):
    dst = tmp_path / "article"
    replay("--data-s1", os.environ["TSF_DATA_S1"], "--out", str(dst), "--plot")
    with (dst / "paper/table_1.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 32
    extra = {(r["h"], r["predictor"]): f'{float(r["forecast"]):.4f}'
             for r in rows if r["source"] == "Data S1 summaries"}
    assert extra == {("3", "Compact + text"): "0.5233", ("24", "Compact + text"): "0.8153",
                     ("3", "Chronos-2 (4,000)"): "0.5381", ("24", "Chronos-2 (4,000)"): "0.8338"}
    figures = dst / "paper/figures"
    assert {p.stem for p in figures.glob("*.pdf")} == {
        "fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "figS1", "figS2", "figS3"}
    assert (figures / "Values/figS2ab_lead_profiles.csv").is_file()


def test_historical_package():
    assert "Verified 12/12 checks" in replay("--legacy")
