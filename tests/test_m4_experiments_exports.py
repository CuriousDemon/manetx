
import csv
import json
from types import SimpleNamespace

import pandas as pd
import plotly.graph_objects as go
import pytest

import evaluation.experiments as experiments

from config import SimConfig
from dashboard.charts import plot_comparison
from evaluation.exports import (
    SUMMARY_METRICS,
    export_experiments,
    export_run,
)
from evaluation.runner import run_simulation
from ml.detector import create_detector


CALIBRATION_PATH = "data/experiments/m3/calibration.csv"

MODES = ["clean", "attack_only", "static", "adaptive"]

SEEDS = [42, 43, 44, 45, 46]


@pytest.fixture
def config():
    return SimConfig(duration_s=10)


def test_run_experiments_returns_dataframe(config):
    result = experiments.run_experiments(
        configs=[config],
        modes=MODES,
        calibration_path=CALIBRATION_PATH,
        seeds=SEEDS,
    )

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 20
    assert set(result["mode"]) == set(MODES)
    assert set(result["seed"]) == set(SEEDS)

    required_columns = {
        "mode", "seed", "runtime_s", "pdr_pct",
        "loss_pct", "goodput_bps", "mean_delay_ms",
        "precision", "recall", "f1",
    }

    assert required_columns.issubset(result.columns)


def test_run_experiments_multiple_seeds(config):
    result = experiments.run_experiments(
        configs=[config],
        modes=MODES,
        calibration_path=CALIBRATION_PATH,
        seeds=SEEDS,
    )

    assert len(result) == len(MODES) * len(SEEDS)
    assert set(result["seed"]) == set(SEEDS)


def test_run_experiments_creates_fresh_detector(config, monkeypatch):
    original_create_detector = experiments.create_detector
    created_detectors = []

    def tracking_detector(mode, cfg, calibration_path):
        detector = original_create_detector(
            mode, cfg, calibration_path
        )
        created_detectors.append(detector)
        return detector

    monkeypatch.setattr(
        experiments, "create_detector", tracking_detector
    )

    experiments.run_experiments(
        configs=[config],
        modes=["static", "adaptive"],
        calibration_path=CALIBRATION_PATH,
        seeds=SEEDS,
    )

    assert len(created_detectors) == 10
    assert len({id(detector) for detector in created_detectors}) == 10


def test_run_experiments_rejects_empty_configs():
    with pytest.raises(ValueError):
        experiments.run_experiments(
            configs=[], modes=["clean"],
            calibration_path=CALIBRATION_PATH, seeds=SEEDS,
        )


def test_run_experiments_rejects_empty_modes(config):
    with pytest.raises(ValueError):
        experiments.run_experiments(
            configs=[config], modes=[],
            calibration_path=CALIBRATION_PATH, seeds=SEEDS,
        )


def test_run_experiments_rejects_empty_seeds(config):
    with pytest.raises(ValueError):
        experiments.run_experiments(
            configs=[config], modes=["clean"],
            calibration_path=CALIBRATION_PATH, seeds=[],
        )


def test_run_experiments_rejects_invalid_mode(config):
    with pytest.raises(ValueError):
        experiments.run_experiments(
            configs=[config], modes=["invalid_mode"],
            calibration_path=CALIBRATION_PATH, seeds=SEEDS,
        )


def test_run_experiments_rejects_non_integer_seed(config):
    with pytest.raises(ValueError):
        experiments.run_experiments(
            configs=[config], modes=["clean"],
            calibration_path=CALIBRATION_PATH,
            seeds=["invalid", 43, 44, 45, 46],
        )


def test_run_experiments_does_not_modify_original_config(config):
    original_seed = config.seed
    original_attack = config.attack

    experiments.run_experiments(
        configs=[config],
        modes=["clean"],
        calibration_path=CALIBRATION_PATH,
        seeds=[99, 100, 101, 102, 103],
    )

    assert config.seed == original_seed
    assert config.attack == original_attack


# ---------------------------------------------------------
# MEMBER 3 REVIEW: ATTACK CONFIGURATION REGRESSION TESTS
# ---------------------------------------------------------

def test_build_comparison_config_restores_default_attack():
    clean_config = SimConfig(duration_s=10, attack="none")

    comparison_config = experiments.build_comparison_config(
        clean_config
    )

    assert comparison_config.attack == SimConfig().attack
    assert comparison_config.attack != "none"
    assert clean_config.attack == "none"


def test_build_comparison_config_preserves_selected_attack(config):
    comparison_config = experiments.build_comparison_config(config)

    assert comparison_config.attack == config.attack
    assert comparison_config is not config


def test_run_experiments_uses_and_records_effective_config(
    config, monkeypatch
):
    captured_detector_configs = []
    captured_simulation_configs = []

    def fake_create_detector(mode, cfg, calibration_path):
        captured_detector_configs.append((mode, cfg.attack))
        return SimpleNamespace(
            retrain_times=[],
            retrain_rows=[],
        )

    def fake_run_simulation(cfg, mode, detector):
        captured_simulation_configs.append((mode, cfg.attack))
        return SimpleNamespace(
            snapshots=[],
            observations=[],
            detections=[],
            feedback=[],
            runtime_s=0.1,
        )

    def fake_network_metrics(outcomes, duration_s):
        return {
            "pdr_pct": 95.0,
            "loss_pct": 5.0,
            "goodput_bps": 1000.0,
            "mean_delay_ms": 10.0,
        }

    def fake_detection_metrics(detections, feedback):
        return {
            "precision": 0.9,
            "recall": 0.8,
            "f1": 0.85,
            "fp": 2,
            "fpr": 0.1,
            "prediction_coverage": 0.95,
        }

    monkeypatch.setattr(
        experiments, "create_detector", fake_create_detector
    )
    monkeypatch.setattr(
        experiments, "run_simulation", fake_run_simulation
    )
    monkeypatch.setattr(
        experiments, "network_metrics", fake_network_metrics
    )
    monkeypatch.setattr(
        experiments, "detection_metrics", fake_detection_metrics
    )

    result = experiments.run_experiments(
        configs=[config],
        modes=MODES,
        calibration_path=CALIBRATION_PATH,
        seeds=SEEDS,
    )

    assert len(result) == 20

    for mode in MODES:
        mode_rows = result[result["mode"] == mode]
        expected_attack = "none" if mode == "clean" else config.attack

        assert set(mode_rows["attack"]) == {expected_attack}

        for config_json in mode_rows["config_json"]:
            saved_config = json.loads(config_json)
            assert saved_config["attack"] == expected_attack

    assert captured_detector_configs == captured_simulation_configs

    for mode, attack in captured_simulation_configs:
        expected_attack = "none" if mode == "clean" else config.attack
        assert attack == expected_attack


# ---------------------------------------------------------
# SINGLE-RUN EXPORT TESTS
# ---------------------------------------------------------

def test_export_run_creates_unique_directories(config, tmp_path):
    detector = create_detector("static", config, CALIBRATION_PATH)
    result = run_simulation(config, "static", detector)

    first_export = export_run(result, config, "static", tmp_path)
    second_export = export_run(result, config, "static", tmp_path)

    assert first_export.exists()
    assert second_export.exists()
    assert first_export != second_export


def test_export_run_creates_expected_files(config, tmp_path):
    detector = create_detector("static", config, CALIBRATION_PATH)
    result = run_simulation(config, "static", detector)

    run_dir = export_run(result, config, "static", tmp_path)

    expected_files = {
        "config.json", "metrics.json", "snapshots.csv",
        "outcomes.csv", "observations.csv",
        "detections.csv", "feedback.csv", "summary.csv",
    }

    actual_files = {file.name for file in run_dir.iterdir()}

    assert expected_files.issubset(actual_files)


def test_export_run_configuration_json(config, tmp_path):
    detector = create_detector("static", config, CALIBRATION_PATH)
    result = run_simulation(config, "static", detector)

    run_dir = export_run(result, config, "static", tmp_path)

    data = json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8")
    )

    assert data["mode"] == "static"
    assert data["config"]["duration_s"] == config.duration_s


def test_export_run_metrics_json(config, tmp_path):
    detector = create_detector("static", config, CALIBRATION_PATH)
    result = run_simulation(config, "static", detector)

    run_dir = export_run(result, config, "static", tmp_path)

    metrics = json.loads(
        (run_dir / "metrics.json").read_text(encoding="utf-8")
    )

    assert "runtime_s" in metrics
    assert "pdr_pct" in metrics
    assert "loss_pct" in metrics
    assert "f1" in metrics


def test_export_run_csv_files_have_headers(config, tmp_path):
    detector = create_detector("static", config, CALIBRATION_PATH)
    result = run_simulation(config, "static", detector)

    run_dir = export_run(result, config, "static", tmp_path)

    csv_files = [
        "snapshots.csv", "outcomes.csv", "observations.csv",
        "detections.csv", "feedback.csv", "summary.csv",
    ]

    for filename in csv_files:
        with (run_dir / filename).open(
            "r", newline="", encoding="utf-8"
        ) as file:
            reader = csv.reader(file)
            header = next(reader, None)

        assert header is not None, f"{filename} has no header"
        assert len(header) > 0


def test_export_run_rejects_invalid_mode(config, tmp_path):
    detector = create_detector("static", config, CALIBRATION_PATH)
    result = run_simulation(config, "static", detector)

    with pytest.raises(ValueError):
        export_run(result, config, "invalid_mode", tmp_path)


# ---------------------------------------------------------
# MEMBER 3 REVIEW: EXPERIMENT SUMMARY EXPORT TESTS
# ---------------------------------------------------------

def make_experiment_dataframe():
    rows = []

    sample_values = [
        ("static", 42, 2),
        ("static", 43, 4),
        ("adaptive", 42, 3),
        ("adaptive", 43, 5),
    ]

    for mode, seed, fp_value in sample_values:
        rows.append({
            "run_id": f"{mode}_seed{seed}",
            "config_index": 0,
            "mode": mode,
            "seed": seed,
            "pdr_pct": 90.0,
            "loss_pct": 10.0,
            "goodput_bps": 1000.0,
            "mean_delay_ms": 20.0,
            "precision": 0.9,
            "recall": 0.8,
            "f1": 0.85,
            "fp": fp_value,
            "fpr": 0.1,
            "prediction_coverage": 0.95,
            "runtime_s": 0.5,
            "retrain_count": 1,
            "retrain_times": [1.0],
            "retrain_sample_counts": [100],
        })

    return pd.DataFrame(rows)


def test_export_experiments_creates_expected_files(tmp_path):
    metrics_df = make_experiment_dataframe()
    run_dir = export_experiments(metrics_df, tmp_path)

    expected_files = {
        "experiments.csv", "summary.csv",
        "summary.json", "retraining.csv",
    }

    actual_files = {file.name for file in run_dir.iterdir()}

    assert expected_files.issubset(actual_files)


def test_export_experiments_includes_fp_summary(tmp_path):
    metrics_df = make_experiment_dataframe()

    assert "fp" in SUMMARY_METRICS

    run_dir = export_experiments(metrics_df, tmp_path)
    summary = pd.read_csv(run_dir / "summary.csv")

    required_columns = {"fp_mean", "fp_std", "fp_count"}
    assert required_columns.issubset(summary.columns)

    static_row = summary[summary["mode"] == "static"].iloc[0]

    assert static_row["fp_mean"] == pytest.approx(3.0)
    assert static_row["fp_std"] == pytest.approx(2 ** 0.5)
    assert static_row["fp_count"] == 2


def test_export_experiments_fp_summary_in_json(tmp_path):
    metrics_df = make_experiment_dataframe()
    run_dir = export_experiments(metrics_df, tmp_path)

    summary = json.loads(
        (run_dir / "summary.json").read_text(encoding="utf-8")
    )

    static_row = next(
        item for item in summary if item["mode"] == "static"
    )

    assert static_row["fp_mean"] == pytest.approx(3.0)
    assert static_row["fp_count"] == 2


def test_export_experiments_rejects_empty_dataframe(tmp_path):
    with pytest.raises(ValueError):
        export_experiments(pd.DataFrame(), tmp_path)


# ---------------------------------------------------------
# MEMBER 3 REVIEW: COMPARISON CHART TESTS
# ---------------------------------------------------------

def test_plot_comparison_returns_plotly_figure():
    metrics_df = make_experiment_dataframe()
    fig = plot_comparison(metrics_df)

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 10
    assert fig.layout.title.text == "ManetX Performance Comparison"


def test_plot_comparison_summarizes_multiple_seeds():
    metrics_df = make_experiment_dataframe()
    fig = plot_comparison(metrics_df)

    pdr_trace = next(
        trace for trace in fig.data
        if trace.name == "Packet Delivery Ratio"
    )

    fp_trace = next(
        trace for trace in fig.data
        if trace.name == "False Positives"
    )

    # Grouping is alphabetical: adaptive first, static second.
    assert list(pdr_trace.y) == pytest.approx([90.0, 90.0])
    assert list(fp_trace.y) == pytest.approx([4.0, 3.0])

    assert list(fp_trace.error_y.array) == pytest.approx(
        [2 ** 0.5, 2 ** 0.5]
    )


def test_plot_comparison_handles_empty_dataframe():
    fig = plot_comparison(pd.DataFrame())

    assert isinstance(fig, go.Figure)
    assert any(
        annotation.text == "No performance data available"
        for annotation in fig.layout.annotations
    )


def test_plot_comparison_rejects_unsupported_dataframe():
    with pytest.raises(ValueError):
        plot_comparison(
            pd.DataFrame({
                "mode": ["static"],
                "seed": [42],
                "unknown_metric": [1],
            })
        )


def test_plot_comparison_rejects_non_dataframe():
    with pytest.raises(TypeError):
        plot_comparison([{"pdr_pct": 90}])
