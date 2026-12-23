
import csv
import json

import pandas as pd
import pytest

import evaluation.experiments as experiments

from config import SimConfig
from evaluation.exports import export_run
from evaluation.runner import run_simulation
from ml.detector import create_detector


CALIBRATION_PATH = "data/fixtures/m3/calibration.csv"

MODES = ["clean", "attack_only", "static", "adaptive"]

SEEDS = [42, 43, 44, 45, 46]


@pytest.fixture
def config():
    return SimConfig(duration_s=10)


def test_run_experiments_returns_dataframe(config):
    """Every mode should produce one row per seed."""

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
        "mode",
        "seed",
        "runtime_s",
        "pdr_pct",
        "loss_pct",
        "goodput_bps",
        "mean_delay_ms",
        "precision",
        "recall",
        "f1",
    }

    assert required_columns.issubset(result.columns)


def test_run_experiments_multiple_seeds(config):
    """Multiple seeds should generate separate experiment rows."""

    result = experiments.run_experiments(
        configs=[config],
        modes=MODES,
        calibration_path=CALIBRATION_PATH,
        seeds=SEEDS,
    )

    assert len(result) == len(MODES) * len(SEEDS)
    assert set(result["seed"]) == set(SEEDS)


def test_run_experiments_creates_fresh_detector(config, monkeypatch):
    """A fresh detector should be created for every experiment."""

    original_create_detector = experiments.create_detector
    created_detectors = []

    def tracking_detector(mode, cfg, calibration_path):
        detector = original_create_detector(
            mode,
            cfg,
            calibration_path,
        )
        created_detectors.append(detector)
        return detector

    monkeypatch.setattr(
        experiments,
        "create_detector",
        tracking_detector,
    )

    experiments.run_experiments(
        configs=[config],
        modes=["static", "adaptive"],
        calibration_path=CALIBRATION_PATH,
        seeds=SEEDS,
    )

    assert len(created_detectors) == 10

    # Every detector instance must be independent.
    assert len({id(detector) for detector in created_detectors}) == 10


def test_run_experiments_rejects_empty_configs():
    with pytest.raises(ValueError):
        experiments.run_experiments(
            configs=[],
            modes=["clean"],
            calibration_path=CALIBRATION_PATH,
            seeds=SEEDS,
        )


def test_run_experiments_rejects_empty_modes(config):
    with pytest.raises(ValueError):
        experiments.run_experiments(
            configs=[config],
            modes=[],
            calibration_path=CALIBRATION_PATH,
            seeds=SEEDS,
        )


def test_run_experiments_rejects_empty_seeds(config):
    with pytest.raises(ValueError):
        experiments.run_experiments(
            configs=[config],
            modes=["clean"],
            calibration_path=CALIBRATION_PATH,
            seeds=[],
        )


def test_run_experiments_rejects_invalid_mode(config):
    with pytest.raises(ValueError):
        experiments.run_experiments(
            configs=[config],
            modes=["invalid_mode"],
            calibration_path=CALIBRATION_PATH,
            seeds=SEEDS,
        )


def test_run_experiments_rejects_non_integer_seed(config):
    with pytest.raises(ValueError):
        experiments.run_experiments(
            configs=[config],
            modes=["clean"],
            calibration_path=CALIBRATION_PATH,
            seeds=["invalid", 43, 44, 45, 46],
        )


def test_run_experiments_does_not_modify_original_config(config):
    """Experiment seeds must not modify the original configuration."""

    original_seed = config.seed

    experiments.run_experiments(
        configs=[config],
        modes=["clean"],
        calibration_path=CALIBRATION_PATH,
        seeds=[99, 100, 101, 102, 103],
    )

    assert config.seed == original_seed


def test_export_run_creates_unique_directories(config, tmp_path):
    """Two exports must not overwrite one another."""

    detector = create_detector(
        "static",
        config,
        CALIBRATION_PATH,
    )

    result = run_simulation(
        config,
        "static",
        detector,
    )

    first_export = export_run(
        result,
        config,
        "static",
        tmp_path,
    )

    second_export = export_run(
        result,
        config,
        "static",
        tmp_path,
    )

    assert first_export.exists()
    assert second_export.exists()
    assert first_export != second_export


def test_export_run_creates_expected_files(config, tmp_path):
    detector = create_detector(
        "static",
        config,
        CALIBRATION_PATH,
    )

    result = run_simulation(
        config,
        "static",
        detector,
    )

    run_dir = export_run(
        result,
        config,
        "static",
        tmp_path,
    )

    expected_files = {
        "config.json",
        "metrics.json",
        "snapshots.csv",
        "outcomes.csv",
        "observations.csv",
        "detections.csv",
        "feedback.csv",
        "summary.csv",
    }

    actual_files = {
        file.name
        for file in run_dir.iterdir()
    }

    assert expected_files.issubset(actual_files)


def test_export_run_configuration_json(config, tmp_path):
    detector = create_detector(
        "static",
        config,
        CALIBRATION_PATH,
    )

    result = run_simulation(
        config,
        "static",
        detector,
    )

    run_dir = export_run(
        result,
        config,
        "static",
        tmp_path,
    )

    data = json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8")
    )

    assert data["mode"] == "static"
    assert data["config"]["duration_s"] == config.duration_s


def test_export_run_metrics_json(config, tmp_path):
    detector = create_detector(
        "static",
        config,
        CALIBRATION_PATH,
    )

    result = run_simulation(
        config,
        "static",
        detector,
    )

    run_dir = export_run(
        result,
        config,
        "static",
        tmp_path,
    )

    metrics = json.loads(
        (run_dir / "metrics.json").read_text(encoding="utf-8")
    )

    assert "runtime_s" in metrics
    assert "pdr_pct" in metrics
    assert "loss_pct" in metrics
    assert "f1" in metrics


def test_export_run_csv_files_have_headers(config, tmp_path):
    detector = create_detector(
        "static",
        config,
        CALIBRATION_PATH,
    )

    result = run_simulation(
        config,
        "static",
        detector,
    )

    run_dir = export_run(
        result,
        config,
        "static",
        tmp_path,
    )

    csv_files = [
        "snapshots.csv",
        "outcomes.csv",
        "observations.csv",
        "detections.csv",
        "feedback.csv",
        "summary.csv",
    ]

    for filename in csv_files:
        with (run_dir / filename).open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            reader = csv.reader(file)
            header = next(reader, None)

        assert header is not None, f"{filename} has no header"
        assert len(header) > 0


def test_export_run_rejects_invalid_mode(config, tmp_path):
    detector = create_detector(
        "static",
        config,
        CALIBRATION_PATH,
    )

    result = run_simulation(
        config,
        "static",
        detector,
    )

    with pytest.raises(ValueError):
        export_run(
            result,
            config,
            "invalid_mode",
            tmp_path,
        )

