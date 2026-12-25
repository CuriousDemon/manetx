from dataclasses import replace
from pathlib import Path

from config import SimConfig
from evaluation.runner import run_simulation
from ml.detector import create_detector

CALIBRATION = (
    Path(__file__).resolve().parents[1]
    / "data/fixtures/m3/calibration.csv"
)


def test_different_seeds_produce_different_snapshots():
    config_a = SimConfig(
        num_nodes=25,
        area_m=100.0,
        range_m=45.0,
        duration_s=30,
        packets_per_tick=20,
        min_relay_attempts=1,
        normal_loss=0.0,
        seed=42,
    )
    config_b = replace(config_a, seed=43)

    detector_a = create_detector("adaptive", config_a, CALIBRATION)
    detector_b = create_detector("adaptive", config_b, CALIBRATION)

    result_a = run_simulation(config_a, "adaptive", detector_a)
    result_b = run_simulation(config_b, "adaptive", detector_b)

    assert result_a.snapshots != result_b.snapshots