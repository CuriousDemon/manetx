from dataclasses import replace
from pathlib import Path

from common.schemas import Detection
from config import SimConfig
from evaluation.runner import run_simulation
from ml.detector import create_detector
from tests.test_m4_runner import FakeDetector, prepare_runner

CALIBRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "data/fixtures/m3/calibration.csv"
)


def test_adaptive_retraining_in_real_simulation():
    cfg = replace(
        SimConfig(),
        duration_s=120,
        seed=42,
    )

    detector = create_detector(
        "adaptive", cfg, CALIBRATION_PATH
    )

    initial_model = detector.model

    result = run_simulation(
        cfg, "adaptive", detector
    )

    assert len(result.observations) > 0
    assert len(result.detections) == len(result.observations)

    assert len(detector.retrain_times) > 0
    assert detector.model is not initial_model

    assert len(detector.retrain_times) == len(
        detector.retrain_rows
    )

    assert len(detector.retrain_times) == len(
        set(detector.retrain_times)
    )

    for time_s, rows in zip(
        detector.retrain_times,
        detector.retrain_rows,
        strict=True,
    ):
        assert 0 < time_s <= cfg.duration_s
        assert time_s % cfg.retrain_interval_s == 0
        assert rows >= cfg.min_training_rows

        # New code starts here
        eligible = [
            feedback
            for feedback in result.feedback
            if (
                time_s - cfg.training_window_s
                < feedback.window_end_s <= time_s
                and feedback.available_s <= time_s
            )
        ]

        assert len(eligible) == rows
        assert {feedback.label for feedback in eligible} == {0, 1}


def test_unknown_risk_not_sent_to_routing(monkeypatch):
    simulator_class = prepare_runner(monkeypatch)

    class UnknownDetector(FakeDetector):
        def predict(self, obs):
            return Detection(
                node_id=obs.node_id,
                window_end_s=obs.window_end_s,
                prediction=None,
                risk=None,
                status="unknown",
            )

    cfg = replace(SimConfig(), duration_s=20)
    detector = UnknownDetector()

    result = run_simulation(cfg, "adaptive", detector)

    assert len(result.detections) == 1
    assert result.detections[0].risk is None
    assert result.detections[0].status == "unknown"

    simulator = simulator_class.instances[0]

    assert len(simulator.risks_seen) > 5
    assert all(risks == {} for risks in simulator.risks_seen)


def test_routing_uses_predicted_risk_not_ground_truth(monkeypatch):
    simulator_class = prepare_runner(monkeypatch)

    class LowRiskDetector(FakeDetector):
        def predict(self, obs):
            return Detection(
                node_id=obs.node_id,
                window_end_s=obs.window_end_s,
                prediction=0,
                risk=0.1,
                status="normal",
            )

    cfg = replace(SimConfig(), duration_s=20)
    detector = LowRiskDetector()

    result = run_simulation(cfg, "adaptive", detector)

    assert len(result.feedback) == 1
    assert result.feedback[0].label == 1

    assert len(result.detections) == 1
    assert result.detections[0].prediction == 0
    assert result.detections[0].risk == 0.1

    simulator = simulator_class.instances[0]

    assert simulator.risks_seen[4] == {}

    for risks in simulator.risks_seen[5:]:
        assert risks == {1: 0.1}