
from dataclasses import replace

import pytest

from config import SimConfig
from common.schemas import (
    Detection,
    Feedback,
    Observation,
    StepResult,
)

import evaluation.runner as runner


class FakeSimulator:
    instances = []

    def __init__(self, cfg):
        self.cfg = cfg
        self.time_s = 0
        self.risks_seen = []
        FakeSimulator.instances.append(self)

    def step(self, attack_policy, risks):
        self.risks_seen.append(dict(risks))
        self.time_s += self.cfg.tick_s

        return StepResult(
            time_s=self.time_s,
            nodes=(),
            edges=(),
            events=(),
            outcomes=(),
        )


class FakeController:
    def __init__(self, cfg):
        self.cfg = cfg

    def should_forward(self, node_id, packet, time_s):
        return True


class FakeMonitor:
    def __init__(self, cfg):
        self.cfg = cfg

    def ingest(self, step):
        pass

    def close_window(self, end_s):
        if end_s == 5:
            return [
                Observation(
                    node_id=1,
                    window_end_s=5,
                    features={
                        "relay_attempts": 5.0,
                        "forwarding_ratio": 0.9,
                        "drop_ratio": 0.1,
                        "neighbor_count": 3.0,
                        "neighbor_churn": 0.0,
                        "link_failure_rate": 0.0,
                        "average_delay_ms": 5.0,
                        "node_speed_mps": 2.0,
                    },
                )
            ]

        return []

    def relay_attempts(self, node_id, end_s):
        return ()


class FakeDetector:
    def __init__(self):
        self.learned = []
        self.retrain_calls = []
        self.predicted = []
        self.events = []

    def predict(self, obs):
        self.predicted.append(obs)

        return Detection(
            node_id=obs.node_id,
            window_end_s=obs.window_end_s,
            prediction=1,
            risk=0.9,
            status="high_risk",
        )

    def learn(self, obs, feedback):
        self.learned.append((obs, feedback))
        self.events.append(("learn", feedback.available_s))

    def retrain_if_due(self, time_s):
        self.retrain_calls.append(time_s)
        self.events.append(("retrain", time_s))
        return False


def prepare_runner(monkeypatch):
    # Clear previous test instances.
    FakeSimulator.instances.clear()

    monkeypatch.setattr(runner, "Simulator", FakeSimulator)
    monkeypatch.setattr(runner, "AttackController", FakeController)
    monkeypatch.setattr(runner, "BehaviorMonitor", FakeMonitor)

    # Feedback becomes available after the configured label delay.
    monkeypatch.setattr(
        runner,
        "make_feedback",
        lambda obs, attempts, controller, cfg: Feedback(
            node_id=obs.node_id,
            window_end_s=obs.window_end_s,
            available_s=obs.window_end_s + cfg.label_delay_s,
            label=1,
        ),
    )

    return FakeSimulator


# TEST 1: Delayed feedback processing and retraining order
def test_runner_processes_delayed_feedback(monkeypatch):
    prepare_runner(monkeypatch)

    cfg = replace(SimConfig(), duration_s=20)
    detector = FakeDetector()

    result = runner.run_simulation(cfg, "adaptive", detector)

    assert len(result.snapshots) == 20
    assert len(result.observations) == 1
    assert len(result.detections) == 1
    assert len(result.feedback) == 1

    # Observation ends at 5s; default label delay is 10s.
    # Therefore feedback must become available at 15s.
    feedback = result.feedback[0]
    assert feedback.window_end_s == 5
    assert feedback.available_s == 15

    # Learning must happen exactly once.
    assert len(detector.learned) == 1
    assert detector.learned[0][1].available_s == 15

    # No learning occurs before 15 seconds.
    learn_events = [
        event for event in detector.events
        if event[0] == "learn"
    ]
    assert learn_events == [("learn", 15)]

    # Retraining is checked at every tick.
    assert detector.retrain_calls == list(range(1, 21))

    # Learning must occur after the 14s retraining check
    # and before the 15s retraining check.
    learn_index = detector.events.index(("learn", 15))
    retrain_14_index = detector.events.index(("retrain", 14))
    retrain_15_index = detector.events.index(("retrain", 15))

    assert retrain_14_index < learn_index < retrain_15_index


# TEST 2: Risk is sent to the next tick
def test_runner_sends_detection_risk_to_next_tick(monkeypatch):
    prepare_runner(monkeypatch)

    cfg = replace(SimConfig(), duration_s=10)
    detector = FakeDetector()

    runner.run_simulation(cfg, "adaptive", detector)

    simulator = FakeSimulator.instances[0]

    # Risk is not available before the first observation.
    assert simulator.risks_seen[4] == {}

    # Risk from observation at t=5 is used at t=6.
    assert simulator.risks_seen[5] == {1: 0.9}


# TEST 3: Risk TTL expiration
def test_runner_expires_old_risk(monkeypatch):
    prepare_runner(monkeypatch)

    cfg = replace(
        SimConfig(),
        duration_s=21,
        risk_ttl_s=15,
    )
    detector = FakeDetector()

    runner.run_simulation(cfg, "adaptive", detector)

    simulator = FakeSimulator.instances[0]

    # Risk is available at the start of tick 20.
    assert simulator.risks_seen[19] == {1: 0.9}

    # Risk expires when its age reaches 15 seconds.
    assert simulator.risks_seen[20] == {}


# TEST 4: Clean mode disables attacks
def test_clean_mode_disables_attacks(monkeypatch):
    prepare_runner(monkeypatch)

    cfg = SimConfig(duration_s=5, attack="on_off")

    result = runner.run_simulation(cfg, "clean", None)

    # Clean mode must use attack="none".
    assert FakeSimulator.instances[0].cfg.attack == "none"

    # Original configuration must remain unchanged.
    assert cfg.attack == "on_off"

    assert len(result.snapshots) == 5
    assert result.detections == ()


# TEST 5: Attack-only mode has no detector
def test_attack_only_mode_has_no_detector(monkeypatch):
    prepare_runner(monkeypatch)

    cfg = SimConfig(duration_s=5)

    result = runner.run_simulation(cfg, "attack_only", None)

    assert FakeSimulator.instances[0].cfg.attack == cfg.attack
    assert result.detections == ()


# TEST 6: Static mode accepts a detector
def test_static_mode_accepts_detector(monkeypatch):
    prepare_runner(monkeypatch)

    cfg = SimConfig(duration_s=5)
    detector = FakeDetector()

    result = runner.run_simulation(cfg, "static", detector)

    assert len(result.detections) == 1
    assert len(detector.predicted) == 1


# TEST 7: Invalid mode is rejected
def test_invalid_mode_is_rejected():
    cfg = SimConfig()

    with pytest.raises(ValueError):
        runner.run_simulation(cfg, "invalid", None)


# TEST 8: Invalid feature-window divisibility is rejected
def test_invalid_feature_window_divisibility_is_rejected(monkeypatch):
    prepare_runner(monkeypatch)

    cfg = replace(
        SimConfig(),
        tick_s=2,
        feature_window_s=5,
    )

    with pytest.raises(ValueError, match="divisible"):
        runner.run_simulation(cfg, "adaptive", FakeDetector())

    # Validation must happen before simulation starts.
    assert FakeSimulator.instances == []
