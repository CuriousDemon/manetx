"""End-to-end integration tests for M2 security and monitoring with real ManetX events."""

from collections import defaultdict
import csv
from dataclasses import replace
import math
from pathlib import Path

import pytest

from common.schemas import Detection, FEATURE_KEYS
from config import SimConfig
from evaluation.runner import run_simulation
from ml.detector import create_detector
from ml.preprocessing import feature_vector
from security.attacks import AttackController
from security.behavior_monitor import BehaviorMonitor
from security.dataset_generator import DATASET_COLUMNS, export_dataset, make_feedback
from simulation.simulator import Simulator

CALIBRATION_CSV = Path("data/fixtures/m3/calibration.csv")


class SpyDetector:
    """Checks ML feature compatibility, call ordering, and zero future leakage."""

    def __init__(self, expected_delay_s: int) -> None:
        self.expected_delay_s = expected_delay_s
        self.predicted_keys: set[tuple[int, int]] = set()
        self.learned_keys: set[tuple[int, int]] = set()
        self.tick_batch: list[tuple[int, int, int]] = []
        self.retrain_ticks: list[int] = []

    def predict(self, obs) -> Detection:
        assert tuple(obs.features.keys()) == FEATURE_KEYS
        vec = feature_vector(obs)
        assert len(vec) == len(FEATURE_KEYS)
        assert all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            for v in vec
        )

        key = (obs.node_id, obs.window_end_s)
        assert key not in self.learned_keys, f"Learned before predicting {key}"
        self.predicted_keys.add(key)
        return Detection(
            node_id=obs.node_id,
            window_end_s=obs.window_end_s,
            prediction=0,
            risk=0.1,
            status="normal",
        )

    def learn(self, obs, feedback) -> None:
        key = (obs.node_id, obs.window_end_s)
        assert (feedback.node_id, feedback.window_end_s) == key
        assert type(feedback.label) is int and feedback.label in (0, 1)
        assert feedback.available_s == obs.window_end_s + self.expected_delay_s
        assert key in self.predicted_keys, f"Learned before predicting {key}"
        assert key not in self.learned_keys, f"Duplicate learn() for {key}"

        self.learned_keys.add(key)
        self.tick_batch.append(
            (feedback.available_s, feedback.window_end_s, feedback.node_id)
        )

    def retrain_if_due(self, time_s: int) -> bool:
        assert time_s not in self.retrain_ticks, f"Duplicate retrain at t={time_s}"
        for available_s, window_end_s, node_id in self.tick_batch:
            assert available_s <= time_s, (
                f"Future label leaked at t={time_s}: node={node_id} avail={available_s}"
            )
            assert window_end_s < time_s, (
                f"Unclosed window leaked at t={time_s}: node={node_id} end={window_end_s}"
            )
        assert self.tick_batch == sorted(self.tick_batch), (
            f"Feedback not sorted by (available_s, window_end_s, node_id) at t={time_s}"
        )
        self.tick_batch.clear()
        self.retrain_ticks.append(time_s)
        return False


def test_real_events_blackhole_relay_ingestion_features_and_csv(tmp_path) -> None:
    cfg = replace(SimConfig(), attack="blackhole", normal_loss=0.0, duration_s=40, seed=42)
    sim = Simulator(cfg)
    controller = AttackController(cfg)
    monitor = BehaviorMonitor(cfg)

    observations = []
    feedbacks = []
    saw_active_drop = False
    saw_benign_forward = False

    win_relays = defaultdict(list)
    win_samples = defaultdict(list)

    for tick_end in range(1, cfg.duration_s + 1):
        step = sim.step(attack_policy=controller.should_forward, risks={})
        assert step.time_s == tick_end
        for u, v in step.edges:
            assert u < v

        for node in step.nodes:
            win_samples[node.node_id].append(node)

        for ev in step.events:
            assert ev.time_s == tick_end - cfg.tick_s
            if ev.is_relay:
                win_relays[ev.from_node].append(ev)

            if not ev.link_available:
                continue

            if not ev.is_relay:
                assert ev.forwarded is True, "Attack policy must not drop non-relay hops"
            elif controller.is_active(ev.from_node, ev.time_s):
                assert ev.forwarded is False, "Active blackhole relay must drop"
                saw_active_drop = True
            else:
                assert ev.forwarded is True, "Benign relay with zero normal_loss must forward"
                saw_benign_forward = True

        monitor.ingest(step)
        if tick_end % cfg.feature_window_s == 0:
            batch = monitor.close_window(tick_end)
            assert [obs.node_id for obs in batch] == sorted(obs.node_id for obs in batch)
            expected_ids = sorted(
                nid for nid, evs in win_relays.items() if len(evs) >= cfg.min_relay_attempts
            )
            assert [obs.node_id for obs in batch] == expected_ids

            for obs in batch:
                assert tuple(obs.features.keys()) == FEATURE_KEYS
                assert all(
                    isinstance(v, float) and math.isfinite(v)
                    for v in obs.features.values()
                )
                assert obs.features["relay_attempts"] == float(len(win_relays[obs.node_id]))
                assert obs.features["forwarding_ratio"] + obs.features["drop_ratio"] == pytest.approx(1.0)
                assert len(feature_vector(obs)) == len(FEATURE_KEYS)

                attempts = monitor.relay_attempts(obs.node_id, tick_end)
                assert attempts == tuple(win_relays[obs.node_id])

                fb = make_feedback(obs, attempts, controller, cfg)
                expected_label = int(
                    any(controller.is_active(obs.node_id, ev.time_s) for ev in attempts)
                )
                assert type(fb.label) is int and fb.label == expected_label
                assert fb.available_s == tick_end + cfg.label_delay_s
                if expected_label == 1:
                    assert obs.features["forwarding_ratio"] == 0.0

                observations.append(obs)
                feedbacks.append(fb)

            win_relays.clear()
            win_samples.clear()

    assert saw_active_drop, "Seed 42 did not exercise an active blackhole relay"
    assert saw_benign_forward, "Seed 42 did not exercise a benign relay"
    assert any(fb.label == 1 for fb in feedbacks)
    assert any(fb.label == 0 for fb in feedbacks)

    out_csv = tmp_path / "integration_m2.csv"
    export_dataset(observations, feedbacks, out_csv, run_id="int_blackhole")
    with out_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == DATASET_COLUMNS
        rows = list(reader)

    assert len(rows) == len(observations)
    assert all(row["run_id"] == "int_blackhole" for row in rows)
    assert all(row["label"] in {"0", "1"} for row in rows)


def test_real_events_on_off_and_grayhole_behavior() -> None:
    cfg = replace(
        SimConfig(),
        attack="on_off",
        grayhole_loss=0.5,
        on_off_period_s=20,
        normal_loss=0.0,
        duration_s=60,
        seed=42,
    )
    controller = AttackController(cfg)
    result = run_simulation(cfg, "attack_only", None)

    saw_active_drop = False
    saw_active_forward = False
    for snap in result.snapshots:
        for ev in snap.events:
            if not (ev.is_relay and ev.link_available):
                continue
            if controller.is_active(ev.from_node, ev.time_s):
                if ev.forwarded:
                    saw_active_forward = True
                else:
                    saw_active_drop = True
            else:
                assert ev.forwarded is True, (
                    f"Inactive relay dropped packet at t={ev.time_s} node={ev.from_node}"
                )

    assert saw_active_drop and saw_active_forward
    # During [20, 40), on_off is fully inactive so all windows ending in 25..40 have label 0.
    inactive_fbs = [fb for fb in result.feedback if 25 <= fb.window_end_s <= 40]
    assert inactive_fbs and all(fb.label == 0 for fb in inactive_fbs)
    active_fbs = [fb for fb in result.feedback if fb.window_end_s <= 20 or fb.window_end_s >= 45]
    assert any(fb.label == 1 for fb in active_fbs)


def test_behavior_monitor_blocks_future_tick_and_clears_closed_attempts() -> None:
    cfg = replace(SimConfig(), attack="blackhole", normal_loss=0.0, duration_s=10, seed=42)
    sim = Simulator(cfg)
    controller = AttackController(cfg)
    steps = [sim.step(controller.should_forward, {}) for _ in range(6)]

    mon_exact = BehaviorMonitor(cfg)
    for step in steps[:5]:
        mon_exact.ingest(step)
    obs_exact = mon_exact.close_window(5)

    mon_with_future = BehaviorMonitor(cfg)
    for step in steps:
        mon_with_future.ingest(step)
    obs_with_future = mon_with_future.close_window(5)

    assert obs_exact == obs_with_future
    for obs in obs_exact:
        assert mon_exact.relay_attempts(obs.node_id, 5) == mon_with_future.relay_attempts(
            obs.node_id, 5
        )

    # Closing window clears on next ingest.
    mon_exact.ingest(steps[5])
    if obs_exact:
        assert mon_exact.relay_attempts(obs_exact[0].node_id, 5) == ()


def test_run_simulation_no_future_leakage_and_ml_contract() -> None:
    cfg = replace(SimConfig(), attack="on_off", normal_loss=0.0, duration_s=60, seed=42)
    spy = SpyDetector(expected_delay_s=cfg.label_delay_s)
    result = run_simulation(cfg, "adaptive", spy)

    assert len(result.snapshots) == cfg.duration_s
    assert len(result.observations) > 0
    assert len(result.detections) == len(result.observations)
    assert len(result.feedback) == len(result.observations)
    assert spy.retrain_ticks == [s.time_s for s in result.snapshots]

    obs_keys = {(o.node_id, o.window_end_s) for o in result.observations}
    fb_by_key = {(f.node_id, f.window_end_s): f for f in result.feedback}
    assert obs_keys == set(fb_by_key.keys())
    assert spy.predicted_keys == obs_keys

    final_t = result.snapshots[-1].time_s
    due_keys = {k for k, f in fb_by_key.items() if f.available_s <= final_t}
    future_keys = {k for k, f in fb_by_key.items() if f.available_s > final_t}
    assert due_keys and future_keys
    assert spy.learned_keys == due_keys
    assert spy.learned_keys.isdisjoint(future_keys)


@pytest.mark.parametrize("mode", ["static", "adaptive"])
def test_real_ml_detector_compatibility_and_clean_mode(mode: str) -> None:
    cfg = replace(SimConfig(), attack="on_off", normal_loss=0.0, duration_s=60, seed=42)
    detector = create_detector(mode, cfg, CALIBRATION_CSV)
    result = run_simulation(cfg, mode, detector)

    assert len(result.detections) == len(result.observations) > 0
    obs_keys = {(o.node_id, o.window_end_s) for o in result.observations}
    det_keys = {(d.node_id, d.window_end_s) for d in result.detections}
    assert det_keys == obs_keys

    for det in result.detections:
        assert det.status in {"unknown", "normal", "suspicious", "high_risk"}
        assert det.prediction in {None, 0, 1}
        if det.risk is not None:
            assert math.isfinite(det.risk) and 0.0 <= det.risk <= 1.0


def test_clean_mode_disables_attacks_and_preserves_config() -> None:
    cfg = replace(SimConfig(), attack="blackhole", normal_loss=0.0, duration_s=30, seed=42)
    result = run_simulation(cfg, "clean", None)
    assert cfg.attack == "blackhole"
    assert result.feedback and all(fb.label == 0 for fb in result.feedback)
    for snap in result.snapshots:
        for ev in snap.events:
            if ev.link_available:
                assert ev.forwarded is True
