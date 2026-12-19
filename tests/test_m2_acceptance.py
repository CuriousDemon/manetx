import csv
import math
from pathlib import Path

import pytest

from common.schemas import (
    FEATURE_KEYS,
    Feedback,
    HopEvent,
    NodeState,
    Observation,
    Packet,
    StepResult,
)
from config import SimConfig
from security.attacks import AttackController
from security.behavior_monitor import BehaviorMonitor
from security.dataset_generator import make_feedback, export_dataset
from security.feature_extraction import extract_features


ROOT = Path(__file__).resolve().parents[1] / "data/fixtures/m2"


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def test_exact_features():
    h = [HopEvent(int(r['time_s']), int(r['packet_id']), int(r['from_node']), int(r['to_node']), True, bool(int(r['forwarded'])), bool(int(r['link_available'])), float(r['delay_ms'])) for r in read('hops.csv') if r['is_relay'] == '1']
    s = [NodeState(int(r['node_id']), float(r['x_m']), float(r['y_m']), float(r['speed_mps']), tuple(map(int, r['neighbors'].split(';')))) for r in read('node_samples.csv')]
    actual = extract_features(h, s)
    e = read('expected_features.csv')[0]
    keys = ('relay_attempts', 'forwarding_ratio', 'drop_ratio', 'neighbor_count', 'neighbor_churn', 'link_failure_rate', 'average_delay_ms', 'node_speed_mps')
    assert set(actual) == set(keys)
    for k in keys:
        assert actual[k] == pytest.approx(float(e[k]))

def test_attack_cases_and_determinism():
    for row in read("attack_cases.csv"):
        cfg = SimConfig(
            num_nodes=2,
            malicious_fraction=1.0,
            attack=row["attack"],
            grayhole_loss=float(row["grayhole_loss"]),
            seed=42,
        )

        packet = Packet(1, 0, 1, int(row["time_s"]), 512)

        controller1 = AttackController(cfg)
        controller2 = AttackController(cfg)

        node_id = int(row["attacker"])
        time_s = int(row["time_s"])

        active = controller1.is_active(node_id, time_s)
        forward = controller1.should_forward(node_id, packet, time_s)

        assert active == bool(int(row["expected_active"]))
        assert forward == bool(int(row["expected_forward"]))

        # Same seed and same inputs must give the same decision.
        assert controller2.is_active(node_id, time_s) == active
        assert controller2.should_forward(node_id, packet, time_s) == forward

def test_monitor_respects_five_second_window():
    monitor = BehaviorMonitor(
        SimConfig(feature_window_s=5, min_relay_attempts=3)
    )

    for t in range(6):
        node = NodeState(
            1, 0.0, 0.0,
            1.0 if t < 5 else 9.0,
            (2,) if t < 5 else (2, 3)
        )

        event = HopEvent(
            t, t, 1, 2, True, True, True, 5.0
        )

        step = StepResult(
            time_s=t,
            nodes=(node,),
            edges=(),
            events=(event,),
            outcomes=()
        )

        monitor.ingest(step)

    observations = monitor.close_window(5)

    assert len(observations) == 1
    assert observations[0].features["relay_attempts"] == 5.0
    assert observations[0].features["node_speed_mps"] == pytest.approx(1.0)
    assert observations[0].features["neighbor_count"] == pytest.approx(1.0)

    attempts = monitor.relay_attempts(1, 5)
    assert tuple(event.time_s for event in attempts) == (0, 1, 2, 3, 4)

def test_monitor_skips_insufficient_relay_attempts():
    monitor = BehaviorMonitor(
        SimConfig(feature_window_s=5, min_relay_attempts=3)
    )

    node = NodeState(1, 0.0, 0.0, 2.0, (2,))

    for t in range(2):
        event = HopEvent(t, t, 1, 2, True, True, True, 5.0)

        step = StepResult(
            time_s=t,
            nodes=(node,),
            edges=(),
            events=(event,),
            outcomes=(),
        )

        monitor.ingest(step)

    observations = monitor.close_window(5)

    assert observations == []
    assert len(monitor.relay_attempts(1, 5)) == 2


def test_neighbor_churn_uses_symmetric_difference():
    samples = [
        NodeState(1, 0.0, 0.0, 1.0, (2, 3)),
        NodeState(1, 1.0, 0.0, 1.0, (3, 4, 5)),
        NodeState(1, 2.0, 0.0, 1.0, (3, 4, 5)),
    ]

    features = extract_features([], samples)

    # Symmetric differences have sizes 3 and 0.
    # Mean = (3 + 0) / 2 = 1.5
    assert features["neighbor_churn"] == pytest.approx(1.5)

def test_feedback_labels_and_delay_boundaries():
    cfg = SimConfig(
        num_nodes=2,
        malicious_fraction=1.0,
        attack="blackhole",
        label_delay_s=10,
        seed=42,
    )

    controller = AttackController(cfg)

    obs = Observation(
        node_id=1,
        window_end_s=5,
        features={},
    )

    # Event at time 4 is inside [0, 5).
    inside_event = HopEvent(
        4, 1, 1, 0, True, False, True, 5.0
    )

    # Event at time 5 is outside [0, 5).
    boundary_event = HopEvent(
        5, 2, 1, 0, True, False, True, 5.0
    )

    feedback = make_feedback(
        obs,
        [inside_event, boundary_event],
        controller,
        cfg,
    )

    assert feedback.label == 1
    assert feedback.available_s == 15

    # An event exactly at the window endpoint must not count.
    boundary_feedback = make_feedback(
        obs,
        [boundary_event],
        controller,
        cfg,
    )

    assert boundary_feedback.label == 0

    # A benign node must receive label 0.
    benign_cfg = SimConfig(
        num_nodes=2,
        malicious_fraction=0.0,
        attack="none",
        label_delay_s=10,
    )

    benign_controller = AttackController(benign_cfg)

    benign_feedback = make_feedback(
        obs,
        [inside_event],
        benign_controller,
        benign_cfg,
    )

    assert benign_feedback.label == 0
    assert benign_feedback.available_s == 15

def test_dataset_csv_export_and_validation(tmp_path):

    features = {
        key: float(index + 1)
        for index, key in enumerate(FEATURE_KEYS)
    }

    obs = Observation(
        node_id=1,
        window_end_s=5,
        features=features,
    )

    feedback = Feedback(
        node_id=1,
        window_end_s=5,
        available_s=15,
        label=1,
    )

    output = tmp_path / "m2_dataset.csv"

    export_dataset([obs], [feedback], output, "run_001")

    # Read the exported CSV.
    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

        assert len(rows) == 1

    expected_columns = [
        "run_id",
        "node_id",
        "window_end_s",
        "available_s",
        *FEATURE_KEYS,
        "label",
    ]


    assert list(rows[0].keys()) == expected_columns
    assert rows[0]["run_id"] == "run_001"
    assert int(rows[0]["node_id"]) == 1
    assert int(rows[0]["window_end_s"]) == 5
    assert int(rows[0]["available_s"]) == 15
    assert int(rows[0]["label"]) == 1

    # All eight feature columns must exist.
    assert set(FEATURE_KEYS).issubset(rows[0].keys())

    for key in FEATURE_KEYS:
        assert float(rows[0][key]) == pytest.approx(features[key])

    # Missing feedback must be rejected.
    with pytest.raises(ValueError):
        export_dataset([obs], [], output, "run_002")

    # Duplicate observations must be rejected.
    with pytest.raises(ValueError):
        export_dataset([obs, obs], [feedback], output, "run_003")
    # Duplicate feedback must be rejected.
    with pytest.raises(ValueError):
        export_dataset([obs], [feedback, feedback], output, "run_004")

    # Invalid labels must be rejected.
    invalid_feedback = Feedback(
        node_id=1,
        window_end_s=5,
        available_s=15,
        label=2,
    )

    with pytest.raises(ValueError):
        export_dataset([obs], [invalid_feedback], output, "run_005")

    # Unmatched observation and feedback keys must be rejected.
    unmatched_feedback = Feedback(
        node_id=2,
        window_end_s=5,
        available_s=15,
        label=1,
    )

    with pytest.raises(ValueError):
        export_dataset([obs], [unmatched_feedback], output, "run_006")

def test_no_data_leakage_in_feature_columns(tmp_path):
    features = {
        key: float(index + 1)
        for index, key in enumerate(FEATURE_KEYS)
    }

    obs = Observation(
        node_id=1,
        window_end_s=5,
        features=features,
    )

    feedback = Feedback(
        node_id=1,
        window_end_s=5,
        available_s=15,
        label=1,
    )

    output = tmp_path / "leakage_test.csv"

    export_dataset([obs], [feedback], output, "run_001")

    with output.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        row = next(reader)

    # Exactly eight feature columns.
    assert len(FEATURE_KEYS) == 8
    assert len(set(FEATURE_KEYS)) == 8

    # Metadata and target must not be model features.
    forbidden = {
        "run_id",
        "node_id",
        "window_end_s",
        "available_s",
        "label",
    }

    assert not (set(FEATURE_KEYS) & forbidden)

    # CSV must contain metadata separately from features.
    assert set(FEATURE_KEYS).issubset(columns)
    assert forbidden.issubset(columns)

    # Every feature value must be numeric and finite.

    for key in FEATURE_KEYS:
        value = float(row[key])
        assert math.isfinite(value)

def test_grayhole_decision_independent_of_call_order():
    cfg = SimConfig(
        num_nodes=3,
        malicious_fraction=1.0,
        attack="grayhole",
        grayhole_loss=0.5,
        seed=42,
    )

    packet_a = Packet(101, 0, 2, 0, 512)
    packet_b = Packet(202, 0, 2, 0, 512)

    controller1 = AttackController(cfg)
    controller2 = AttackController(cfg)

    # First controller processes A before B.
    result_a1 = controller1.should_forward(1, packet_a, 5)
    controller1.should_forward(1, packet_b, 5)

    # Second controller processes B before A.
    controller2.should_forward(1, packet_b, 5)
    result_a2 = controller2.should_forward(1, packet_a, 5)

    assert result_a1 == result_a2

def test_on_off_attack_boundaries():
    cfg = SimConfig(
        num_nodes=3,
        malicious_fraction=1.0,
        attack="on_off",
        on_off_period_s=20,
        seed=42,
    )

    controller = AttackController(cfg)

    assert controller.is_active(1, 19) is True
    assert controller.is_active(1, 20) is False
    assert controller.is_active(1, 40) is True