import csv
import math
from pathlib import Path

import pytest

from common.schemas import FEATURE_KEYS, Feedback, HopEvent, NodeState, Observation, StepResult
from config import SimConfig
from security.attacks import AttackController
from security.behavior_monitor import BehaviorMonitor
from security.dataset_generator import DATASET_COLUMNS, export_dataset, make_feedback

ROOT = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "m2"
EXPECTED_COLUMNS = [
    "run_id",
    "node_id",
    "window_end_s",
    "available_s",
    "relay_attempts",
    "forwarding_ratio",
    "drop_ratio",
    "neighbor_count",
    "neighbor_churn",
    "link_failure_rate",
    "average_delay_ms",
    "node_speed_mps",
    "label",
]


def read_fixture(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_hops():
    return [
        HopEvent(
            time_s=int(r["time_s"]),
            packet_id=int(r["packet_id"]),
            from_node=int(r["from_node"]),
            to_node=int(r["to_node"]),
            is_relay=bool(int(r["is_relay"])),
            forwarded=bool(int(r["forwarded"])),
            link_available=bool(int(r["link_available"])),
            delay_ms=float(r["delay_ms"]),
        )
        for r in read_fixture("hops.csv")
    ]


def load_samples():
    return [
        NodeState(
            node_id=int(r["node_id"]),
            x_m=float(r["x_m"]),
            y_m=float(r["y_m"]),
            speed_mps=float(r["speed_mps"]),
            neighbors=tuple(int(n) for n in r["neighbors"].split(";") if n),
        )
        for r in read_fixture("node_samples.csv")
    ]


def sample_features():
    row = read_fixture("expected_features.csv")[0]
    return {k: float(row[k]) for k in FEATURE_KEYS}


def test_make_feedback_delay_and_benign():
    hops = load_hops()
    obs = Observation(1, 5, sample_features())

    malicious_cfg = SimConfig(
        num_nodes=2,
        malicious_fraction=1.0,
        attack="blackhole",
        feature_window_s=5,
        label_delay_s=10,
    )
    malicious_fb = make_feedback(obs, hops, AttackController(malicious_cfg), malicious_cfg)
    assert malicious_fb == Feedback(1, 5, 15, 1)

    benign_cfg = SimConfig(
        num_nodes=2,
        malicious_fraction=0.0,
        attack="none",
        feature_window_s=5,
        label_delay_s=10,
    )
    benign_fb = make_feedback(obs, hops, AttackController(benign_cfg), benign_cfg)
    assert benign_fb == Feedback(1, 5, 15, 0)


def test_make_feedback_on_off_window_eligibility():
    cfg = SimConfig(
        num_nodes=1,
        malicious_fraction=1.0,
        attack="on_off",
        on_off_period_s=20,
        feature_window_s=5,
        label_delay_s=10,
    )
    controller = AttackController(cfg)

    obs_active = Observation(0, 20, sample_features())
    attempts_active = [
        HopEvent(19, 1, 0, 1, True, False, True, 5.0),
        HopEvent(20, 2, 0, 1, True, True, True, 5.0),
    ]
    assert make_feedback(obs_active, attempts_active, controller, cfg) == Feedback(0, 20, 30, 1)

    obs_inactive = Observation(0, 25, sample_features())
    attempts_inactive = [
        HopEvent(19, 1, 0, 1, True, False, True, 5.0),
        HopEvent(20, 2, 0, 1, True, True, True, 5.0),
    ]
    assert make_feedback(obs_inactive, attempts_inactive, controller, cfg) == Feedback(0, 25, 35, 0)


def test_make_feedback_rejects_invalid_inputs():
    cfg = SimConfig(num_nodes=2, malicious_fraction=1.0, attack="blackhole")
    controller = AttackController(cfg)
    obs = Observation(1, 5, sample_features())

    non_relay = HopEvent(2, 1, 1, 2, False, True, True, 5.0)
    other_node = HopEvent(2, 2, 0, 2, True, True, True, 5.0)
    out_of_window = HopEvent(5, 3, 1, 2, True, True, True, 5.0)

    with pytest.raises(ValueError):
        make_feedback(obs, [non_relay, other_node, out_of_window], controller, cfg)

    bad_cfg = SimConfig(num_nodes=2, label_delay_s=-1)
    with pytest.raises(ValueError):
        make_feedback(obs, load_hops(), controller, bad_cfg)


def test_export_dataset_exact_columns_and_round_trip(tmp_path):
    cfg = SimConfig(
        num_nodes=2,
        malicious_fraction=1.0,
        attack="blackhole",
        tick_s=1,
        feature_window_s=5,
        min_relay_attempts=3,
        label_delay_s=10,
    )
    monitor = BehaviorMonitor(cfg)
    for tick_end, hop, sample in zip(range(1, 6), load_hops(), load_samples()):
        monitor.ingest(StepResult(tick_end, (sample,), (), (hop,), ()))

    observations = monitor.close_window(5)
    assert len(observations) == 1
    controller = AttackController(cfg)
    feedback = [
        make_feedback(obs, monitor.relay_attempts(obs.node_id, obs.window_end_s), controller, cfg)
        for obs in observations
    ]

    out_csv = tmp_path / "nested" / "m2_dataset.csv"
    assert export_dataset(observations, feedback, out_csv, "m2-fixture") is None

    with out_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert list(DATASET_COLUMNS) == EXPECTED_COLUMNS
        assert reader.fieldnames == EXPECTED_COLUMNS
        rows = list(reader)

    assert len(rows) == 1
    row = rows[0]
    expected = read_fixture("expected_features.csv")[0]
    assert row["run_id"] == "m2-fixture"
    assert int(row["node_id"]) == 1
    assert int(row["window_end_s"]) == 5
    assert int(row["available_s"]) == 15
    assert int(row["label"]) == 1
    for key in FEATURE_KEYS:
        assert float(row[key]) == pytest.approx(float(expected[key]))


def test_export_dataset_rejects_missing_duplicate_and_invalid(tmp_path):
    obs = Observation(1, 5, sample_features())
    fb = Feedback(1, 5, 15, 1)
    out_csv = tmp_path / "invalid.csv"

    with pytest.raises(ValueError):
        export_dataset([obs], [], out_csv, "run-1")
    with pytest.raises(ValueError):
        export_dataset([], [fb], out_csv, "run-1")
    with pytest.raises(ValueError):
        export_dataset([obs, obs], [fb], out_csv, "run-1")
    with pytest.raises(ValueError):
        export_dataset([obs], [fb, fb], out_csv, "run-1")
    with pytest.raises(ValueError):
        export_dataset([obs], [Feedback(1, 5, 15, 2)], out_csv, "run-1")
    with pytest.raises(ValueError):
        export_dataset([obs], [Feedback(1, 5, 4, 1)], out_csv, "run-1")
    with pytest.raises(ValueError):
        export_dataset([obs], [fb], out_csv, "   ")

    bad_obs = Observation(1, 5, {**sample_features(), "node_speed_mps": math.nan})
    with pytest.raises(ValueError):
        export_dataset([bad_obs], [fb], out_csv, "run-1")

    assert not out_csv.exists()


def test_export_dataset_rejects_float_labels(tmp_path):
    obs = Observation(1, 5, sample_features())
    out_csv = tmp_path / "float_label.csv"

    for bad_label in (0.0, 1.0):
        with pytest.raises(ValueError):
            export_dataset([obs], [Feedback(1, 5, 15, bad_label)], out_csv, "run-1")

    assert not out_csv.exists()
