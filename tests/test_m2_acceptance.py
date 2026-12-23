"""M2 security acceptance tests covering checklist cases M2-01 through M2-08."""

import csv
import math
from pathlib import Path
import random

import pytest

from common.schemas import (
    FEATURE_KEYS,
    Feedback,
    HopEvent,
    NodeState,
    Packet,
    StepResult,
)
from config import SimConfig
from security.attacks import AttackController, assign_malicious_nodes
from security.behavior_monitor import BehaviorMonitor
from security.dataset_generator import DATASET_COLUMNS, export_dataset, make_feedback
from security.feature_extraction import extract_features

ROOT = Path(__file__).resolve().parents[1] / "data/fixtures/m2"
EXPECTED_COLUMNS = [
    "run_id",
    "node_id",
    "window_end_s",
    "available_s",
    *FEATURE_KEYS,
    "label",
]


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_hops(relay_only=False):
    rows = read("hops.csv")
    if relay_only:
        rows = [r for r in rows if r["is_relay"] == "1"]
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
        for r in rows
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
        for r in read("node_samples.csv")
    ]


def build_fixture_window(cfg):
    monitor = BehaviorMonitor(cfg)
    for tick_end, hop, sample in zip(range(1, 6), load_hops(), load_samples()):
        monitor.ingest(StepResult(tick_end, (sample,), (), (hop,), ()))
    observations = monitor.close_window(5)
    return monitor, observations


def test_m2_01_benign_and_blackhole():
    pkt = Packet(packet_id=1, source=0, destination=2, created_s=5, size_bytes=512)

    none_ctrl = AttackController(
        SimConfig(num_nodes=3, malicious_fraction=0.5, attack="none", seed=42)
    )
    for node_id in range(3):
        assert none_ctrl.is_active(node_id, 5) is False
        assert none_ctrl.should_forward(node_id, pkt, 5) is True

    benign_ctrl = AttackController(
        SimConfig(num_nodes=3, malicious_fraction=0.0, attack="blackhole", seed=42)
    )
    assert benign_ctrl.is_active(1, 5) is False
    assert benign_ctrl.should_forward(1, pkt, 5) is True

    blackhole_ctrl = AttackController(
        SimConfig(num_nodes=3, malicious_fraction=1.0, attack="blackhole", seed=42)
    )
    assert blackhole_ctrl.is_active(1, 5) is True
    assert blackhole_ctrl.should_forward(1, pkt, 5) is False

    chosen_a = assign_malicious_nodes(range(10), 0.2, random.Random(42))
    chosen_b = assign_malicious_nodes(range(10), 0.2, random.Random(42))
    assert chosen_a == chosen_b
    assert len(chosen_a) == 2
    assert chosen_a.issubset(set(range(10)))


def test_m2_02_grayhole_zero_one_and_determinism():
    packets = [
        Packet(packet_id=i, source=0, destination=2, created_s=5, size_bytes=512)
        for i in range(1, 21)
    ]

    gh_zero = AttackController(
        SimConfig(
            num_nodes=2,
            malicious_fraction=1.0,
            attack="grayhole",
            grayhole_loss=0.0,
            seed=42,
        )
    )
    assert gh_zero.is_active(1, 5) is True
    assert all(gh_zero.should_forward(1, p, 5) is True for p in packets)

    gh_one = AttackController(
        SimConfig(
            num_nodes=2,
            malicious_fraction=1.0,
            attack="grayhole",
            grayhole_loss=1.0,
            seed=42,
        )
    )
    assert all(gh_one.should_forward(1, p, 5) is False for p in packets)

    cfg_half = SimConfig(
        num_nodes=2,
        malicious_fraction=1.0,
        attack="grayhole",
        grayhole_loss=0.5,
        seed=42,
    )
    ctrl_a = AttackController(cfg_half)
    ctrl_b = AttackController(cfg_half)
    assert [ctrl_a.should_forward(1, p, 5) for p in packets] == [
        ctrl_b.should_forward(1, p, 5) for p in packets
    ]


def test_m2_03_on_off_boundaries():
    cfg = SimConfig(
        num_nodes=2,
        malicious_fraction=1.0,
        attack="on_off",
        on_off_period_s=20,
        grayhole_loss=1.0,
        seed=42,
    )
    ctrl = AttackController(cfg)

    assert ctrl.is_active(1, 19) is True
    assert ctrl.is_active(1, 20) is False
    assert ctrl.is_active(1, 40) is True

    assert ctrl.should_forward(1, Packet(1, 0, 2, 19, 512), 19) is False
    assert ctrl.should_forward(1, Packet(2, 0, 2, 20, 512), 20) is True
    assert ctrl.should_forward(1, Packet(3, 0, 2, 40, 512), 40) is False


def test_exact_features():
    h = load_hops(relay_only=True)
    s = load_samples()
    actual = extract_features(h, s)
    e = read("expected_features.csv")[0]
    assert set(actual) == set(FEATURE_KEYS)
    for k in FEATURE_KEYS:
        assert actual[k] == pytest.approx(float(e[k]))


def test_m2_05_skip_insufficient_exposure_and_window_lifecycle():
    cfg = SimConfig(num_nodes=3, tick_s=1, feature_window_s=5, min_relay_attempts=3)
    monitor = BehaviorMonitor(cfg)

    node_1_sample = NodeState(1, 10.0, 20.0, 5.0, (0, 2))
    events_by_tick = {
        1: (
            HopEvent(0, 1, 1, 2, True, True, True, 5.0),
            HopEvent(0, 2, 1, 2, False, True, True, 5.0),
        ),
        2: (HopEvent(1, 3, 1, 2, True, False, True, 5.0),),
        3: (),
        4: (),
        5: (),
    }
    for tick_end in range(1, 6):
        monitor.ingest(StepResult(tick_end, (node_1_sample,), (), events_by_tick[tick_end], ()))

    assert monitor.close_window(5) == []
    assert len(monitor.relay_attempts(1, 5)) == 2
    assert monitor.relay_attempts(1, 4) == ()

    # Just-closed relay attempts clear on the next ingest.
    monitor.ingest(StepResult(6, (node_1_sample,), (), (), ()))
    assert monitor.relay_attempts(1, 5) == ()

    # close_window sorts observations by node_id.
    ordered_monitor = BehaviorMonitor(cfg)
    node_2_sample = NodeState(2, 5.0, 5.0, 4.0, (0, 1))
    node_0_sample = NodeState(0, 0.0, 0.0, 3.0, (1, 2))
    for tick_end in range(1, 4):
        t = tick_end - 1
        ordered_monitor.ingest(
            StepResult(
                tick_end,
                (node_2_sample, node_0_sample),
                (),
                (
                    HopEvent(t, tick_end * 10 + 1, 2, 1, True, True, True, 5.0),
                    HopEvent(t, tick_end * 10 + 2, 0, 1, True, True, True, 5.0),
                ),
                (),
            )
        )
    obs = ordered_monitor.close_window(5)
    assert [item.node_id for item in obs] == [0, 2]


def test_m2_06_feedback_delay_and_benign_label():
    malicious_cfg = SimConfig(
        num_nodes=2,
        malicious_fraction=1.0,
        attack="blackhole",
        tick_s=1,
        feature_window_s=5,
        min_relay_attempts=3,
        label_delay_s=10,
    )
    monitor, observations = build_fixture_window(malicious_cfg)
    assert len(observations) == 1
    obs = observations[0]
    attempts = monitor.relay_attempts(obs.node_id, obs.window_end_s)

    assert make_feedback(obs, attempts, AttackController(malicious_cfg), malicious_cfg) == Feedback(
        1, 5, 15, 1
    )

    benign_cfg = SimConfig(
        num_nodes=2,
        malicious_fraction=0.0,
        attack="none",
        tick_s=1,
        feature_window_s=5,
        min_relay_attempts=3,
        label_delay_s=10,
    )
    assert make_feedback(obs, attempts, AttackController(benign_cfg), benign_cfg) == Feedback(
        1, 5, 15, 0
    )


def test_m2_07_csv_keys_round_trip_and_label_validation(tmp_path):
    cfg = SimConfig(
        num_nodes=2,
        malicious_fraction=1.0,
        attack="blackhole",
        tick_s=1,
        feature_window_s=5,
        min_relay_attempts=3,
        label_delay_s=10,
    )
    monitor, observations = build_fixture_window(cfg)
    controller = AttackController(cfg)
    feedback = [
        make_feedback(obs, monitor.relay_attempts(obs.node_id, obs.window_end_s), controller, cfg)
        for obs in observations
    ]

    out_csv = tmp_path / "m2_acceptance.csv"
    assert export_dataset(observations, feedback, out_csv, "m2-acceptance") is None

    with out_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert list(DATASET_COLUMNS) == EXPECTED_COLUMNS
        assert reader.fieldnames == EXPECTED_COLUMNS
        rows = list(reader)

    assert len(rows) == 1
    row = rows[0]
    expected = read("expected_features.csv")[0]
    assert row["run_id"] == "m2-acceptance"
    assert int(row["node_id"]) == 1
    assert int(row["window_end_s"]) == 5
    assert int(row["available_s"]) == 15
    assert int(row["label"]) == 1
    for key in FEATURE_KEYS:
        assert float(row[key]) == pytest.approx(float(expected[key]))

    obs, fb = observations[0], feedback[0]
    rejected_csv = tmp_path / "rejected.csv"
    for bad_obs_list, bad_fb_list in (
        ([obs], []),
        ([], [fb]),
        ([obs, obs], [fb]),
        ([obs], [fb, fb]),
        ([obs], [Feedback(1, 5, 15, 0.0)]),
        ([obs], [Feedback(1, 5, 15, 1.0)]),
        ([obs], [Feedback(1, 5, 15, True)]),
        ([obs], [Feedback(1, 5, 15, False)]),
    ):
        with pytest.raises(ValueError):
            export_dataset(bad_obs_list, bad_fb_list, rejected_csv, "m2-acceptance")

    assert not rejected_csv.exists()


def test_m2_08_feature_schema_finite_no_leakage():
    forbidden = {"node_id", "run_id", "window_end_s", "available_s", "label", "attack"}
    direct = extract_features(load_hops(relay_only=True), load_samples())

    cfg = SimConfig(num_nodes=2, tick_s=1, feature_window_s=5, min_relay_attempts=3)
    _, observations = build_fixture_window(cfg)
    assert len(observations) == 1

    for feature_map in (direct, observations[0].features):
        assert len(feature_map) == 8
        assert set(feature_map.keys()) == set(FEATURE_KEYS)
        assert forbidden.isdisjoint(feature_map.keys())
        for value in feature_map.values():
            assert not isinstance(value, bool)
            assert isinstance(value, (int, float))
            assert math.isfinite(float(value))


def test_m2_06_on_off_mid_window_feedback_label():
    cfg = SimConfig(
        num_nodes=2,
        malicious_fraction=1.0,
        attack="on_off",
        on_off_period_s=20,
        grayhole_loss=1.0,
        tick_s=1,
        feature_window_s=5,
        min_relay_attempts=3,
        label_delay_s=10,
        seed=42,
    )
    ctrl = AttackController(cfg)
    sample = NodeState(1, 10.0, 20.0, 5.0, (0,))

    # Window [19, 24): active at t=19, inactive at t=20..23 and boundary 24.
    assert ctrl.is_active(1, 19) is True
    assert ctrl.is_active(1, 20) is False
    assert ctrl.is_active(1, 24) is False

    monitor = BehaviorMonitor(cfg)
    events_by_tick_end = {
        20: (HopEvent(19, 1, 1, 0, True, False, True, 5.0),),
        21: (HopEvent(20, 2, 1, 0, True, True, True, 5.0),),
        22: (HopEvent(21, 3, 1, 0, True, True, True, 5.0),),
        23: (),
        24: (),
    }
    for tick_end in range(20, 25):
        monitor.ingest(StepResult(tick_end, (sample,), (), events_by_tick_end[tick_end], ()))

    obs = monitor.close_window(24)[0]
    attempts = monitor.relay_attempts(1, 24)
    assert len(attempts) == 3
    assert make_feedback(obs, attempts, ctrl, cfg) == Feedback(1, 24, 34, 1)

    # Inactive window [20, 25): active non-relay/out-of-window events stay excluded.
    inactive_monitor = BehaviorMonitor(cfg)
    inactive_events = {
        21: (HopEvent(20, 10, 1, 0, True, True, True, 5.0),),
        22: (HopEvent(21, 11, 1, 0, True, True, True, 5.0),),
        23: (HopEvent(22, 12, 1, 0, True, True, True, 5.0),),
        24: (),
        25: (),
    }
    for tick_end in range(21, 26):
        inactive_monitor.ingest(
            StepResult(tick_end, (sample,), (), inactive_events[tick_end], ())
        )

    inactive_obs = inactive_monitor.close_window(25)[0]
    mixed_attempts = (
        *inactive_monitor.relay_attempts(1, 25),
        HopEvent(19, 98, 1, 0, True, False, True, 5.0),
        HopEvent(19, 99, 1, 0, False, True, True, 5.0),
    )
    assert make_feedback(inactive_obs, mixed_attempts, ctrl, cfg) == Feedback(1, 25, 35, 0)
