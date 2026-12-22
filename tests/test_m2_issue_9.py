import csv
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.schemas import FEATURE_KEYS, HopEvent, NodeState, StepResult
from security.behavior_monitor import BehaviorMonitor
from security.feature_extraction import extract_features

ROOT = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "m2"


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_hops(relay_only=True):
    rows = read("hops.csv")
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
        if not relay_only or r["is_relay"] == "1"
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


def test_feature_keys_finite_no_leakage():
    features = extract_features(load_hops(), load_samples())
    assert tuple(features.keys()) == FEATURE_KEYS
    assert len(features) == 8
    for forbidden in ("node_id", "window_end_s", "available_s", "label", "attack"):
        assert forbidden not in features
    for value in features.values():
        assert isinstance(value, float)
        assert math.isfinite(value)
    assert features["forwarding_ratio"] + features["drop_ratio"] == pytest.approx(1.0)


def test_ignores_non_relay_hops():
    expected = read("expected_features.csv")[0]
    features = extract_features(load_hops(relay_only=False), load_samples())
    for key in FEATURE_KEYS:
        assert features[key] == pytest.approx(float(expected[key]))


def test_single_sample_zero_churn():
    hop = HopEvent(0, 1, 1, 2, True, True, True, 4.0)
    sample = NodeState(1, 0.0, 0.0, 3.5, (0, 2))
    features = extract_features([hop], [sample])
    assert features["relay_attempts"] == pytest.approx(1.0)
    assert features["neighbor_count"] == pytest.approx(2.0)
    assert features["neighbor_churn"] == pytest.approx(0.0)
    assert features["node_speed_mps"] == pytest.approx(3.5)


def test_invalid_inputs_rejected():
    hops = load_hops()
    samples = load_samples()
    non_relay = HopEvent(4, 104, 1, 2, False, True, True, 5.0)
    bad_hop = HopEvent(0, 1, 1, 2, True, True, True, math.nan)
    bad_sample = NodeState(1, 0.0, 0.0, math.inf, (0, 2))

    with pytest.raises(ValueError):
        extract_features([], samples)
    with pytest.raises(ValueError):
        extract_features([non_relay], samples)
    with pytest.raises(ValueError):
        extract_features(hops, [])
    with pytest.raises(ValueError):
        extract_features([bad_hop], samples)
    with pytest.raises(ValueError):
        extract_features(hops, [bad_sample])


def test_behavior_monitor_integration():
    cfg = SimpleNamespace(tick_s=1, feature_window_s=5, min_relay_attempts=3)
    monitor = BehaviorMonitor(cfg)
    hops = load_hops(relay_only=False)
    samples = load_samples()

    for tick_end, hop, sample in zip(range(1, 6), hops, samples):
        monitor.ingest(
            StepResult(
                time_s=tick_end,
                nodes=(sample,),
                edges=(),
                events=(hop,),
                outcomes=(),
            )
        )

    observations = monitor.close_window(5)
    assert len(observations) == 1
    obs = observations[0]
    assert obs.node_id == 1
    assert obs.window_end_s == 5

    expected = read("expected_features.csv")[0]
    assert tuple(obs.features.keys()) == FEATURE_KEYS
    for key in FEATURE_KEYS:
        assert obs.features[key] == pytest.approx(float(expected[key]))
