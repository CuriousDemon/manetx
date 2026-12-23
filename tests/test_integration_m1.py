import math
from itertools import combinations
from pathlib import Path

import pytest

from common.schemas import NodeState, Packet
from config import SimConfig
from evaluation.runner import run_simulation
from ml.detector import create_detector
from simulation import simulator as simulator_module
from simulation.simulator import Simulator

CALIBRATION = (
    Path(__file__).resolve().parents[1]
    / "data/fixtures/m3/calibration.csv"
)


@pytest.fixture
def network_cfg():
    """Small configuration for fast integration tests."""
    return SimConfig(
        num_nodes=25,
        area_m=100.0,
        range_m=45.0,
        duration_s=30,
        packets_per_tick=20,
        min_relay_attempts=1,
        normal_loss=0.0,
        seed=42,
    )
    


@pytest.mark.parametrize(
    "mode",
    ["clean", "attack_only", "static", "adaptive"],
)
def test_integrated_network_snapshots(network_cfg, mode):
    """Verify real network snapshots in every simulation mode."""
    cfg = network_cfg
    detector = create_detector(mode, cfg, CALIBRATION)

    result = run_simulation(cfg, mode, detector)

    expected_ticks = cfg.duration_s // cfg.tick_s

    assert len(result.snapshots) == expected_ticks

    packet_ids = []

    for index, snapshot in enumerate(result.snapshots, start=1):
        assert snapshot.time_s == index * cfg.tick_s
        assert len(snapshot.nodes) == cfg.num_nodes
        assert len(snapshot.outcomes) == cfg.packets_per_tick

        # Verify that every node remains inside the area.
        for node in snapshot.nodes:
            assert 0 <= node.x_m <= cfg.area_m
            assert 0 <= node.y_m <= cfg.area_m

        # Independently calculate the expected topology.
        expected_edges = set()

        for left, right in combinations(snapshot.nodes, 2):
            distance = math.hypot(
                left.x_m - right.x_m,
                left.y_m - right.y_m,
            )

            if distance <= cfg.range_m:
                expected_edges.add(
                    tuple(sorted((left.node_id, right.node_id)))
                )

        assert set(snapshot.edges) == expected_edges

        # Every neighbour list must agree with the topology.
        for node in snapshot.nodes:
            expected_neighbors = {
                b if a == node.node_id else a
                for a, b in expected_edges
                if node.node_id in (a, b)
            }

            assert set(node.neighbors) == expected_neighbors

        # Every generated packet must have one outcome.
        for outcome in snapshot.outcomes:
            packet_ids.append(outcome.packet_id)

            if outcome.delivered:
                assert outcome.reason == "delivered"
                assert outcome.delay_ms is not None
            else:
                assert outcome.delay_ms is None

            if outcome.reason == "no_route":
                assert outcome.route == ()

    assert len(packet_ids) == expected_ticks * cfg.packets_per_tick
    assert len(packet_ids) == len(set(packet_ids))
    


def test_integrated_attack_callback(monkeypatch):
    """Verify real attack callback using a controlled relay chain."""
    cfg = SimConfig(
        num_nodes=3,
        area_m=10.0,
        range_m=1.1,
        duration_s=5,
        packets_per_tick=1,
        normal_loss=0.0,
        attack="blackhole",
        malicious_fraction=1.0,
    )

    nodes = [
        NodeState(0, 0.0, 1.0, 0.0, ()),
        NodeState(1, 1.0, 1.0, 0.0, ()),
        NodeState(2, 2.0, 1.0, 0.0, ()),
    ]

    monkeypatch.setattr(
        simulator_module,
        "create_nodes",
        lambda _cfg, _rng: list(nodes),
    )

    monkeypatch.setattr(
        simulator_module,
        "update_positions",
        lambda nodes, _waypoints, _cfg, _rng: list(nodes),
    )

    def fixed_packets(cfg, tick_start, _rng):
        return [
            Packet(
                packet_id=tick_start,
                source=0,
                destination=2,
                created_s=tick_start,
                size_bytes=cfg.packet_bytes,
            )
        ]

    monkeypatch.setattr(
        simulator_module,
        "generate_packets",
        fixed_packets,
    )

    clean_result = run_simulation(cfg, "clean", None)
    attack_result = run_simulation(cfg, "attack_only", None)

    for step in clean_result.snapshots:
        assert step.outcomes[0].delivered is True
        assert step.outcomes[0].route == (0, 1, 2)

    for step in attack_result.snapshots:
        outcome = step.outcomes[0]

        assert outcome.delivered is False
        assert outcome.reason == "hop_failed"

        assert len(step.events) == 2
        assert step.events[0].forwarded is True
        assert step.events[1].is_relay is True
        assert step.events[1].forwarded is False
        
        
def test_integrated_disconnected_network(monkeypatch):
    """Verify packet accounting when no route exists."""
    cfg = SimConfig(
        num_nodes=2,
        area_m=10.0,
        range_m=1.0,
        duration_s=5,
        packets_per_tick=2,
        normal_loss=0.0,
        attack="none",
    )

    nodes = [
        NodeState(0, 0.0, 0.0, 0.0, ()),
        NodeState(1, 9.0, 9.0, 0.0, ()),
    ]

    monkeypatch.setattr(
        simulator_module,
        "create_nodes",
        lambda _cfg, _rng: list(nodes),
    )

    monkeypatch.setattr(
        simulator_module,
        "update_positions",
        lambda nodes, _waypoints, _cfg, _rng: list(nodes),
    )

    result = run_simulation(cfg, "clean", None)

    packet_ids = []

    for snapshot in result.snapshots:
        assert snapshot.edges == ()
        assert snapshot.events == ()

        for outcome in snapshot.outcomes:
            assert outcome.delivered is False
            assert outcome.reason == "no_route"
            assert outcome.route == ()
            assert outcome.delay_ms is None

            packet_ids.append(outcome.packet_id)

    assert len(packet_ids) == 10
    assert len(set(packet_ids)) == 10
    
    

def test_integrated_ml_risk_feedback(network_cfg, monkeypatch):
    """Verify that actual ML risks reach the real simulator."""
    cfg = network_cfg
    risks_seen = []

    original_step = Simulator.step

    def recording_step(self, attack_policy, risks):
        risks_seen.append((self.time_s, dict(risks)))

        return original_step(self, attack_policy, risks)

    monkeypatch.setattr(
        Simulator,
        "step",
        recording_step,
    )

    detector = create_detector("adaptive", cfg, CALIBRATION)

    result = run_simulation(cfg, "adaptive", detector)

    assert result.detections

    # Ensure the test observes real nonempty risk feedback.
    assert any(risks for _, risks in risks_seen)

    for tick_start, actual_risks in risks_seen:
        latest = {}

        for detection in result.detections:
            if (
                detection.window_end_s <= tick_start
                and detection.risk is not None
            ):
                latest[detection.node_id] = detection

        expected_risks = {
            node_id: detection.risk
            for node_id, detection in latest.items()
            if tick_start - detection.window_end_s
            < cfg.risk_ttl_s
        }

        assert actual_risks == expected_risks
        
        
def test_integrated_seed_reproducibility(network_cfg):
    """Verify identical adaptive runs with the same seed."""
    cfg = network_cfg

    first_detector = create_detector(
        "adaptive",
        cfg,
        CALIBRATION,
    )

    second_detector = create_detector(
        "adaptive",
        cfg,
        CALIBRATION,
    )

    first = run_simulation(cfg, "adaptive", first_detector)
    second = run_simulation(cfg, "adaptive", second_detector)

    assert first.snapshots == second.snapshots
    assert first.observations == second.observations
    assert first.detections == second.detections
    assert first.feedback == second.feedback
    

def test_integrated_controlled_risk_transition(monkeypatch):
    """Verify risk-aware route changes across consecutive ticks."""
    cfg = SimConfig(
        num_nodes=4,
        range_m=60.0,
        duration_s=2,
        packets_per_tick=1,
        min_speed_mps=0.0,
        max_speed_mps=0.0,
        normal_loss=0.0,
        risk_penalty=5.0,
    )

    nodes = [
        NodeState(0, 0.0, 50.0, 0.0, ()),
        NodeState(1, 50.0, 25.0, 0.0, ()),
        NodeState(2, 50.0, 75.0, 0.0, ()),
        NodeState(3, 100.0, 50.0, 0.0, ()),
    ]

    monkeypatch.setattr(
        simulator_module,
        "create_nodes",
        lambda _cfg, _rng: list(nodes),
    )

    def fixed_packets(cfg, tick_start, _rng):
        return [
            Packet(
                packet_id=tick_start,
                source=0,
                destination=3,
                created_s=tick_start,
                size_bytes=cfg.packet_bytes,
            )
        ]

    monkeypatch.setattr(
        simulator_module,
        "generate_packets",
        fixed_packets,
    )

    def allow_forwarding(**_kwargs):
        return True

    engine = Simulator(cfg)

    # Tick 1: Node 2 has a high risk score.
    first = engine.step(
        allow_forwarding,
        {2: 0.95},
    )

    assert first.outcomes[0].route == (0, 1, 3)
    assert first.outcomes[0].delivered is True

    # Tick 2: Node 1 now has a high risk score.
    second = engine.step(
        allow_forwarding,
        {1: 0.95},
    )

    assert second.outcomes[0].route == (0, 2, 3)
    assert second.outcomes[0].delivered is True

    # The previous route must remain unchanged.
    assert first.outcomes[0].route == (0, 1, 3)
    assert first.time_s == 1
    assert second.time_s == 2