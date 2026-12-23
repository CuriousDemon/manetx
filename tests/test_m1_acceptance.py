import csv
import math
import random
from pathlib import Path

import networkx as nx
import pytest

from common.schemas import NodeState, Packet, StepResult
from config import SimConfig
from routing.secure_routing import find_route
from simulation.mobility import update_positions
from simulation.network import (
    attach_neighbors,
    build_graph,
    create_nodes,
)
from simulation.packet import generate_packets, transmit_packet
from simulation.simulator import Simulator

ROOT = Path(__file__).resolve().parents[1] / "data/fixtures/m1"


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def graph():
    return build_graph(
        [
            NodeState(
                int(r["node_id"]),
                float(r["x_m"]),
                float(r["y_m"]),
                float(r["speed_mps"]),
                (),
            )
            for r in read("nodes.csv")
        ],
        60,
    )


def test_graph_fixture():
    g = graph()
    assert set(g.nodes) == set(range(5))
    assert {tuple(sorted(e)) for e in g.edges} == {
        (int(r["u"]), int(r["v"])) for r in read("expected_edges.csv")
    }


def test_routing_fixture():
    g = graph()
    for r in read("route_cases.csv"):
        expected = (
            tuple(map(int, r["expected_route"].split(";")))
            if r["expected_route"]
            else ()
        )
        assert (
            find_route(
                g,
                int(r["source"]),
                int(r["destination"]),
                {int(r["risk_node"]): float(r["risk"])},
                5,
            )
            == expected
        )


def test_create_nodes():

    cfg = SimConfig()

    rng = random.Random(cfg.seed)

    nodes = create_nodes(cfg, rng)

    assert len(nodes) == cfg.num_nodes

    assert [node.node_id for node in nodes] == list(range(cfg.num_nodes))

    for node in nodes:
        assert 0 <= node.x_m <= cfg.area_m
        assert 0 <= node.y_m <= cfg.area_m

        assert cfg.min_speed_mps <= node.speed_mps <= cfg.max_speed_mps

        assert node.neighbors == ()

    assert nodes == create_nodes(cfg, random.Random(cfg.seed))


def test_graph_boundary():

    nodes = [
        NodeState(0, 0, 0, 0, ()),
        NodeState(1, 60, 0, 0, ()),
        NodeState(2, 0, 61, 0, ()),
    ]

    g = build_graph(nodes, 60)

    # All three nodes must exist
    assert set(g.nodes) == {0, 1, 2}

    # Only nodes 0 and 1 should be connected
    assert {tuple(sorted(edge)) for edge in g.edges} == {(0, 1)}

    # Node 2 must remain isolated
    assert g.degree(2) == 0

    # No node should connect to itself
    assert all(u != v for u, v in g.edges)


def test_attach_neighbors():

    # Read the existing CSV fixture
    nodes = [
        NodeState(
            int(r["node_id"]),
            float(r["x_m"]),
            float(r["y_m"]),
            float(r["speed_mps"]),
            (),
        )
        for r in read("nodes.csv")
    ]

    # Create the network graph
    g = build_graph(nodes, 60)

    # Update the neighbors
    updated_nodes = attach_neighbors(nodes, g)

    expected = {0: (1, 2), 1: (0, 2, 3), 2: (0, 1, 3), 3: (1, 2), 4: ()}

    actual = {node.node_id: node.neighbors for node in updated_nodes}

    assert actual == expected

    # Verify original nodes were not modified
    assert all(node.neighbors == () for node in nodes)

    # Verify other node properties remain unchanged
    for old, new in zip(nodes, updated_nodes):
        assert old.node_id == new.node_id
        assert old.x_m == new.x_m
        assert old.y_m == new.y_m
        assert old.speed_mps == new.speed_mps
        assert old is not new


def test_mobility_movement():

    cfg = SimConfig(tick_s=2)

    nodes = [NodeState(0, 0, 0, 10, (1,))]

    waypoints = {0: (30.0, 40.0)}

    result = update_positions(nodes, waypoints, cfg, random.Random(42))

    assert result[0].x_m == pytest.approx(12.0)
    assert result[0].y_m == pytest.approx(16.0)

    assert result[0].node_id == 0
    assert result[0].speed_mps == 10
    assert result[0].neighbors == (1,)

    # Original node must not change
    assert nodes == [NodeState(0, 0, 0, 10, (1,))]

    assert result[0] is not nodes[0]

    # Existing waypoint must be preserved
    assert waypoints == {0: (30.0, 40.0)}


@pytest.mark.parametrize("speed", [5, 20])
def test_mobility_arrival(speed):

    cfg = SimConfig()

    nodes = [NodeState(0, 0, 0, speed, ())]

    waypoints = {0: (3.0, 4.0)}

    rng = random.Random(42)

    first = update_positions(nodes, waypoints, cfg, rng)

    # Node should stop exactly at its target
    assert (first[0].x_m, first[0].y_m) == (3.0, 4.0)

    # Update again after reaching the target
    second = update_positions(first, waypoints, cfg, rng)

    # A new waypoint should be generated
    assert waypoints[0] != (3.0, 4.0)

    # Movement must remain within the speed limit
    assert math.hypot(second[0].x_m - 3, second[0].y_m - 4) <= speed + 1e-9


def test_mobility_stationary():

    cfg = SimConfig()

    nodes = [NodeState(0, 20, 30, 0, ())]

    waypoints = {0: (100.0, 100.0)}

    result = update_positions(nodes, waypoints, cfg, random.Random(42))

    assert result == nodes

    assert result[0] is not nodes[0]

    assert waypoints == {0: (100.0, 100.0)}


def test_mobility_seed_bounds():

    cfg = SimConfig()

    initial = [NodeState(0, 0, 0, 10, ()), NodeState(1, 500, 500, 20, ())]

    def run(seed):

        rng = random.Random(seed)

        nodes = list(initial)

        waypoints = {}

        history = []

        for _ in range(300):
            previous = nodes

            nodes = update_positions(nodes, waypoints, cfg, rng)

            for old, new in zip(previous, nodes):
                # Check simulation area boundaries
                assert 0 <= new.x_m <= cfg.area_m
                assert 0 <= new.y_m <= cfg.area_m

                # Calculate actual distance moved
                moved = math.hypot(new.x_m - old.x_m, new.y_m - old.y_m)

                # Verify speed limit
                assert moved <= (old.speed_mps * cfg.tick_s) + 1e-9

            # Verify waypoint generation
            assert set(waypoints) == {0, 1}

            assert all(
                0 <= x <= cfg.area_m and 0 <= y <= cfg.area_m
                for x, y in waypoints.values()
            )

            history.append(tuple(nodes))

        return history

    # Identical seeds must produce identical results
    assert run(42) == run(42)

    # Different seeds should produce different results
    assert run(42) != run(43)


@pytest.mark.parametrize(
    "invalid_waypoint",
    [
        None,
        (600, 250),
        (-10, 200),
        (200, 600),
        (200, -10),
        (100,),
        (100, 200, 300),
        ("abc", 200),
        100,
        (float("nan"), 200),
        (float("inf"), 200),
    ],
)
def test_mobility_invalid_waypoint(invalid_waypoint):

    cfg = SimConfig()

    nodes = [NodeState(0, 499, 250, 20, ())]

    waypoints = {0: invalid_waypoint}

    rng = random.Random(42)

    # Expected replacement waypoint using the same seed
    expected_rng = random.Random(42)

    expected_waypoint = (
        expected_rng.uniform(0, cfg.area_m),
        expected_rng.uniform(0, cfg.area_m),
    )

    result = update_positions(nodes, waypoints, cfg, rng)

    # Invalid waypoint must be replaced
    assert waypoints[0] == expected_waypoint

    # New waypoint must be within simulation bounds
    target_x, target_y = waypoints[0]

    assert 0 <= target_x <= cfg.area_m
    assert 0 <= target_y <= cfg.area_m

    # Node position must remain valid
    result = update_positions(nodes, waypoints, cfg, rng)

    assert 0 <= result[0].x_m <= cfg.area_m
    assert 0 <= result[0].y_m <= cfg.area_m

    # Node must respect its movement limit
    moved = math.hypot(result[0].x_m - nodes[0].x_m, result[0].y_m - nodes[0].y_m)

    assert moved <= (nodes[0].speed_mps * cfg.tick_s) + 1e-9

    # Original node must remain unchanged
    assert nodes[0].x_m == 499
    assert nodes[0].y_m == 250


@pytest.mark.parametrize("waypoint", [(0, 0), (0, 500), (500, 0), (500, 500)])
def test_mobility_valid_boundary_waypoint(waypoint):

    cfg = SimConfig()

    nodes = [NodeState(0, 250, 250, 10, ())]

    waypoints = {0: waypoint}

    result = update_positions(nodes, waypoints, cfg, random.Random(42))

    # Valid waypoint must not be replaced
    assert waypoints[0] == waypoint

    # Updated node must remain within bounds
    assert 0 <= result[0].x_m <= cfg.area_m
    assert 0 <= result[0].y_m <= cfg.area_m


def _packet_test_graph():
    return nx.Graph([(0, 1), (1, 2)])


def _packet_test_data():
    return Packet(
        packet_id=10,
        source=0,
        destination=2,
        created_s=7,
        size_bytes=512,
    )


def _allow_forwarding(node_id, packet, time_s):
    return True


def _high_loss_draw(packet_id, from_node, to_node, time_s):
    return 0.9


def test_packet_generation():
    cfg = SimConfig()
    packets = generate_packets(cfg, 0, random.Random(42))

    assert len(packets) == cfg.packets_per_tick

    assert [p.packet_id for p in packets] == list(range(cfg.packets_per_tick))

    for packet in packets:
        assert packet.source != packet.destination
        assert 0 <= packet.source < cfg.num_nodes
        assert 0 <= packet.destination < cfg.num_nodes
        assert packet.created_s == 0
        assert packet.size_bytes == cfg.packet_bytes


def test_packet_unique_ids():
    cfg = SimConfig()
    rng = random.Random(42)

    first = generate_packets(cfg, 0, rng)
    second = generate_packets(cfg, cfg.tick_s, rng)

    ids = [p.packet_id for p in first + second]

    assert len(ids) == 40
    assert len(set(ids)) == 40
    assert ids == list(range(40))


def test_packet_seed_reproducibility():
    cfg = SimConfig()

    first = generate_packets(cfg, 0, random.Random(42))
    second = generate_packets(cfg, 0, random.Random(42))

    assert first == second


def test_packet_benign_chain():
    cfg = SimConfig()
    packet = _packet_test_data()
    graph = _packet_test_graph()

    events, outcome = transmit_packet(
        packet,
        (0, 1, 2),
        graph,
        _allow_forwarding,
        _high_loss_draw,
        cfg,
    )

    assert len(events) == 2
    assert events[0].is_relay is False
    assert events[1].is_relay is True

    assert all(event.forwarded for event in events)
    assert all(event.link_available for event in events)

    assert all(event.time_s == packet.created_s for event in events)

    assert outcome.delivered is True
    assert outcome.delay_ms == 10.0
    assert outcome.reason == "delivered"
    assert outcome.packet_id == packet.packet_id
    assert outcome.time_s == packet.created_s
    assert outcome.size_bytes == packet.size_bytes
    assert outcome.route == (0, 1, 2)


def test_packet_rejected_relay():
    cfg = SimConfig()
    packet = _packet_test_data()
    graph = _packet_test_graph()

    calls = []

    def reject_relay(node_id, packet, time_s):
        calls.append(node_id)
        return False

    events, outcome = transmit_packet(
        packet,
        (0, 1, 2),
        graph,
        reject_relay,
        _high_loss_draw,
        cfg,
    )

    assert calls == [1]
    assert len(events) == 2

    assert events[0].forwarded is True
    assert events[1].forwarded is False
    assert events[1].link_available is True

    assert outcome.delivered is False
    assert outcome.delay_ms is None
    assert outcome.reason == "hop_failed"


def test_packet_no_route():
    cfg = SimConfig()
    packet = _packet_test_data()
    graph = _packet_test_graph()

    events, outcome = transmit_packet(
        packet,
        (),
        graph,
        _allow_forwarding,
        _high_loss_draw,
        cfg,
    )

    assert events == []
    assert outcome.delivered is False
    assert outcome.delay_ms is None
    assert outcome.reason == "no_route"
    assert outcome.route == ()


def test_packet_missing_link():
    cfg = SimConfig()
    packet = _packet_test_data()

    # Create a network with a missing second link.
    graph = nx.Graph()
    graph.add_nodes_from([0, 1, 2])
    graph.add_edge(0, 1)

    events, outcome = transmit_packet(
        packet,
        (0, 1, 2),
        graph,
        _allow_forwarding,
        _high_loss_draw,
        cfg,
    )

    # Exactly two hops must be attempted.
    assert len(events) == 2

    # Verify the first successful hop.
    assert events[0].from_node == 0
    assert events[0].to_node == 1
    assert events[0].is_relay is False
    assert events[0].link_available is True
    assert events[0].forwarded is True
    assert events[0].delay_ms == cfg.hop_delay_ms

    # Verify the failed second hop.
    assert events[1].from_node == 1
    assert events[1].to_node == 2
    assert events[1].is_relay is True
    assert events[1].link_available is False
    assert events[1].forwarded is False

    # Failed attempts retain the modeled hop delay.
    assert events[1].delay_ms == cfg.hop_delay_ms

    # Verify the final unsuccessful packet outcome.
    assert outcome.delivered is False
    assert outcome.reason == "hop_failed"
    assert outcome.delay_ms is None
    assert outcome.route == (0, 1, 2)


def test_packet_normal_loss():
    cfg = SimConfig(normal_loss=0.05)
    packet = _packet_test_data()
    graph = _packet_test_graph()

    def low_draw(packet_id, from_node, to_node, time_s):
        return 0.01

    events, outcome = transmit_packet(
        packet,
        (0, 1, 2),
        graph,
        _allow_forwarding,
        low_draw,
        cfg,
    )

    assert len(events) == 1
    assert events[0].link_available is True
    assert events[0].forwarded is False

    assert outcome.delivered is False
    assert outcome.reason == "hop_failed"


def test_packet_direct_delivery():
    cfg = SimConfig()
    packet = _packet_test_data()
    graph = nx.Graph([(0, 2)])

    def unexpected_attack(node_id, packet, time_s):
        pytest.fail("Attack policy must not run at source")

    events, outcome = transmit_packet(
        packet,
        (0, 2),
        graph,
        unexpected_attack,
        _high_loss_draw,
        cfg,
    )

    assert len(events) == 1
    assert events[0].is_relay is False

    assert outcome.delivered is True
    assert outcome.delay_ms == 5.0


@pytest.mark.parametrize("num_nodes", [0, 1])
def test_packet_invalid_node_count(num_nodes):
    cfg = SimConfig(num_nodes=num_nodes)

    with pytest.raises(
        ValueError,
        match="At least two nodes are required",
    ):
        generate_packets(cfg, 0, random.Random(42))


def test_packet_minimum_node_count():
    cfg = SimConfig(num_nodes=2)

    packets = generate_packets(cfg, 0, random.Random(42))

    assert len(packets) == cfg.packets_per_tick

    for packet in packets:
        assert {packet.source, packet.destination} == {0, 1}


def _routing_test_graph():
    """Return a graph with a short path and a longer alternative."""
    return nx.Graph(
        [
            (0, 1),
            (1, 3),
            (0, 2),
            (2, 4),
            (4, 3),
        ]
    )


def test_routing_shortest_path():
    graph = _routing_test_graph()

    route = find_route(
        graph,
        source=0,
        destination=3,
        risks={},
        penalty=5.0,
    )

    assert route == (0, 1, 3)
    assert isinstance(route, tuple)


def test_routing_risk_aware_detour():
    graph = _routing_test_graph()

    route = find_route(
        graph,
        source=0,
        destination=3,
        risks={1: 0.9},
        penalty=5.0,
    )

    assert route == (0, 2, 4, 3)


def test_routing_zero_penalty():
    graph = _routing_test_graph()

    route = find_route(
        graph,
        source=0,
        destination=3,
        risks={1: 1.0},
        penalty=0.0,
    )

    assert route == (0, 1, 3)


def test_routing_endpoint_risks():
    graph = _routing_test_graph()

    route = find_route(
        graph,
        source=0,
        destination=3,
        risks={0: 1.0, 3: 1.0},
        penalty=5.0,
    )

    assert route == (0, 1, 3)


def test_routing_no_path():
    graph = nx.Graph()
    graph.add_nodes_from([0, 1, 2])
    graph.add_edge(0, 1)

    route = find_route(
        graph,
        source=0,
        destination=2,
        risks={},
        penalty=5.0,
    )

    assert route == ()


@pytest.mark.parametrize(
    "source, destination",
    [
        (99, 3),
        (0, 99),
        (99, 99),
    ],
)
def test_routing_missing_endpoint(source, destination):
    graph = _routing_test_graph()

    route = find_route(
        graph,
        source=source,
        destination=destination,
        risks={},
        penalty=5.0,
    )

    assert route == ()


def test_routing_self_route():
    graph = _routing_test_graph()

    route = find_route(
        graph,
        source=0,
        destination=0,
        risks={},
        penalty=5.0,
    )

    assert route == (0,)


def test_routing_only_risky_path():
    graph = nx.Graph(
        [
            (0, 1),
            (1, 2),
        ]
    )

    route = find_route(
        graph,
        source=0,
        destination=2,
        risks={1: 1.0},
        penalty=5.0,
    )

    assert route == (0, 1, 2)


def test_routing_no_route_outcome():
    cfg = SimConfig()
    packet = _packet_test_data()

    graph = nx.Graph()
    graph.add_nodes_from([0, 1, 2])
    graph.add_edge(0, 1)

    route = find_route(
        graph,
        source=packet.source,
        destination=packet.destination,
        risks={},
        penalty=cfg.risk_penalty,
    )

    assert route == ()

    events, outcome = transmit_packet(
        packet,
        route,
        graph,
        _allow_forwarding,
        _high_loss_draw,
        cfg,
    )

    assert events == []
    assert outcome.delivered is False
    assert outcome.delay_ms is None
    assert outcome.reason == "no_route"
    assert outcome.route == ()
    assert outcome.packet_id == packet.packet_id


def test_routing_inputs_unchanged():
    graph = _routing_test_graph()
    risks = {1: 0.9}

    original_graph = graph.copy()
    original_risks = risks.copy()

    find_route(
        graph,
        source=0,
        destination=3,
        risks=risks,
        penalty=5.0,
    )

    assert list(graph.nodes) == list(original_graph.nodes)

    assert list(graph.edges(data=True)) == list(original_graph.edges(data=True))

    assert risks == original_risks


@pytest.mark.parametrize(
    "penalty",
    [-1.0, float("nan"), float("inf")],
)
def test_routing_invalid_penalty(penalty):
    graph = _routing_test_graph()

    with pytest.raises(ValueError, match="Penalty"):
        find_route(graph, 0, 3, {}, penalty)


@pytest.mark.parametrize(
    "risk",
    [-0.5, 1.5, float("nan"), float("inf")],
)
def test_routing_invalid_risk(risk):
    graph = _routing_test_graph()

    with pytest.raises(ValueError, match="Risk scores"):
        find_route(graph, 0, 3, {1: risk}, 5.0)



def _sim_allow_forwarding(node_id, packet, time_s):
    """Simulate a benign forwarding policy."""
    return True


def test_simulator_snapshot():
    """Verify the first snapshot and its network topology."""
    cfg = SimConfig()
    engine = Simulator(cfg)

    result = engine.step(_sim_allow_forwarding, {})

    assert isinstance(result, StepResult)
    assert result.time_s == cfg.tick_s

    assert isinstance(result.nodes, tuple)
    assert isinstance(result.edges, tuple)
    assert isinstance(result.events, tuple)
    assert isinstance(result.outcomes, tuple)

    assert len(result.nodes) == cfg.num_nodes
    assert len(result.outcomes) == cfg.packets_per_tick

    assert {node.node_id for node in result.nodes} == set(
        range(cfg.num_nodes)
    )

    # Every node must remain inside the simulation area.
    for node in result.nodes:
        assert 0 <= node.x_m <= cfg.area_m
        assert 0 <= node.y_m <= cfg.area_m

    # Independently calculate the expected communication links.
    expected_edges = set()

    for index, node in enumerate(result.nodes):
        for other in result.nodes[index + 1:]:
            distance = math.hypot(
                node.x_m - other.x_m,
                node.y_m - other.y_m,
            )

            if distance <= cfg.range_m:
                expected_edges.add(
                    tuple(sorted((node.node_id, other.node_id)))
                )

    assert result.edges == tuple(sorted(expected_edges))

    # Verify that node neighbors match the current graph.
    for node in result.nodes:
        neighbors = []

        for u, v in result.edges:
            if u == node.node_id:
                neighbors.append(v)
            elif v == node.node_id:
                neighbors.append(u)

        assert node.neighbors == tuple(sorted(neighbors))

    assert all(event.time_s == 0 for event in result.events)

    assert all(
        outcome.time_s == 0 for outcome in result.outcomes
    )


def test_simulator_tick_accounting():
    """M1-08: verify 300 ticks and 6000 unique packet outcomes."""
    cfg = SimConfig()
    engine = Simulator(cfg)

    total_ticks = 0
    packet_ids = []

    for tick_start in range(0, cfg.duration_s, cfg.tick_s):
        result = engine.step(_sim_allow_forwarding, {})

        total_ticks += 1

        assert result.time_s == tick_start + cfg.tick_s

        assert len(result.outcomes) == cfg.packets_per_tick

        for event in result.events:
            assert event.time_s == tick_start

        for outcome in result.outcomes:
            assert outcome.time_s == tick_start

            assert outcome.reason in {
                "delivered",
                "no_route",
                "hop_failed",
            }

            if not outcome.delivered:
                assert outcome.delay_ms is None

            packet_ids.append(outcome.packet_id)

    assert total_ticks == 300
    assert len(packet_ids) == 6000
    assert len(set(packet_ids)) == 6000
    assert packet_ids == list(range(6000))

    with pytest.raises(StopIteration):
        engine.step(_sim_allow_forwarding, {})


def test_simulator_seed_reproducibility():
    """Identical configurations must produce identical snapshots."""
    cfg = SimConfig(
        num_nodes=20,
        duration_s=10,
    )

    engine_a = Simulator(cfg)
    engine_b = Simulator(cfg)

    risks = {1: 0.95, 2: 0.80}
    original_risks = risks.copy()

    for _ in range(10):
        result_a = engine_a.step(
            _sim_allow_forwarding, risks
        )
        result_b = engine_b.step(
            _sim_allow_forwarding, risks
        )

        assert result_a == result_b

    assert risks == original_risks


def test_simulator_multiple_second_ticks():
    """Verify clock behavior with a non-default tick duration."""
    cfg = SimConfig(
        duration_s=6,
        tick_s=2,
        packets_per_tick=3,
    )

    engine = Simulator(cfg)
    packet_ids = []

    for tick_start in (0, 2, 4):
        result = engine.step(_sim_allow_forwarding, {})

        assert result.time_s == tick_start + 2

        assert len(result.outcomes) == 3

        assert all(
            event.time_s == tick_start
            for event in result.events
        )

        assert all(
            outcome.time_s == tick_start
            for outcome in result.outcomes
        )

        packet_ids.extend(
            outcome.packet_id
            for outcome in result.outcomes
        )

    assert packet_ids == list(range(9))

    with pytest.raises(StopIteration):
        engine.step(_sim_allow_forwarding, {})


def test_simulator_risk_and_attack_callback(monkeypatch):
    """Verify routing and transmission through the real engine."""
    cfg = SimConfig(
        num_nodes=5,
        range_m=60.0,
        duration_s=1,
        packets_per_tick=2,
        min_speed_mps=0.0,
        max_speed_mps=0.0,
        normal_loss=0.0,
    )

    # Use the same topology as the handbook's M1 fixture.
    nodes = [
        NodeState(0, 0.0, 50.0, 0.0, ()),
        NodeState(1, 50.0, 25.0, 0.0, ()),
        NodeState(2, 50.0, 75.0, 0.0, ()),
        NodeState(3, 100.0, 50.0, 0.0, ()),
        NodeState(4, 200.0, 200.0, 0.0, ()),
    ]

    packets = [
        Packet(0, 0, 3, 0, cfg.packet_bytes),
        Packet(1, 0, 4, 0, cfg.packet_bytes),
    ]

    # Replace only random inputs, not the production routing logic.
    monkeypatch.setattr(
        "simulation.simulator.create_nodes",
        lambda cfg, rng: list(nodes),
    )

    monkeypatch.setattr(
        "simulation.simulator.generate_packets",
        lambda cfg, tick_start, rng: list(packets),
    )

    risks = {1: 0.95}

    benign_engine = Simulator(cfg)

    benign_result = benign_engine.step(
        _sim_allow_forwarding,
        risks,
    )

    assert len(benign_result.outcomes) == 2

    assert benign_result.outcomes[0].route == (0, 2, 3)
    assert benign_result.outcomes[0].delivered is True
    assert benign_result.outcomes[0].delay_ms == 10.0

    assert benign_result.outcomes[1].reason == "no_route"
    assert benign_result.outcomes[1].route == ()
    assert benign_result.outcomes[1].delay_ms is None

    assert len(benign_result.events) == 2

    callback_calls = []

    def reject_relay(node_id, packet, time_s):
        callback_calls.append(
            (node_id, packet.packet_id, time_s)
        )
        return False

    rejecting_engine = Simulator(cfg)

    rejected_result = rejecting_engine.step(
        reject_relay,
        risks,
    )

    assert callback_calls == [(2, 0, 0)]

    assert len(rejected_result.events) == 2

    assert rejected_result.events[0].forwarded is True
    assert rejected_result.events[1].forwarded is False

    assert rejected_result.outcomes[0].delivered is False
    assert rejected_result.outcomes[0].reason == "hop_failed"
    assert rejected_result.outcomes[0].delay_ms is None

    assert rejected_result.outcomes[1].reason == "no_route"


@pytest.mark.parametrize(
    ("normal_loss", "delivered", "reason"),
    [
        (0.0, True, "delivered"),
        (1.0, False, "hop_failed"),
    ],
)
def test_simulator_normal_loss(
    normal_loss,
    delivered,
    reason,
):
    """Verify ordinary loss independently of malicious behavior."""
    cfg = SimConfig(
        num_nodes=2,
        range_m=1000.0,
        duration_s=1,
        packets_per_tick=5,
        normal_loss=normal_loss,
    )

    engine = Simulator(cfg)
    result = engine.step(_sim_allow_forwarding, {})

    assert len(result.outcomes) == 5
    assert len(result.events) == 5

    for outcome in result.outcomes:
        assert outcome.delivered is delivered
        assert outcome.reason == reason


def test_simulator_rng_independence(monkeypatch):
    """Verify mobility, traffic and ordinary-loss reproducibility."""
    cfg = SimConfig(
        duration_s=10,
        num_nodes=20,
        normal_loss=0.05,
        seed=42,
    )

    engine_a = Simulator(cfg)
    engine_b = Simulator(cfg)

    captured_traffic = []

    # Record actual ordinary-loss draws from each simulator.
    loss_draws = {
        engine_a: {},
        engine_b: {},
    }

    original_loss_draw = Simulator._normal_loss_draw

    def capture_loss_draw(
        self, packet_id, from_node, to_node, time_s
    ):
        value = original_loss_draw(
            self,
            packet_id,
            from_node,
            to_node,
            time_s,
        )

        key = (packet_id, from_node, to_node, time_s)
        loss_draws[self][key] = value

        return value

    monkeypatch.setattr(
        Simulator,
        "_normal_loss_draw",
        capture_loss_draw,
    )

    def capture_packets(cfg, tick_start, rng):
        packets = generate_packets(cfg, tick_start, rng)

        captured_traffic.append(
            tuple(
                (packet.packet_id, packet.source, packet.destination)
                for packet in packets
            )
        )

        return packets

    monkeypatch.setattr(
        "simulation.simulator.generate_packets",
        capture_packets,
    )

    def reject_forwarding(node_id, packet, time_s):
        return False

    for _ in range(10):
        captured_traffic.clear()

        result_a = engine_a.step(
            _sim_allow_forwarding,
            {},
        )

        result_b = engine_b.step(
            reject_forwarding,
            {1: 0.95, 2: 0.90},
        )

        # Mobility and topology must remain identical.
        assert result_a.nodes == result_b.nodes
        assert result_a.edges == result_b.edges

        # Generated packet IDs and endpoints must remain identical.
        assert len(captured_traffic) == 2
        assert len(captured_traffic[0]) == cfg.packets_per_tick
        assert captured_traffic[0] == captured_traffic[1]

        # Every generated packet must receive an outcome.
        assert [
            outcome.packet_id
            for outcome in result_a.outcomes
        ] == [
            packet[0] for packet in captured_traffic[0]
        ]

        assert [
            outcome.packet_id
            for outcome in result_b.outcomes
        ] == [
            packet[0] for packet in captured_traffic[1]
        ]

    # Compare random draws for matching attempted hops.
    shared_hops = (
        loss_draws[engine_a].keys()
        & loss_draws[engine_b].keys()
    )

    # Prevent the test from passing with no shared hops.
    assert shared_hops

    for hop in shared_hops:
        assert loss_draws[engine_a][hop] == loss_draws[engine_b][hop]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_nodes": 1},
        {"tick_s": 0},
        {"tick_s": -1},
        {"duration_s": 0},
        {"duration_s": 5, "tick_s": 2},
        {"packets_per_tick": 0},
        {"normal_loss": -0.1},
        {"normal_loss": 1.1},
        {"normal_loss": float("nan")},
    ],
)
def test_simulator_invalid_config(kwargs):
    """Reject configurations that break simulation invariants."""
    cfg = SimConfig(**kwargs)

    with pytest.raises(ValueError):
        Simulator(cfg)


def test_simulator_dynamic_topology_snapshot(monkeypatch):
    """Verify dynamic link removal and historical snapshot stability."""
    cfg = SimConfig(
        num_nodes=2,
        area_m=500.0,
        range_m=60.0,
        duration_s=2,
        tick_s=1,
        packets_per_tick=1,
        min_speed_mps=0.0,
        max_speed_mps=20.0,
        normal_loss=0.0,
    )

    # Node 0 remains stationary.
    # Node 1 moves away at 20 metres per second.
    initial_nodes = [
        NodeState(0, 0.0, 0.0, 0.0, ()),
        NodeState(1, 30.0, 0.0, 20.0, ()),
    ]

    monkeypatch.setattr(
        "simulation.simulator.create_nodes",
        lambda cfg, rng: list(initial_nodes),
    )

    def move_to_fixed_waypoint(nodes, waypoints, cfg, rng):
        # Control the waypoint while using real mobility logic.
        waypoints[1] = (100.0, 0.0)

        return update_positions(
            nodes,
            waypoints,
            cfg,
            rng,
        )

    monkeypatch.setattr(
        "simulation.simulator.update_positions",
        move_to_fixed_waypoint,
    )

    engine = Simulator(cfg)

    # First tick: nodes are 50 metres apart.
    first = engine.step(
        _sim_allow_forwarding,
        {},
    )

    assert first.time_s == 1
    assert first.edges == ((0, 1),)

    assert first.nodes[1].x_m == pytest.approx(50.0)
    assert first.nodes[0].neighbors == (1,)
    assert first.nodes[1].neighbors == (0,)

    assert len(first.events) == 1
    assert len(first.outcomes) == 1

    assert first.outcomes[0].delivered is True
    assert first.outcomes[0].reason == "delivered"

    # Second tick: nodes are 70 metres apart.
    second = engine.step(
        _sim_allow_forwarding,
        {},
    )

    assert second.time_s == 2
    assert second.edges == ()

    assert second.nodes[1].x_m == pytest.approx(70.0)
    assert second.nodes[0].neighbors == ()
    assert second.nodes[1].neighbors == ()

    assert second.events == ()
    assert len(second.outcomes) == 1

    assert second.outcomes[0].delivered is False
    assert second.outcomes[0].reason == "no_route"
    assert second.outcomes[0].route == ()
    assert second.outcomes[0].delay_ms is None

    # The earlier snapshot must not be changed by later ticks.
    assert first.nodes[1].x_m == pytest.approx(50.0)
    assert first.edges == ((0, 1),)
    assert first.nodes[0].neighbors == (1,)
    assert first.nodes[1].neighbors == (0,)
    assert first.outcomes[0].delivered is True

    # Simulation must stop after the configured duration.
    with pytest.raises(StopIteration):
        engine.step(_sim_allow_forwarding, {})