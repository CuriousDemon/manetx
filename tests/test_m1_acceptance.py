import csv
import math
import random
from pathlib import Path

import pytest

from common.schemas import NodeState
from config import SimConfig
from routing.secure_routing import find_route
from simulation.mobility import update_positions
from simulation.network import attach_neighbors, build_graph, create_nodes

ROOT = Path(__file__).resolve().parents[1] / 'data/fixtures/m1'








def read(name):
    with (ROOT / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def graph():
    return build_graph([NodeState(int(r['node_id']), float(r['x_m']), float(r['y_m']), float(r['speed_mps']), ()) for r in read('nodes.csv')], 60)

def test_graph_fixture():
    g = graph()
    assert set(g.nodes) == set(range(5))
    assert {tuple(sorted(e)) for e in g.edges} == {(int(r['u']), int(r['v'])) for r in read('expected_edges.csv')}

def test_routing_fixture():
    g = graph()
    for r in read('route_cases.csv'):
        expected = tuple(map(int, r['expected_route'].split(';'))) if r['expected_route'] else ()
        assert find_route(g, int(r['source']), int(r['destination']), {int(r['risk_node']): float(r['risk'])}, 5) == expected


def test_create_nodes():

    cfg = SimConfig()

    rng = random.Random(cfg.seed)

    nodes = create_nodes(cfg, rng)

    assert len(nodes) == cfg.num_nodes

    assert [node.node_id for node in nodes] == list(
        range(cfg.num_nodes)
    )

    for node in nodes:

        assert 0 <= node.x_m <= cfg.area_m
        assert 0 <= node.y_m <= cfg.area_m

        assert (
            cfg.min_speed_mps
            <= node.speed_mps
            <= cfg.max_speed_mps
        )

        assert node.neighbors == ()

    assert nodes == create_nodes(
        cfg,
        random.Random(cfg.seed)
    )



def test_graph_boundary():

    nodes = [
        NodeState(0, 0, 0, 0, ()),
        NodeState(1, 60, 0, 0, ()),
        NodeState(2, 0, 61, 0, ())
    ]

    g = build_graph(nodes, 60)

    # All three nodes must exist
    assert set(g.nodes) == {0, 1, 2}

    # Only nodes 0 and 1 should be connected
    assert {
        tuple(sorted(edge)) for edge in g.edges
    } == {(0, 1)}

    # Node 2 must remain isolated
    assert g.degree(2) == 0

    # No node should connect to itself
    assert all(u != v for u, v in g.edges)



def test_attach_neighbors():

    # Read the existing CSV fixture
    nodes = [
        NodeState(
            int(r['node_id']),
            float(r['x_m']),
            float(r['y_m']),
            float(r['speed_mps']),
            ()
        )
        for r in read('nodes.csv')
    ]

    # Create the network graph
    g = build_graph(nodes, 60)

    # Update the neighbors
    updated_nodes = attach_neighbors(nodes, g)

    expected = {
        0: (1, 2),
        1: (0, 2, 3),
        2: (0, 1, 3),
        3: (1, 2),
        4: ()
    }

    actual = {
        node.node_id: node.neighbors
        for node in updated_nodes
    }

    assert actual == expected

    # Verify original nodes were not modified
    assert all(
        node.neighbors == ()
        for node in nodes
    )

    # Verify other node properties remain unchanged
    for old, new in zip(nodes, updated_nodes):

        assert old.node_id == new.node_id
        assert old.x_m == new.x_m
        assert old.y_m == new.y_m
        assert old.speed_mps == new.speed_mps
        assert old is not new


def test_mobility_movement():

    cfg = SimConfig(tick_s=2)

    nodes = [
        NodeState(0, 0, 0, 10, (1,))
    ]

    waypoints = {
        0: (30.0, 40.0)
    }

    result = update_positions(
        nodes,
        waypoints,
        cfg,
        random.Random(42)
    )

    assert result[0].x_m == pytest.approx(12.0)
    assert result[0].y_m == pytest.approx(16.0)

    assert result[0].node_id == 0
    assert result[0].speed_mps == 10
    assert result[0].neighbors == (1,)

    # Original node must not change
    assert nodes == [
        NodeState(0, 0, 0, 10, (1,))
    ]

    assert result[0] is not nodes[0]

    # Existing waypoint must be preserved
    assert waypoints == {
        0: (30.0, 40.0)
    }




@pytest.mark.parametrize("speed", [5, 20])
def test_mobility_arrival(speed):

    cfg = SimConfig()

    nodes = [
        NodeState(0, 0, 0, speed, ())
    ]

    waypoints = {
        0: (3.0, 4.0)
    }

    rng = random.Random(42)

    first = update_positions(
        nodes, waypoints, cfg, rng
    )

    # Node should stop exactly at its target
    assert (
        first[0].x_m,
        first[0].y_m
    ) == (3.0, 4.0)

    # Update again after reaching the target
    second = update_positions(
        first, waypoints, cfg, rng
    )

    # A new waypoint should be generated
    assert waypoints[0] != (3.0, 4.0)

    # Movement must remain within the speed limit
    assert math.hypot(
        second[0].x_m - 3,
        second[0].y_m - 4
    ) <= speed + 1e-9



def test_mobility_stationary():

    cfg = SimConfig()

    nodes = [
        NodeState(0, 20, 30, 0, ())
    ]

    waypoints = {
        0: (100.0, 100.0)
    }

    result = update_positions(
        nodes,
        waypoints,
        cfg,
        random.Random(42)
    )

    assert result == nodes

    assert result[0] is not nodes[0]

    assert waypoints == {
        0: (100.0, 100.0)
    }


def test_mobility_seed_bounds():

    cfg = SimConfig()

    initial = [
        NodeState(0, 0, 0, 10, ()),
        NodeState(1, 500, 500, 20, ())
    ]

    def run(seed):

        rng = random.Random(seed)

        nodes = list(initial)

        waypoints = {}

        history = []

        for _ in range(300):

            previous = nodes

            nodes = update_positions(
                nodes,
                waypoints,
                cfg,
                rng
            )

            for old, new in zip(previous, nodes):

                # Check simulation area boundaries
                assert 0 <= new.x_m <= cfg.area_m
                assert 0 <= new.y_m <= cfg.area_m

                # Calculate actual distance moved
                moved = math.hypot(
                    new.x_m - old.x_m,
                    new.y_m - old.y_m
                )

                # Verify speed limit
                assert moved <= (
                    old.speed_mps * cfg.tick_s
                ) + 1e-9

            # Verify waypoint generation
            assert set(waypoints) == {0, 1}

            assert all(
                0 <= x <= cfg.area_m
                and 0 <= y <= cfg.area_m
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
        (float("inf"), 200)
    ]
)
def test_mobility_invalid_waypoint(invalid_waypoint):

    cfg = SimConfig()

    nodes = [
        NodeState(0, 499, 250, 20, ())
    ]

    waypoints = {
        0: invalid_waypoint
    }

    rng = random.Random(42)

    # Expected replacement waypoint using the same seed
    expected_rng = random.Random(42)

    expected_waypoint = (
        expected_rng.uniform(0, cfg.area_m),
        expected_rng.uniform(0, cfg.area_m)
    )

    result = update_positions(
        nodes,
        waypoints,
        cfg,
        rng
    )

    # Invalid waypoint must be replaced
    assert waypoints[0] == expected_waypoint

    # New waypoint must be within simulation bounds
    target_x, target_y = waypoints[0]

    assert 0 <= target_x <= cfg.area_m
    assert 0 <= target_y <= cfg.area_m

    # Node position must remain valid
    assert 0 <= result[0].x_m <= cfg.area_m
    assert 0 <= result[0].y_m <= cfg.area_m

    # Node must respect its movement limit
    moved = math.hypot(
        result[0].x_m - nodes[0].x_m,
        result[0].y_m - nodes[0].y_m
    )

    assert moved <= (
        nodes[0].speed_mps * cfg.tick_s
    ) + 1e-9

    # Original node must remain unchanged
    assert nodes[0].x_m == 499
    assert nodes[0].y_m == 250



@pytest.mark.parametrize(
    "waypoint",
    [
        (0, 0),
        (0, 500),
        (500, 0),
        (500, 500)
    ]
)
def test_mobility_valid_boundary_waypoint(waypoint):

    cfg = SimConfig()

    nodes = [
        NodeState(0, 250, 250, 10, ())
    ]

    waypoints = {
        0: waypoint
    }

    result = update_positions(
        nodes,
        waypoints,
        cfg,
        random.Random(42)
    )

    # Valid waypoint must not be replaced
    assert waypoints[0] == waypoint

    # Updated node must remain within bounds
    assert 0 <= result[0].x_m <= cfg.area_m
    assert 0 <= result[0].y_m <= cfg.area_m
