from simulation.network import attach_neighbors
from pathlib import Path
import csv
from common.schemas import NodeState
from simulation.network import build_graph
from routing.secure_routing import find_route
ROOT = Path(__file__).resolve().parents[1] / 'data/fixtures/m1'

import random

from config import SimConfig
from simulation.network import create_nodes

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
