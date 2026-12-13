from pathlib import Path
import csv
from common.schemas import NodeState
from simulation.network import build_graph
from routing.secure_routing import find_route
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
