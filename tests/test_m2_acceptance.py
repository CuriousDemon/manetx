from pathlib import Path
import csv
import pytest
from common.schemas import NodeState, HopEvent
from security.feature_extraction import extract_features
ROOT = Path(__file__).resolve().parents[1] / 'data/fixtures/m2'

def read(name):
    with (ROOT / name).open(newline='', encoding='utf-8') as f:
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
