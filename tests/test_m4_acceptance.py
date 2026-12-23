
from pathlib import Path
from copy import deepcopy
import csv
import json

import pytest
import app

from common.schemas import (
    PacketOutcome,
    Detection,
    Feedback,
    NodeState,
    StepResult,
)

from evaluation.metrics import network_metrics, detection_metrics
from dashboard.network_view import draw_network


ROOT = Path(__file__).resolve().parents[1] / 'data/fixtures/m4'


def read(name):
    with (ROOT / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


# ============================================================
# M4-01: NETWORK METRICS
# ============================================================

def test_network_metrics():
    o = [
        PacketOutcome(
            int(r['packet_id']),
            int(r['time_s']),
            int(r['size_bytes']),
            bool(int(r['delivered'])),
            float(r['delay_ms']) if r['delay_ms'] else None,
            r['reason'],
            tuple(map(int, r['route'].split(';'))) if r['route'] else ()
        )
        for r in read('outcomes.csv')
    ]

    actual = network_metrics(o, 5)

    expected = json.loads(
        (ROOT / 'expected_metrics.json').read_text()
    )

    for k in (
        'generated',
        'delivered',
        'pdr_pct',
        'loss_pct',
        'goodput_bps',
        'mean_delay_ms'
    ):
        assert actual[k] == pytest.approx(expected[k])


# ============================================================
# M4-02: DETECTION METRICS
# ============================================================

def test_detection_metrics():
    d = [
        Detection(
            int(r['node_id']),
            int(r['window_end_s']),
            int(r['prediction']) if r['prediction'] else None,
            float(r['risk']) if r['risk'] else None,
            r['status']
        )
        for r in read('detections.csv')
    ]

    f = [
        Feedback(
            int(r['node_id']),
            int(r['window_end_s']),
            int(r['available_s']),
            int(r['label'])
        )
        for r in read('feedback.csv')
    ]

    actual = detection_metrics(d, f)

    expected = json.loads(
        (ROOT / 'expected_metrics.json').read_text()
    )

    for k in (
        'tp',
        'fp',
        'tn',
        'fn',
        'precision',
        'recall',
        'f1',
        'fpr',
        'prediction_coverage'
    ):
        assert actual[k] == pytest.approx(expected[k])


# ============================================================
# M4-03: ZERO DENOMINATORS AND N/A DISPLAY
# ============================================================

def test_m4_03_zero_denominators_return_none_and_display_na():
    """Undefined metrics must return None and display as N/A."""

    # Network metrics with no generated packets.
    network = network_metrics([], duration_s=5)

    assert network['generated'] == 0
    assert network['delivered'] == 0
    assert network['pdr_pct'] is None
    assert network['loss_pct'] is None
    assert network['mean_delay_ms'] is None

    # Goodput is undefined when simulation duration is zero.
    zero_duration_network = network_metrics([], duration_s=0)

    assert zero_duration_network['goodput_bps'] is None

    # Detection metrics with no detections or feedback.
    detection = detection_metrics([], [])

    assert detection['tp'] == 0
    assert detection['fp'] == 0
    assert detection['tn'] == 0
    assert detection['fn'] == 0

    assert detection['precision'] is None
    assert detection['recall'] is None
    assert detection['f1'] is None
    assert detection['fpr'] is None
    assert detection['prediction_coverage'] is None

    # Undefined detection metrics must display as N/A.
    assert app.display_percentage(detection['precision']) == 'N/A'
    assert app.display_percentage(detection['recall']) == 'N/A'
    assert app.display_percentage(detection['f1']) == 'N/A'
    assert app.display_percentage(detection['fpr']) == 'N/A'
    assert app.display_percentage(
        detection['prediction_coverage']
    ) == 'N/A'

    # Undefined network metrics must display as N/A.
    assert app.display_number(network['pdr_pct'], '%') == 'N/A'
    assert app.display_number(network['loss_pct'], '%') == 'N/A'
    assert app.display_number(network['mean_delay_ms'], 'ms') == 'N/A'
    assert app.display_number(
        zero_duration_network['goodput_bps'], 'bps'
    ) == 'N/A'


# ============================================================
# M4-04: DASHBOARD SNAPSHOT AND NETWORK GRAPH
# ============================================================

def test_m4_04_dashboard_snapshot_has_three_nodes_two_edges_without_mutation():
    """Graph must match the snapshot and must not modify it."""

    nodes = (
        NodeState(
            node_id=1,
            x_m=10.0,
            y_m=20.0,
            speed_mps=1.0,
            neighbors=(2,),
        ),
        NodeState(
            node_id=2,
            x_m=30.0,
            y_m=40.0,
            speed_mps=1.0,
            neighbors=(1, 3),
        ),
        NodeState(
            node_id=3,
            x_m=50.0,
            y_m=60.0,
            speed_mps=1.0,
            neighbors=(2,),
        ),
    )

    snapshot = StepResult(
        time_s=5,
        nodes=nodes,
        edges=((1, 2), (2, 3)),
        events=(),
        outcomes=(),
    )

    # Keep a copy to verify that rendering does not mutate the snapshot.
    original_snapshot = deepcopy(snapshot)

    # Render the snapshot in the dashboard network visualization.
    figure = draw_network(snapshot, [])

    # Verify that exactly three network nodes are displayed.
    node_trace = figure.data[1]

    assert len(node_trace.x) == 3
    assert len(node_trace.y) == 3

    assert list(node_trace.text) == [
        'Node 1',
        'Node 2',
        'Node 3',
    ]

    # Verify that exactly two network edges are displayed.
    edge_trace = figure.data[0]

    assert edge_trace.mode == 'lines'
    assert edge_trace.x.count(None) == 2
    assert edge_trace.y.count(None) == 2

    # Each edge has two endpoints.
    assert sum(value is not None for value in edge_trace.x) == 4
    assert sum(value is not None for value in edge_trace.y) == 4

    # The original snapshot must remain unchanged.
    assert snapshot == original_snapshot
