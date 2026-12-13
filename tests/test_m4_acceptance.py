from pathlib import Path
import csv, json
import pytest
from common.schemas import PacketOutcome, Detection, Feedback
from evaluation.metrics import network_metrics, detection_metrics
ROOT = Path(__file__).resolve().parents[1] / 'data/fixtures/m4'

def read(name):
    with (ROOT / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def test_network_metrics():
    o = [PacketOutcome(int(r['packet_id']), int(r['time_s']), int(r['size_bytes']), bool(int(r['delivered'])), float(r['delay_ms']) if r['delay_ms'] else None, r['reason'], tuple(map(int, r['route'].split(';'))) if r['route'] else ()) for r in read('outcomes.csv')]
    actual = network_metrics(o, 5)
    expected = json.loads((ROOT / 'expected_metrics.json').read_text())
    for k in ('generated', 'delivered', 'pdr_pct', 'loss_pct', 'goodput_bps', 'mean_delay_ms'):
        assert actual[k] == pytest.approx(expected[k])

def test_detection_metrics():
    d = [Detection(int(r['node_id']), int(r['window_end_s']), int(r['prediction']) if r['prediction'] else None, float(r['risk']) if r['risk'] else None, r['status']) for r in read('detections.csv')]
    f = [Feedback(int(r['node_id']), int(r['window_end_s']), int(r['available_s']), int(r['label'])) for r in read('feedback.csv')]
    actual = detection_metrics(d, f)
    expected = json.loads((ROOT / 'expected_metrics.json').read_text())
    for k in ('tp', 'fp', 'tn', 'fn', 'precision', 'recall', 'f1', 'fpr', 'prediction_coverage'):
        assert actual[k] == pytest.approx(expected[k])
