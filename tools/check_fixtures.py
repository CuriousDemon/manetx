from pathlib import Path
import csv, json, math
ROOT = Path(__file__).resolve().parents[1] / 'data' / 'fixtures'

def rows(name):
    with (ROOT / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def check(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-08, abs_tol=1e-08), (a, b)
nodes = rows('m1/nodes.csv')
actual = {(int(a['node_id']), int(b['node_id'])) for i, a in enumerate(nodes) for b in nodes[i + 1:] if math.hypot(float(a['x_m']) - float(b['x_m']), float(a['y_m']) - float(b['y_m'])) <= 60}
assert actual == {(int(x['u']), int(x['v'])) for x in rows('m1/expected_edges.csv')}
print('M1 fixture: 5 edges, node 4 isolated')
h = [x for x in rows('m2/hops.csv') if x['is_relay'] == '1']
s = rows('m2/node_samples.csv')
e = rows('m2/expected_features.csv')[0]
sets = [set(x['neighbors'].split(';')) for x in s]
n = len(h)
for k, v in dict(relay_attempts=n, forwarding_ratio=sum((int(x['forwarded']) for x in h)) / n, drop_ratio=1 - sum((int(x['forwarded']) for x in h)) / n, neighbor_count=sum(map(len, sets)) / len(sets), neighbor_churn=sum((len(a ^ b) for a, b in zip(sets, sets[1:]))) / (len(sets) - 1), link_failure_rate=sum((1 - int(x['link_available']) for x in h)) / n, average_delay_ms=sum((float(x['delay_ms']) for x in h)) / n, node_speed_mps=sum((float(x['speed_mps']) for x in s)) / len(s)).items():
    check(e[k], v)
check(e['available_s'], 15)
print('M2 fixture: all eight expected features match')
for name, num in [('calibration', 80), ('stream', 40)]:
    data = rows('m3/' + name + '.csv')
    assert len(data) == num and {x['label'] for x in data} == {'0', '1'}
    assert len({(x['run_id'], x['node_id'], x['window_end_s']) for x in data}) == num
    for x in data:
        check(float(x['forwarding_ratio']) + float(x['drop_ratio']), 1)
        check(int(x['available_s']) - int(x['window_end_s']), 10)
print('M3 fixture: 80 calibration and 40 stream rows; keys and delays valid')
stream = rows('m3/stream.csv')
for r in rows('m3/retrain_schedule.csv'):
    t = int(r['time_s'])
    eligible = [x for x in stream if t-60 < int(x['window_end_s']) <= t
                and int(x['available_s']) <= t]
    assert len(eligible) == int(r['eligible_rows'])
    assert (len(eligible) >= 10 and {x['label'] for x in eligible} == {'0','1'}) == bool(int(r['refit_expected']))
print('M3 schedule: four expected boundary checks match')
o = rows('m4/outcomes.csv')
d = rows('m4/detections.csv')
f = rows('m4/feedback.csv')
expected = json.loads((ROOT / 'm4/expected_metrics.json').read_text())
delivered = [x for x in o if x['delivered'] == '1']
labels = {(x['node_id'], x['window_end_s']): int(x['label']) for x in f}
pairs = [(int(x['prediction']), labels[x['node_id'], x['window_end_s']]) for x in d if x['prediction'] != '']
tp = pairs.count((1, 1))
fp = pairs.count((1, 0))
tn = pairs.count((0, 0))
fn = pairs.count((0, 1))
actual = dict(generated=len(o), delivered=len(delivered), pdr_pct=100 * len(delivered) / len(o), loss_pct=100 * (len(o) - len(delivered)) / len(o), goodput_bps=8 * sum((int(x['size_bytes']) for x in delivered)) / 5, mean_delay_ms=sum((float(x['delay_ms']) for x in delivered)) / len(delivered), tp=tp, fp=fp, tn=tn, fn=fn, precision=tp / (tp + fp), recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn), fpr=fp / (fp + tn), prediction_coverage=len(pairs) / len(d))
for k, v in actual.items():
    check(expected[k], v)
print('M4 fixture: all 15 expected metrics match')
print('PASS: fixture consistency only; production modules not tested.')
