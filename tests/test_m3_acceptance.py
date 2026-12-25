import csv
from pathlib import Path

from common.schemas import FEATURE_KEYS, Observation
from config import SimConfig
from ml.preprocessing import feature_vector
from ml.trust_manager import to_detection

ROOT = Path(__file__).resolve().parents[1] / 'data/fixtures/m3'

def read(name):
    with (ROOT / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def obs():
    r = read('calibration.csv')[0]
    return Observation(int(r['node_id']), int(r['window_end_s']), {k: float(r[k]) for k in FEATURE_KEYS})

def test_feature_order():
    x = obs()
    assert list(feature_vector(x)) == [x.features[k] for k in FEATURE_KEYS]

def test_risk_boundaries():
    for r in read('risk_cases.csv'):

        risk = float(r['risk']) if r['risk'] else None

        result = to_detection(obs(), risk, SimConfig())

        assert result.status == r['status']

        assert result.prediction == (
            int(r['prediction']) if r['prediction'] else None
        )

        assert result.risk == risk

        if result.risk is not None:
            assert 0.0 <= result.risk <= 1.0

from dataclasses import replace

import pytest

from common.schemas import Feedback
from ml.adaptive_model import AdaptiveDetector
from ml.detector import create_detector
from ml.train import train_static


def pairs(name):
    return [(Observation(int(r['node_id']), int(r['window_end_s']),
                         {k: float(r[k]) for k in FEATURE_KEYS}),
             Feedback(int(r['node_id']), int(r['window_end_s']),
                      int(r['available_s']), int(r['label']))) for r in read(name)]


def test_invalid_features():
    o = obs()

    missing_feature = dict(o.features)
    del missing_feature['drop_ratio']

    for bad in (
        {},
        missing_feature,
        dict(o.features, label=1),
        dict(o.features, drop_ratio=float('nan')),
        dict(o.features, drop_ratio=float('inf')),
        dict(o.features, drop_ratio=float('-inf'))
    ):
        with pytest.raises(ValueError):
            feature_vector(replace(o, features=bad))

def test_shuffled_feature_order():
    o = obs()

    shuffled_features = dict(
        reversed(list(o.features.items()))
    )

    shuffled_obs = replace(o, features=shuffled_features)

    expected = [o.features[k] for k in FEATURE_KEYS]

    assert feature_vector(shuffled_obs) == expected

def test_untrained_unknown():
    d = AdaptiveDetector(SimConfig()).predict(obs())
    assert d.status == 'unknown' and d.prediction is None and d.risk is None


def test_calibration_requires_both_classes():
    rows = pairs('calibration.csv')
    model = train_static([o for o, f in rows], [f for o, f in rows], 42)
    assert list(model.classes_) == [0, 1] and model.max_depth == 5
    one_class = [(o, f) for o, f in rows if f.label == 0]
    with pytest.raises(ValueError):
        train_static([o for o, f in one_class], [f for o, f in one_class], 42)


def test_static_stays_fixed_and_fresh_models_match():
    cfg = SimConfig()

    static = create_detector('static', cfg, ROOT/'calibration.csv')
    adaptive = create_detector('adaptive', cfg, ROOT/'calibration.csv')

    assert adaptive.rows == []
    assert adaptive.seen == set()
    assert static.model is not adaptive.model

    original_model = static.model

    for o, f in pairs('stream.csv'):
        # Get prediction before learning.
        prediction_before = static.predict(o)

        # Static learning must not change anything.
        static.learn(o, f)

        # Get prediction again.
        prediction_after = static.predict(o)

        assert prediction_before == prediction_after
        assert static.model is original_model

        # Static model must never retrain.
        assert static.retrain_if_due(f.available_s) is False
        assert static.model is original_model

        # Both models begin with the same calibration behaviour.
        assert prediction_before == adaptive.predict(o)


def test_periodic_retraining_stream():
    cfg = SimConfig()
    d = create_detector('adaptive', cfg, ROOT/'calibration.csv')
    rows = pairs('stream.csv')
    schedule = {int(r['time_s']): (int(r['eligible_rows']), bool(int(r['refit_expected'])))
                for r in read('retrain_schedule.csv')}
    seen_predictions = set()
    model = d.model
    for t in range(1, 121):
        for o, f in rows:
            if f.available_s == t:
                assert (o.node_id, o.window_end_s) in seen_predictions
                d.learn(o, f)
        changed = d.retrain_if_due(t)
        assert changed == schedule.get(t, (0, False))[1]
        if changed:
            assert d.model is not model
            model = d.model
        assert d.retrain_if_due(t) is False
        for o, f in rows:
            if o.window_end_s == t:
                assert d.predict(o).risk is not None
                seen_predictions.add((o.node_id, o.window_end_s))
    assert d.retrain_times == [t for t, (_, refit) in schedule.items() if refit]
    assert d.retrain_rows == [n for n, refit in schedule.values() if refit]


def test_feedback_duplicate_mismatch_and_future_guard():
    d = create_detector('adaptive', SimConfig(), ROOT/'calibration.csv')
    o, f = pairs('stream.csv')[0]
    with pytest.raises(ValueError):
        d.learn(o, replace(f, node_id=1000))
    d.learn(o, f)
    with pytest.raises(ValueError):
        d.learn(o, f)
    # Even if a caller incorrectly delivers labels early, future rows are not fitted.
    for i, (o, f) in enumerate(pairs('stream.csv')[1:20]):
        d.learn(o, replace(f, available_s=100))
    original = d.model
    assert d.retrain_if_due(30) is False and d.model is original


def test_one_class_and_expired_rows_skip():
    d = create_detector('adaptive', SimConfig(), ROOT/'calibration.csv')
    for o, f in pairs('stream.csv'):
        if f.label == 0:
            d.learn(o, f)
    assert len(d.rows) >= 10
    original = d.model
    assert d.retrain_if_due(60) is False and d.model is original
    # All observations have expired by 120 seconds.
    assert d.retrain_if_due(120) is False and d.rows == []


def test_factory_no_detection_modes():
    for mode in ('clean', 'attack_only'):
        assert create_detector(mode, SimConfig(), None) is None


def test_calibration_test_separation_and_fresh_instances():
    cfg = SimConfig()

    static_a = create_detector('static', cfg, ROOT/'calibration.csv')
    static_b = create_detector('static', cfg, ROOT/'calibration.csv')

    adaptive_a = create_detector('adaptive', cfg, ROOT/'calibration.csv')
    adaptive_b = create_detector('adaptive', cfg, ROOT/'calibration.csv')

    # Each run must have a fresh model.
    assert static_a.model is not static_b.model
    assert adaptive_a.model is not adaptive_b.model

    # Static and adaptive models must also be separate.
    assert static_a.model is not adaptive_a.model

    # Calibration data must not remain in the live buffer.
    for detector in (adaptive_a, adaptive_b):
        assert detector.rows == []
        assert detector.seen == set()
        assert detector.retrain_times == []
        assert detector.retrain_rows == [] 

def test_periodic_window_edges_and_model_preservation():
    cfg = SimConfig()
    d = create_detector(
        'adaptive', cfg, ROOT / 'calibration.csv'
    )
    rows = pairs('stream.csv')

    for t in range(1, 91):
        for o, f in rows:
            if f.available_s == t:
                d.learn(o, f)

        d.retrain_if_due(t)

    assert d.retrain_times == [30, 60, 90]
    assert d.retrain_rows == [16, 40, 16]

    assert len(d.rows) == 16

    for o, f in d.rows:
        assert 30 < o.window_end_s <= 90
        assert f.available_s <= 90

    model = d.model

    assert d.retrain_if_due(90) is False
    assert d.model is model

    for t in range(91, 121):
        assert d.retrain_if_due(t) is False

    assert len(d.rows) == 0
    assert d.model is model
    assert d.predict(rows[0][0]).risk is not None

def test_sparse_window_does_not_replace_model():
    cfg = SimConfig()
    d = create_detector(
        'adaptive', cfg, ROOT / 'calibration.csv'
    )

    model = d.model
    rows = pairs('stream.csv')[:9]

    for t in range(1, 31):
        for o, f in rows:
            if f.available_s == t:
                d.learn(o, f)

        assert d.retrain_if_due(t) is False

    assert len(d.rows) == 9
    assert {f.label for o, f in d.rows} == {0, 1}
    assert d.model is model
    assert d.retrain_times == []
    assert d.retrain_rows == []

def test_model_prediction_and_risk():
    cfg = SimConfig()

    for mode in ('static', 'adaptive'):
        detector = create_detector(
            mode, cfg, ROOT / 'calibration.csv'
        )

        for o, f in pairs('stream.csv'):
            result = detector.predict(o)

            expected_risk = detector.model.predict_proba(
                [feature_vector(o)]
            )[0][1]

            expected = to_detection(o, expected_risk, cfg)

            assert result.risk == pytest.approx(expected_risk)
            assert result.prediction == expected.prediction
            assert result.status == expected.status
            assert result.node_id == o.node_id
            assert result.window_end_s == o.window_end_s
            assert 0.0 <= result.risk <= 1.0

def test_learning_does_not_immediately_change_model():
    cfg = SimConfig()

    detector = create_detector(
        'adaptive', cfg, ROOT / 'calibration.csv'
    )

    original_model = detector.model

    rows = pairs('stream.csv')

    predictions_before = [
        detector.predict(o) for o, f in rows
    ]

    for o, f in rows:
        detector.learn(o, f)

    predictions_after = [
        detector.predict(o) for o, f in rows
    ]

    assert detector.model is original_model
    assert predictions_before == predictions_after
    assert len(detector.rows) == len(rows)
    assert detector.retrain_times == []

def test_predictions_after_retraining():
    cfg = SimConfig()

    detector = create_detector(
        'adaptive', cfg, ROOT / 'calibration.csv'
    )

    rows = pairs('stream.csv')
    retrain_count = 0

    for t in range(1, 121):

        for o, f in rows:
            if f.available_s == t:
                detector.learn(o, f)

        if detector.retrain_if_due(t):
            retrain_count += 1

            for o, f in rows:
                if o.window_end_s <= t:
                    result = detector.predict(o)

                    expected_risk = detector.model.predict_proba(
                        [feature_vector(o)]
                    )[0][1]

                    expected = to_detection(
                        o, expected_risk, cfg
                    )

                    assert result.risk == pytest.approx(expected_risk)
                    assert result.prediction == expected.prediction
                    assert result.status == expected.status
                    assert 0.0 <= result.risk <= 1.0

    assert retrain_count == 3

def test_independent_initial_predictions():
    from ml.static_model import StaticDetector
    from ml.train import warm_start_adaptive

    cfg = SimConfig()

    normal = replace(
        obs(),
        node_id=1001,
        features=dict(
            obs().features,
            drop_ratio=0.0
        )
    )

    malicious = replace(
        normal,
        node_id=1002,
        features=dict(
            normal.features,
            drop_ratio=1.0
        )
    )

    observations = [normal, malicious]

    feedback = [
        Feedback(1001, normal.window_end_s,
                 normal.window_end_s, 0),
        Feedback(1002, malicious.window_end_s,
                 malicious.window_end_s, 1)
    ]

    model = train_static(
        observations, feedback, cfg.seed
    )

    static = StaticDetector(model, cfg)

    adaptive = AdaptiveDetector(cfg)
    warm_start_adaptive(
        adaptive, observations, feedback
    )

    for detector in (static, adaptive):
        result = detector.predict(normal)

        assert result.risk == 0.0
        assert result.prediction == 0
        assert result.status == 'normal'

        result = detector.predict(malicious)

        assert result.risk == 1.0
        assert result.prediction == 1
        assert result.status == 'high_risk'

def test_independent_predictions_after_retraining():
    from ml.train import warm_start_adaptive

    cfg = SimConfig()

    normal = replace(
        obs(),
        node_id=1001,
        features=dict(obs().features, drop_ratio=0.0)
    )

    malicious = replace(
        normal,
        node_id=1002,
        features=dict(normal.features, drop_ratio=1.0)
    )

    observations = [normal, malicious]

    feedback = [
        Feedback(1001, normal.window_end_s,
                 normal.window_end_s, 0),
        Feedback(1002, malicious.window_end_s,
                 malicious.window_end_s, 1)
    ]

    adaptive = AdaptiveDetector(cfg)

    warm_start_adaptive(
        adaptive, observations, feedback
    )

    # Verify initial predictions
    assert adaptive.predict(normal).risk == 0.0
    assert adaptive.predict(malicious).risk == 1.0

    # Supply new observations with reversed labels
    for i in range(cfg.min_training_rows):
        template = normal if i % 2 == 0 else malicious

        new_obs = replace(
            template,
            node_id=2000 + i,
            window_end_s=cfg.retrain_interval_s - cfg.tick_s
        )

        new_feedback = Feedback(
            new_obs.node_id,
            new_obs.window_end_s,
            cfg.retrain_interval_s,
            1 if i % 2 == 0 else 0
        )

        adaptive.learn(new_obs, new_feedback)

    # Learning alone should not change predictions
    assert adaptive.predict(normal).risk == 0.0
    assert adaptive.predict(malicious).risk == 1.0

    # Trigger periodic retraining
    assert adaptive.retrain_if_due(
        cfg.retrain_interval_s
    ) is True

    # Verify independently expected new predictions
    result = adaptive.predict(normal)

    assert result.risk == 1.0
    assert result.prediction == 1
    assert result.status == 'high_risk'

    result = adaptive.predict(malicious)

    assert result.risk == 0.0
    assert result.prediction == 0
    assert result.status == 'normal'