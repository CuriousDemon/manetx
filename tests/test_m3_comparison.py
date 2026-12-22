from config import SimConfig
from ml.comparison import (
    create_models,
    load_stream,
    run_experiment,
    evaluate_results
)


def test_comparison_prediction_count():
    cfg = SimConfig()
    records = load_stream()

    static, adaptive = create_models(cfg)

    static_results, _ = run_experiment(
        static, records, cfg
    )

    adaptive_results, _ = run_experiment(
        adaptive, records, cfg
    )

    assert len(records) == 40
    assert len(static_results) == len(records)
    assert len(adaptive_results) == len(records)


def test_comparison_retraining():
    cfg = SimConfig()
    records = load_stream()

    static, adaptive = create_models(cfg)

    _, static_runtime = run_experiment(
        static, records, cfg
    )

    _, adaptive_runtime = run_experiment(
        adaptive, records, cfg
    )

    assert static_runtime == []

    assert adaptive.retrain_times == [30]
    assert adaptive.retrain_rows == [16]

    assert len(adaptive_runtime) == 1
    assert adaptive_runtime[0] >= 0


def test_comparison_reproducibility():
    cfg = SimConfig()
    records = load_stream()

    static1, adaptive1 = create_models(cfg)
    static2, adaptive2 = create_models(cfg)

    s1, _ = run_experiment(static1, records, cfg)
    a1, _ = run_experiment(adaptive1, records, cfg)

    s2, _ = run_experiment(static2, records, cfg)
    a2, _ = run_experiment(adaptive2, records, cfg)

    assert s1 == s2
    assert a1 == a2

    assert evaluate_results(s1) == evaluate_results(s2)
    assert evaluate_results(a1) == evaluate_results(a2)

    assert adaptive1.retrain_times == adaptive2.retrain_times
    assert adaptive1.retrain_rows == adaptive2.retrain_rows

def test_comparison_feedback_timing():
    cfg = SimConfig()
    records = load_stream()

    _, adaptive = create_models(cfg)

    original_learn = adaptive.learn
    received = []

    def checked_learn(obs, fb):
        current_time = adaptive.clock_s + cfg.tick_s

        assert fb.available_s <= current_time

        received.append(
            (obs.node_id, obs.window_end_s)
        )

        original_learn(obs, fb)

    adaptive.learn = checked_learn

    run_experiment(adaptive, records, cfg)

    end_time = max(
        obs.window_end_s for obs, fb in records
    )

    expected = {
        (obs.node_id, obs.window_end_s)
        for obs, fb in records
        if fb.available_s <= end_time
    }

    assert set(received) == expected
    assert len(received) == len(expected)

def test_comparison_before_retraining():
    cfg = SimConfig()
    records = load_stream()

    static, adaptive = create_models(cfg)

    static_results, _ = run_experiment(
        static, records, cfg
    )

    adaptive_results, _ = run_experiment(
        adaptive, records, cfg
    )

    first_retrain = adaptive.retrain_times[0]

    static_before = [
        detection
        for detection, fb in static_results
        if detection.window_end_s < first_retrain
    ]

    adaptive_before = [
        detection
        for detection, fb in adaptive_results
        if detection.window_end_s < first_retrain
    ]

    assert len(static_before) > 0
    assert static_before == adaptive_before