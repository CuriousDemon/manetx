from types import SimpleNamespace
from unittest.mock import Mock

import app


def test_snapshot_replay_uses_stored_data_without_rerunning_or_showing_future_predictions(
    monkeypatch,
):
    """Replay renders only predictions available at the selected snapshot."""

    snapshot = SimpleNamespace(time_s=5)
    earlier_prediction = SimpleNamespace(node_id=1, window_end_s=5)
    future_prediction = SimpleNamespace(node_id=1, window_end_s=10)
    future_other_node_prediction = SimpleNamespace(node_id=2, window_end_s=10)

    result = SimpleNamespace(
        snapshots=(snapshot, SimpleNamespace(time_s=10)),
        detections=(
            earlier_prediction,
            future_prediction,
            future_other_node_prediction,
        ),
    )

    # Select the first stored snapshot (t=5).
    monkeypatch.setattr(app.st, "slider", lambda *args, **kwargs: 0)
    monkeypatch.setattr(app.st, "write", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.st, "caption", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.st, "divider", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.st, "markdown", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.st, "plotly_chart", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.st, "session_state", {"m4_live_snapshot_index": 0})

    draw_network = Mock(return_value=object())
    monkeypatch.setattr(app, "draw_network", draw_network)

    # If replay attempts to launch a simulation, fail the test immediately.
    run_simulation = Mock(side_effect=AssertionError("Replay reran simulation"))
    monkeypatch.setattr(app, "run_simulation", run_simulation)

    app.render_snapshot_replay(result)

    run_simulation.assert_not_called()
    draw_network.assert_called_once()
    rendered_snapshot, rendered_predictions = draw_network.call_args.args

    assert rendered_snapshot is snapshot
    assert rendered_predictions == [earlier_prediction]
