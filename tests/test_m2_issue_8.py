from unittest import TestCase
from unittest.mock import patch

from common.schemas import (
    FEATURE_KEYS,
    HopEvent,
    NodeState,
    StepResult,
)
from config import SimConfig
from security.behavior_monitor import BehaviorMonitor


def hop(t, packet_id, node_id, relay=True, available=True):
    return HopEvent(
        t,
        packet_id,
        node_id,
        9,
        relay,
        available,
        available,
        5.0,
    )


def step(tick_end, *events):
    nodes = tuple(
        NodeState(i, 0.0, 0.0, float(tick_end), (9,))
        for i in (3, 2, 1)
    )
    return StepResult(tick_end, nodes, (), events, ())


def fake_features(attempts, node_samples):
    # Mock for testing only; actual feature formulas belong to Issue #9.
    result = dict.fromkeys(FEATURE_KEYS, 0.0)
    result["relay_attempts"] = float(len(attempts))
    return result


class TestBehaviorMonitor(TestCase):
    @patch(
        "security.behavior_monitor.extract_features",
        side_effect=fake_features,
    )
    def test_collect_window(self, extractor):
        monitor = BehaviorMonitor(SimConfig())

        a = hop(0, 100, 1)
        b = hop(2, 101, 1, available=False)
        c = hop(4, 102, 1)
        source = hop(1, 104, 1, relay=False)

        d = hop(0, 200, 2)
        e = hop(1, 201, 2)
        f = hop(3, 202, 2)

        for snapshot in (
            step(1, a, d, hop(0, 300, 3)),
            step(2, source, e, hop(1, 301, 3)),
            step(3, b),
            step(4, f),
            step(5, c),
        ):
            monitor.ingest(snapshot)

        observations = monitor.close_window(5)

        # Observations are sorted by node ID.
        self.assertEqual([o.node_id for o in observations], [1, 2])
        self.assertEqual([o.window_end_s for o in observations], [5, 5])
        self.assertEqual(extractor.call_count, 2)

        attempts, samples = extractor.call_args_list[0].args
        # Include failed relays, exclude source events.
        self.assertEqual(attempts, [a, b, c])
        self.assertEqual([s.node_id for s in samples], [1] * 5)
        self.assertEqual([s.speed_mps for s in samples], [1, 2, 3, 4, 5])

        self.assertEqual(monitor.relay_attempts(1, 5), (a, b, c))
        self.assertEqual(monitor.relay_attempts(1, 4), ())

        # New tick invalidates the old feedback cache.
        monitor.ingest(step(6, hop(5, 105, 1)))
        self.assertEqual(monitor.relay_attempts(1, 5), ())

        # Ensure old attempts do not leak into the next window.
        for t in range(7, 11):
            monitor.ingest(step(t))

        self.assertEqual(monitor.close_window(10), [])
        self.assertEqual(extractor.call_count, 2)

    @patch(
        "security.behavior_monitor.extract_features",
        side_effect=fake_features,
    )
    def test_half_open_window_non_unit_ticks(self, extractor):
        cfg = SimConfig(
            tick_s=2,
            feature_window_s=4,
            min_relay_attempts=1,
        )
        monitor = BehaviorMonitor(cfg)

        a = hop(0, 1, 1)
        b = hop(2, 2, 1)
        c = hop(4, 3, 1)

        monitor.ingest(step(2, a))
        monitor.ingest(step(4, b))
        monitor.ingest(step(6, c))

        monitor.close_window(4)
        self.assertEqual(monitor.relay_attempts(1, 4), (a, b))
        self.assertEqual(
            [s.speed_mps for s in extractor.call_args.args[1]],
            [2, 4],
        )

        monitor.close_window(6)
        self.assertEqual(monitor.relay_attempts(1, 6), (b, c))
        self.assertEqual(monitor.relay_attempts(1, 4), ())
        self.assertEqual(
            [s.speed_mps for s in extractor.call_args.args[1]],
            [4, 6],
        )

    @patch("security.behavior_monitor.extract_features")
    def test_skip_insufficient_exposure(self, extractor):
        monitor = BehaviorMonitor(SimConfig())
        monitor.ingest(step(1, hop(0, 1, 1), hop(0, 2, 1)))

        self.assertEqual(monitor.close_window(5), [])
        extractor.assert_not_called()

    def test_duplicate_tick_rejected(self):
        monitor = BehaviorMonitor(SimConfig())
        monitor.ingest(step(1))

        with self.assertRaises(ValueError):
            monitor.ingest(step(1))