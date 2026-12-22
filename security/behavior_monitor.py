"""Collect observable behavior in simulation windows."""

from collections import defaultdict

from common.schemas import Observation
from security.feature_extraction import extract_features


class BehaviorMonitor:
    def __init__(self, cfg):
        """Return None. Create empty window buffers."""
        if cfg.tick_s <= 0 or cfg.feature_window_s <= 0:
            raise ValueError("Tick and feature window must be positive")

        if cfg.min_relay_attempts < 1:
            raise ValueError("Minimum relay attempts must be positive")

        self.cfg = cfg
        self._steps = []
        self._last_tick_end = None
        self._closed_end_s = None
        self._closed_attempts = {}

    def ingest(self, step):
        """Return None. Accumulate tick events and node samples."""
        if (
            self._last_tick_end is not None
            and step.time_s <= self._last_tick_end
        ):
            raise ValueError("Tick snapshots must be strictly chronological")

        self._closed_end_s = None
        self._closed_attempts.clear()

        self._steps.append(step)
        self._last_tick_end = step.time_s

    def close_window(self, end_s):
        """Return list[Observation]. Sort by node ID; skip insufficient relay attempts."""
        start_s = end_s - self.cfg.feature_window_s
        attempts = defaultdict(list)
        samples = defaultdict(list)

        for step in self._steps:
            # StepResult.time_s represents the tick end.
            tick_start = step.time_s - self.cfg.tick_s
            if not start_s <= tick_start < end_s:
                continue

            for node in step.nodes:
                samples[node.node_id].append(node)

            for event in step.events:
                if event.is_relay and start_s <= event.time_s < end_s:
                    attempts[event.from_node].append(event)

        observations = []
        for node_id in sorted(attempts):
            node_attempts = attempts[node_id]
            if len(node_attempts) < self.cfg.min_relay_attempts:
                continue

            node_samples = samples.get(node_id, [])
            if not node_samples:
                raise ValueError(f"Missing samples for relay node {node_id}")

            # Feature formulas belong to Issue #9.
            features = extract_features(node_attempts, node_samples)
            observations.append(Observation(node_id, end_s, features))

        self._closed_attempts = {
            node_id: tuple(events)
            for node_id, events in attempts.items()
        }
        self._closed_end_s = end_s

        self._steps = [
            step for step in self._steps
            if step.time_s - self.cfg.tick_s >= start_s
        ]

        return observations

    def relay_attempts(self, node_id, end_s):
        """Return tuple[HopEvent, ...]. Read just-closed window for label creation."""
        if end_s != self._closed_end_s:
            return ()

        return self._closed_attempts.get(node_id, ())