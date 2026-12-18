
"""Canonical public API. Implement bodies; do not rename signatures."""

from collections import defaultdict

from common.schemas import Observation
from security.feature_extraction import extract_features


class BehaviorMonitor:
    def __init__(self, cfg):
        """Create empty window buffers."""
        self._cfg = cfg
        self._events = []
        self._node_samples = defaultdict(list)
        self._closed_attempts = {}

    def ingest(self, step):
        """Accumulate tick events and node samples."""
        self._events.extend(step.events)

        for node in step.nodes:
            self._node_samples[node.node_id].append(node)

    def close_window(self, end_s):
        """Create observations and retain relay attempts for feedback."""
        attempts_by_node = defaultdict(list)

        for event in self._events:
            if event.is_relay:
                attempts_by_node[event.from_node].append(event)

        observations = []

        for node_id in sorted(self._node_samples):
            attempts = tuple(attempts_by_node[node_id])

            self._closed_attempts[(node_id, end_s)] = attempts

            if len(attempts) < self._cfg.min_relay_attempts:
                continue

            features = extract_features(
                attempts,
                self._node_samples[node_id]
            )

            observations.append(
                Observation(
                    node_id=node_id,
                    window_end_s=end_s,
                    features=features
                )
            )

        self._events.clear()
        self._node_samples.clear()

        return observations

    def relay_attempts(self, node_id, end_s):
        """Return relay attempts from the just-closed window."""
        return self._closed_attempts.get((node_id, end_s), ())
