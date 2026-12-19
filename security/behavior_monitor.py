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
        # Previous window's attempts are no longer needed.
        self._closed_attempts.clear()

        self._events.extend(step.events)

        for node in step.nodes:
            # Store the tick time with its corresponding node sample.
            self._node_samples[node.node_id].append((step.time_s, node))

    def close_window(self, end_s):
        """Create observations for the requested time window."""
        start_s = end_s - self._cfg.feature_window_s

        # Only events inside [start_s, end_s) belong to this window.
        window_events = sorted(
            (
                event for event in self._events
                if start_s <= event.time_s < end_s
            ),
            key=lambda event: event.time_s,
        )

        attempts_by_node = defaultdict(list)

        for event in window_events:
            if event.is_relay:
                attempts_by_node[event.from_node].append(event)

        observations = []

        for node_id in sorted(self._node_samples):
            # Select only node samples belonging to this window.
            samples = sorted(
                (
                    (time_s, node)
                    for time_s, node in self._node_samples[node_id]
                    if start_s <= time_s < end_s
                ),
                key=lambda item: item[0],
            )

            if not samples:
                continue

            attempts = tuple(attempts_by_node[node_id])

            self._closed_attempts[(node_id, end_s)] = attempts

            if len(attempts) < self._cfg.min_relay_attempts:
                continue

            node_samples = tuple(node for _, node in samples)

            features = extract_features(attempts, node_samples)

            observations.append(
                Observation(
                    node_id=node_id,
                    window_end_s=end_s,
                    features=features,
                )
            )

        # Preserve future entries; discard entries from the closed window
        # and any older entries.
        self._events = [
            event for event in self._events
            if event.time_s >= end_s
        ]

        for node_id in list(self._node_samples):
            remaining = [
                (time_s, node)
                for time_s, node in self._node_samples[node_id]
                if time_s >= end_s
            ]

            if remaining:
                self._node_samples[node_id] = remaining
            else:
                del self._node_samples[node_id]

        return observations

    def relay_attempts(self, node_id, end_s):
        """Return relay attempts from the just-closed window."""
        return self._closed_attempts.get((node_id, end_s), ())