"""Canonical public API. Implement bodies; do not rename signatures."""

class BehaviorMonitor:
    def __init__(self, cfg):
        """Return None. Create empty window buffers."""
        raise NotImplementedError("M2: BehaviorMonitor.__init__")

    def ingest(self, step):
        """Return None. Accumulate tick events and node samples."""
        raise NotImplementedError("M2: BehaviorMonitor.ingest")

    def close_window(self, end_s):
        """Return list[Observation]. Sort by node ID; skip insufficient relay attempts."""
        raise NotImplementedError("M2: BehaviorMonitor.close_window")

    def relay_attempts(self, node_id, end_s):
        """Return tuple[HopEvent, ...]. Read just-closed window for label creation."""
        raise NotImplementedError("M2: BehaviorMonitor.relay_attempts")

