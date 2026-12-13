"""Canonical public API. Implement bodies; do not rename signatures."""

def assign_malicious_nodes(node_ids, fraction, rng):
    """Return set[int]. Seeded sampling without replacement."""
    raise NotImplementedError("M2: assign_malicious_nodes")

class AttackController:
    def __init__(self, cfg):
        """Return None. Own private attacker IDs; none mode selects zero."""
        raise NotImplementedError("M2: AttackController.__init__")

    def is_active(self, node_id, time_s):
        """Return bool. True only for active malicious state."""
        raise NotImplementedError("M2: AttackController.is_active")

    def should_forward(self, node_id, packet, time_s):
        """Return bool. True permits hop attempt; not final delivery result."""
        raise NotImplementedError("M2: AttackController.should_forward")

