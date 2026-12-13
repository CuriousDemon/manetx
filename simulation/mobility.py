"""Canonical public API. Implement bodies; do not rename signatures."""

def update_positions(nodes, waypoints, cfg, rng):
    """Return list[NodeState]. Move toward targets by speed*tick; mutate only owned waypoint map."""
    raise NotImplementedError("M1: update_positions")

