"""Canonical public API. Implement bodies; do not rename signatures."""

def find_route(graph, source, destination, risks, penalty):
    """Return tuple[int, ...]. Shortest risk-weighted path; empty tuple when disconnected."""
    raise NotImplementedError("M1: find_route")

