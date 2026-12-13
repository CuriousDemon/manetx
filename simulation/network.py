"""Canonical public API. Implement bodies; do not rename signatures."""

def create_nodes(cfg, rng):
    """Return list[NodeState]. Unique IDs 0..N-1; seeded coordinates and speeds."""
    raise NotImplementedError("M1: create_nodes")

def build_graph(nodes, range_m):
    """Return nx.Graph. All IDs, including isolated nodes; Euclidean distance <= range."""
    raise NotImplementedError("M1: build_graph")

def attach_neighbors(nodes, graph):
    """Return list[NodeState]. Return new node records; sorted neighbors from graph."""
    raise NotImplementedError("M1: attach_neighbors")

