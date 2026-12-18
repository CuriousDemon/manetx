"""Risk-aware shortest-path routing for the MANET."""

import math

import networkx as nx


def find_route(graph, source, destination, risks, penalty):
    """Return a minimum-cost route or an empty tuple if unreachable."""

    # Penalty must produce valid nonnegative routing weights.
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("Penalty must be finite and nonnegative")

    # Risk scores must follow the shared API contract.
    if any(
        not math.isfinite(risk) or not 0.0 <= risk <= 1.0 for risk in risks.values()
    ):
        raise ValueError("Risk scores must be between 0 and 1")

    def weight(u, v, attrs):
        # The destination is not an intermediate relay.
        if v == destination:
            return 1.0

        # Apply the base hop cost and intermediate-node risk penalty.
        node_risk = risks.get(v, 0.0)
        return 1.0 + penalty * node_risk

    try:
        # Calculate the minimum risk-weighted path.
        route = nx.shortest_path(
            graph,
            source=source,
            target=destination,
            weight=weight,
        )

        return tuple(route)

    except (nx.NetworkXNoPath, nx.NodeNotFound):
        # Missing or disconnected nodes cannot provide a route.
        return ()
