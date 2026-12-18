"""Risk-aware shortest-path routing for the MANET."""

import networkx as nx


def find_route(graph, source, destination, risks, penalty):
    """Return a minimum-cost route or an empty tuple if unreachable."""

    def weight(u, v, attrs):
        # Do not penalize the destination because
        # it does not act as an intermediate relay.
        if v == destination:
            return 1.0

        # Nodes without a risk prediction receive zero penalty.
        node_risk = risks.get(v, 0.0)

        # Base hop cost plus intermediate-node risk penalty.
        return 1.0 + penalty * node_risk

    try:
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
