"""Canonical public API. Implement bodies; do not rename signatures."""
import math
from dataclasses import replace

import networkx as nx

from common.schemas import NodeState


def create_nodes(cfg, rng):

    nodes = []

    for node_id in range(cfg.num_nodes):

        x = rng.uniform(0, cfg.area_m)
        y = rng.uniform(0, cfg.area_m)

        speed = rng.uniform(
            cfg.min_speed_mps,
            cfg.max_speed_mps
        )

        node = NodeState(
            node_id=node_id,
            x_m=x,
            y_m=y,
            speed_mps=speed,
            neighbors=()
        )

        nodes.append(node)

    return nodes


def build_graph(nodes, range_m):
    """Build an undirected network graph using transmission range."""

    graph = nx.Graph()

    # Step 1: Add all nodes to the graph
    for node in nodes:
        graph.add_node(node.node_id)

    # Step 2: Compare every unique pair of nodes
    for i in range(len(nodes)):

        for j in range(i + 1, len(nodes)):

            node_a = nodes[i]
            node_b = nodes[j]

            # Step 3: Calculate Euclidean distance
            distance = math.hypot(
                node_a.x_m - node_b.x_m,
                node_a.y_m - node_b.y_m
            )

            # Step 4: Connect nodes within transmission range
            if distance <= range_m:

                graph.add_edge(
                    node_a.node_id,
                    node_b.node_id
                )

    # Step 5: Return the complete graph
    return graph


def attach_neighbors(nodes, graph):
    """Return new node records with sorted neighbor IDs."""

    updated_nodes = []

    for node in nodes:

        # Get all neighbors of the current node
        neighbors = tuple(
            sorted(graph.neighbors(node.node_id))
        )

        # Create a new immutable NodeState record
        updated_node = replace(
            node,
            neighbors=neighbors
        )

        updated_nodes.append(updated_node)

    return updated_nodes


