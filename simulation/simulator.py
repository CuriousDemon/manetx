"""Coordinate MANET network simulation one tick at a time."""

import random

from common.schemas import StepResult
from routing.secure_routing import find_route
from simulation.mobility import update_positions
from simulation.network import attach_neighbors, build_graph, create_nodes
from simulation.packet import generate_packets, transmit_packet


class Simulator:
    """Maintain simulation state and produce immutable tick snapshots."""

    def __init__(self, cfg):
        """Initialize engine state and independent random streams."""
        if cfg.num_nodes < 2:
            raise ValueError("Simulation requires at least two nodes")

        if cfg.tick_s <= 0:
            raise ValueError("tick_s must be positive")

        if cfg.duration_s <= 0:
            raise ValueError("duration_s must be positive")

        if cfg.duration_s % cfg.tick_s != 0:
            raise ValueError("duration_s must be divisible by tick_s")

        if cfg.packets_per_tick <= 0:
            raise ValueError("packets_per_tick must be positive")

        if not 0.0 <= cfg.normal_loss <= 1.0:
            raise ValueError("normal_loss must be between 0 and 1")

        self.cfg = cfg
        self.time_s = 0

        # Separate random streams keep mobility and traffic independent.
        self._initial_rng = random.Random(
            f"manetx:initial:{cfg.seed}"
        )
        self._mobility_rng = random.Random(
            f"manetx:mobility:{cfg.seed}"
        )
        self._traffic_rng = random.Random(
            f"manetx:traffic:{cfg.seed}"
        )

        self._waypoints = {}

        # Create initial node states and network topology.
        self._nodes = create_nodes(cfg, self._initial_rng)

        graph = build_graph(self._nodes, cfg.range_m)
        self._nodes = attach_neighbors(self._nodes, graph)

    def _normal_loss_draw(self, packet_id, from_node, to_node, time_s):
        """Return a reproducible uniform draw for an individual hop."""
        # Keyed draws prevent route changes from shifting future loss draws.
        seed_key = (
            f"manetx:loss:{self.cfg.seed}:"
            f"{packet_id}:{from_node}:{to_node}:{time_s}"
        )

        return random.Random(seed_key).random()

    def step(self, attack_policy, risks):
        """Advance one tick and return its immutable simulation snapshot."""
        if self.time_s >= self.cfg.duration_s:
            raise StopIteration

        tick_start = self.time_s
        tick_end = tick_start + self.cfg.tick_s

        # Move nodes before constructing this tick's network topology.
        self._nodes = update_positions(
            self._nodes,
            self._waypoints,
            self.cfg,
            self._mobility_rng,
        )

        graph = build_graph(
            self._nodes,
            self.cfg.range_m,
        )

        self._nodes = attach_neighbors(self._nodes, graph)

        packets = generate_packets(
            self.cfg,
            tick_start,
            self._traffic_rng,
        )

        events = []
        outcomes = []

        for packet in packets:
            route = find_route(
                graph,
                packet.source,
                packet.destination,
                risks,
                self.cfg.risk_penalty,
            )

            hop_events, outcome = transmit_packet(
                packet,
                route,
                graph,
                attack_policy,
                self._normal_loss_draw,
                self.cfg,
            )

            # Retain failed and no-route outcomes as well as deliveries.
            events.extend(hop_events)
            outcomes.append(outcome)

        # Normalize undirected edges for reproducible snapshots.
        edges = tuple(
            sorted(tuple(sorted(edge)) for edge in graph.edges)
        )

        result = StepResult(
            time_s=tick_end,
            nodes=tuple(self._nodes),
            edges=edges,
            events=tuple(events),
            outcomes=tuple(outcomes),
        )

        self.time_s = tick_end

        return result