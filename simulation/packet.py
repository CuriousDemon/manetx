"""Canonical public API. Implement bodies; do not rename signatures."""
from itertools import pairwise

from common.schemas import HopEvent, Packet, PacketOutcome


def generate_packets(cfg, tick_start, rng):
    """Create reproducible packets with unique IDs and distinct endpoints."""
    packets = []
    tick_index = tick_start // cfg.tick_s

    for index in range(cfg.packets_per_tick):
        source, destination = rng.sample(
            range(cfg.num_nodes), 2
        )

        packet_id = (
            tick_index * cfg.packets_per_tick + index
        )

        packets.append(
            Packet(
                packet_id=packet_id,
                source=source,
                destination=destination,
                created_s=tick_start,
                size_bytes=cfg.packet_bytes,
            )
        )

    return packets



def transmit_packet(
    packet, route, graph, attack_policy, loss_draw, cfg
):
    """Return attempted hop events and exactly one packet outcome."""
    events = []

    # Reject missing routes or routes with incorrect endpoints.
    if (
        len(route) < 2
        or route[0] != packet.source
        or route[-1] != packet.destination
    ):
        return events, PacketOutcome(
            packet_id=packet.packet_id,
            time_s=packet.created_s,
            size_bytes=packet.size_bytes,
            delivered=False,
            delay_ms=None,
            reason="no_route",
            route=(),
        )

    # Process each consecutive pair of nodes.
    for index, (u, v) in enumerate(pairwise(route)):
        is_relay = index > 0
        link_available = graph.has_edge(u, v)
        forwarded = False

        if link_available:
            # Only intermediate nodes are subject to attack policy.
            allowed = not is_relay or attack_policy(
                node_id=u,
                packet=packet,
                time_s=packet.created_s,
            )

            # Ordinary loss is separate from malicious rejection.
            if allowed:
                draw = loss_draw(
                    packet.packet_id,
                    u,
                    v,
                    packet.created_s,
                )

                forwarded = draw >= cfg.normal_loss

        # Record every attempted hop, including failed hops.
        events.append(
            HopEvent(
                time_s=packet.created_s,
                packet_id=packet.packet_id,
                from_node=u,
                to_node=v,
                is_relay=is_relay,
                forwarded=forwarded,
                link_available=link_available,
                delay_ms=cfg.hop_delay_ms,
            )
        )

        # Stop transmission immediately when a hop fails.
        if not forwarded:
            return events, PacketOutcome(
                packet_id=packet.packet_id,
                time_s=packet.created_s,
                size_bytes=packet.size_bytes,
                delivered=False,
                delay_ms=None,
                reason="hop_failed",
                route=route,
            )

    # Every hop succeeded.
    return events, PacketOutcome(
        packet_id=packet.packet_id,
        time_s=packet.created_s,
        size_bytes=packet.size_bytes,
        delivered=True,
        delay_ms=len(events) * cfg.hop_delay_ms,
        reason="delivered",
        route=route,
    )

