"""Canonical public API. Implement bodies; do not rename signatures."""

def generate_packets(cfg, tick_start, rng):
    """Return list[Packet]. Distinct endpoints; deterministic unique packet IDs."""
    raise NotImplementedError("M1: generate_packets")

def transmit_packet(packet, route, graph, attack_policy, loss_draw, cfg):
    """Return tuple[list[HopEvent], PacketOutcome]. One event per attempted hop; stop on failure; one outcome."""
    raise NotImplementedError("M1: transmit_packet")

