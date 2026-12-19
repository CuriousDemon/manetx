"""Canonical public API. Implement bodies; do not rename signatures."""

import hashlib
import math
import random


def assign_malicious_nodes(node_ids, fraction, rng):
    """Return set[int]. Seeded sampling without replacement."""

    fraction = float(fraction)

    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be between 0 and 1")

    nodes = list(dict.fromkeys(int(node_id) for node_id in node_ids))
    count = round(len(nodes) * fraction)

    if count == 0:
        return set()

    if hasattr(rng, "sample"):
        selected = rng.sample(nodes, count)
    elif hasattr(rng, "choice"):
        selected = rng.choice(nodes, size=count, replace=False)
    else:
        raise TypeError("rng must support sample() or choice()")

    return {int(node_id) for node_id in selected}


class AttackController:
    def __init__(self, cfg):
        """Initialize attack controller and select malicious nodes."""

        self._attack = str(cfg.attack).strip().lower()
        self._seed = cfg.seed

        valid_attacks = {"none", "blackhole", "grayhole", "on_off"}

        if self._attack not in valid_attacks:
            raise ValueError(f"Unknown attack mode: {self._attack}")

        self._rng = random.Random(cfg.seed)

        fraction = float(cfg.malicious_fraction)

        if not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("malicious_fraction must be between 0 and 1")

        if cfg.num_nodes < 0:
            raise ValueError("num_nodes cannot be negative")

        if self._attack == "none":
            self._attacker_ids = set()
        else:
            self._attacker_ids = assign_malicious_nodes(
                range(cfg.num_nodes),
                fraction,
                self._rng
            )

        self._grayhole_loss = float(cfg.grayhole_loss)
        self._on_off_period_s = float(cfg.on_off_period_s)

        if (
            not math.isfinite(self._grayhole_loss)
            or not 0 <= self._grayhole_loss <= 1
        ):
            raise ValueError("grayhole_loss must be between 0 and 1")

        if (
            not math.isfinite(self._on_off_period_s)
            or self._on_off_period_s <= 0
        ):
            raise ValueError("on_off_period_s must be positive")

    def is_active(self, node_id, time_s):
        """Return True when a malicious node is currently attacking."""

        if node_id not in self._attacker_ids:
            return False

        if self._attack == "none":
            return False

        if self._attack == "on_off":
            return (
                time_s % (2 * self._on_off_period_s)
            ) < self._on_off_period_s

        return True

    def should_forward(self, node_id, packet, time_s):
        """Decide whether the node is allowed to forward a packet."""

        if not self.is_active(node_id, time_s):
            return True

        if self._attack == "blackhole":
            return False

        if self._attack == "grayhole":
            # Stable decision for this seed, packet and relay node.
            key = f"{self._seed}:{packet.packet_id}:{node_id}"
            digest = hashlib.sha256(key.encode("utf-8")).digest()

            draw = int.from_bytes(digest, "big") / (1 << 256)

            return draw >= self._grayhole_loss

        if self._attack == "on_off":
            return False

        return True
