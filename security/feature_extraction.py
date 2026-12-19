"""Canonical public API. Implement bodies; do not rename signatures."""

from statistics import fmean
from common.schemas import FEATURE_KEYS


def extract_features(attempts, node_samples):
    """Return dict[str, float] containing exactly FEATURE_KEYS."""

    attempts = list(attempts)
    node_samples = list(node_samples)

    relay_attempts = len(attempts)

    if relay_attempts:
        forwarding_ratio = sum(
            event.forwarded for event in attempts
        ) / relay_attempts

        drop_ratio = 1.0 - forwarding_ratio

        link_failure_rate = sum(
            not event.link_available for event in attempts
        ) / relay_attempts

        average_delay_ms = fmean(
            event.delay_ms for event in attempts
        )
    else:
        forwarding_ratio = 0.0
        drop_ratio = 0.0
        link_failure_rate = 0.0
        average_delay_ms = 0.0

    if node_samples:
        neighbor_count = fmean(
            len(sample.neighbors) for sample in node_samples
        )

        node_speed_mps = fmean(
            sample.speed_mps for sample in node_samples
        )
    else:
        neighbor_count = 0.0
        node_speed_mps = 0.0

    if len(node_samples) > 1:
        changes = [
            len(
                set(node_samples[i].neighbors)
                ^ set(node_samples[i - 1].neighbors)
            )
            for i in range(1, len(node_samples))
        ]

        neighbor_churn = fmean(changes)
    else:
        neighbor_churn = 0.0

    features = {
        "relay_attempts": float(relay_attempts),
        "forwarding_ratio": float(forwarding_ratio),
        "drop_ratio": float(drop_ratio),
        "neighbor_count": float(neighbor_count),
        "neighbor_churn": float(neighbor_churn),
        "link_failure_rate": float(link_failure_rate),
        "average_delay_ms": float(average_delay_ms),
        "node_speed_mps": float(node_speed_mps),
    }

    return {key: features[key] for key in FEATURE_KEYS}