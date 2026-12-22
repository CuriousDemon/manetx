"""Extract leak-free behavioral features from window observations."""

import math

from common.schemas import FEATURE_KEYS


def extract_features(attempts, node_samples):
    """Return dict[str, float]. Exactly FEATURE_KEYS; no hidden attack data."""
    relay_events = [event for event in attempts if event.is_relay]
    samples = list(node_samples)

    if not relay_events:
        raise ValueError("At least one relay attempt is required")

    if not samples:
        raise ValueError("At least one node sample is required")

    attempt_count = len(relay_events)
    forwarded_count = sum(1 for event in relay_events if event.forwarded)
    forwarding_ratio = forwarded_count / attempt_count
    drop_ratio = 1.0 - forwarding_ratio
    link_failure_rate = (
        sum(1 for event in relay_events if not event.link_available) / attempt_count
    )
    average_delay_ms = (
        sum(float(event.delay_ms) for event in relay_events) / attempt_count
    )

    neighbor_sets = [set(sample.neighbors) for sample in samples]
    neighbor_count = sum(len(neighbors) for neighbors in neighbor_sets) / len(
        neighbor_sets
    )
    if len(neighbor_sets) > 1:
        neighbor_churn = sum(
            len(prev ^ curr) for prev, curr in zip(neighbor_sets, neighbor_sets[1:])
        ) / (len(neighbor_sets) - 1)
    else:
        neighbor_churn = 0.0

    node_speed_mps = sum(float(sample.speed_mps) for sample in samples) / len(samples)

    features = {
        "relay_attempts": float(attempt_count),
        "forwarding_ratio": float(forwarding_ratio),
        "drop_ratio": float(drop_ratio),
        "neighbor_count": float(neighbor_count),
        "neighbor_churn": float(neighbor_churn),
        "link_failure_rate": float(link_failure_rate),
        "average_delay_ms": float(average_delay_ms),
        "node_speed_mps": float(node_speed_mps),
    }

    if tuple(features.keys()) != FEATURE_KEYS:
        raise ValueError("Extracted features must match FEATURE_KEYS")

    if not all(math.isfinite(value) for value in features.values()):
        raise ValueError("Extracted features must be finite floats")

    return features