
"""Canonical public API. Implement bodies; do not rename signatures."""

import csv
from pathlib import Path

from common.schemas import Feedback, FEATURE_KEYS


def make_feedback(obs, attempts, controller, cfg):
    """Create delayed ground-truth feedback for one observation."""

    label = 0

    for event in attempts:
        if (
            event.is_relay
            and event.from_node == obs.node_id
            and event.time_s <= obs.window_end_s
            and controller.is_active(event.from_node, event.time_s)
        ):
            label = 1
            break

    return Feedback(
        node_id=obs.node_id,
        window_end_s=obs.window_end_s,
        available_s=obs.window_end_s + cfg.label_delay_s,
        label=label,
    )


def export_dataset(observations, feedback, path, run_id):
    """Export observations and matching feedback to CSV."""

    observations = list(observations)
    feedback = list(feedback)

    # Match records using node ID and window end time.
    observation_map = {}

    for obs in observations:
        key = (obs.node_id, obs.window_end_s)

        if key in observation_map:
            raise ValueError(f"Duplicate observation key: {key}")

        if set(obs.features) != set(FEATURE_KEYS):
            raise ValueError(f"Missing or extra feature keys for {key}")

        observation_map[key] = obs

    feedback_map = {}

    for item in feedback:
        key = (item.node_id, item.window_end_s)

        if key in feedback_map:
            raise ValueError(f"Duplicate feedback key: {key}")

        if item.label not in (0, 1):
            raise ValueError(f"Invalid label for {key}")

        feedback_map[key] = item

    # Every observation must have exactly one feedback record.
    if observation_map.keys() != feedback_map.keys():
        raise ValueError("Missing or unmatched observation/feedback keys")

    fieldnames = [
        "run_id",
        "node_id",
        "window_end_s",
        "available_s",
        *FEATURE_KEYS,
        "label",
    ]

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for key in sorted(observation_map):
            obs = observation_map[key]
            item = feedback_map[key]

            row = {
                "run_id": run_id,
                "node_id": obs.node_id,
                "window_end_s": obs.window_end_s,
                "available_s": item.available_s,
                **obs.features,
                "label": item.label,
            }

            writer.writerow(row)
