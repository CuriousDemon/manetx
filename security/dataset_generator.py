"""Generate delayed feedback labels and export joined training datasets."""

import csv
import math
from pathlib import Path

from common.schemas import FEATURE_KEYS, Feedback

DATASET_COLUMNS = (
    "run_id",
    "node_id",
    "window_end_s",
    "available_s",
    *FEATURE_KEYS,
    "label",
)


def make_feedback(obs, attempts, controller, cfg):
    """Return Feedback. Active at any eligible attempt; available at end+delay."""
    delay = cfg.label_delay_s
    if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
        raise ValueError("label_delay_s must be a non-negative integer")

    window_s = getattr(cfg, "feature_window_s", None)
    if window_s is not None:
        if isinstance(window_s, bool) or not isinstance(window_s, int) or window_s <= 0:
            raise ValueError("feature_window_s must be a positive integer")
        start_s = obs.window_end_s - window_s
        eligible = [
            event
            for event in attempts
            if event.is_relay
            and event.from_node == obs.node_id
            and start_s <= event.time_s < obs.window_end_s
        ]
    else:
        eligible = [
            event
            for event in attempts
            if event.is_relay and event.from_node == obs.node_id
        ]

    if not eligible:
        raise ValueError(
            f"No eligible relay attempts for node {obs.node_id} at window {obs.window_end_s}"
        )

    is_attack_active = any(
        bool(controller.is_active(obs.node_id, event.time_s)) for event in eligible
    )
    label = 1 if is_attack_active else 0
    return Feedback(
        node_id=obs.node_id,
        window_end_s=obs.window_end_s,
        available_s=obs.window_end_s + delay,
        label=label,
    )


def export_dataset(observations, feedback, path, run_id):
    """Return None. Write exact CSV header; reject duplicate or missing keys."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")

    obs_list = list(observations)
    fb_list = list(feedback)

    expected_keys = set(FEATURE_KEYS)
    obs_by_key = {}
    for obs in obs_list:
        key = (obs.node_id, obs.window_end_s)
        if key in obs_by_key:
            raise ValueError(f"Duplicate observation key: {key}")
        if set(obs.features.keys()) != expected_keys:
            raise ValueError(f"Observation features for {key} must match FEATURE_KEYS")
        for feature_name in FEATURE_KEYS:
            value = obs.features[feature_name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(
                    f"Feature {feature_name} for {key} must be a finite float"
                )
        obs_by_key[key] = obs

    fb_by_key = {}
    for fb in fb_list:
        key = (fb.node_id, fb.window_end_s)
        if key in fb_by_key:
            raise ValueError(f"Duplicate feedback key: {key}")
        if (
            isinstance(fb.label, bool)
            or not isinstance(fb.label, int)
            or fb.label not in (0, 1)
        ):
            raise ValueError(f"Feedback label for {key} must be integer 0 or 1")
        if fb.available_s < fb.window_end_s:
            raise ValueError(
                f"Feedback available_s cannot precede window_end_s for {key}"
            )
        fb_by_key[key] = fb

    obs_keys = set(obs_by_key)
    fb_keys = set(fb_by_key)
    if obs_keys != fb_keys:
        missing_fb = sorted(obs_keys - fb_keys)
        missing_obs = sorted(fb_keys - obs_keys)
        raise ValueError(
            f"Mismatched dataset keys; missing feedback={missing_fb}, missing observations={missing_obs}"
        )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DATASET_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for key in sorted(obs_by_key, key=lambda item: (item[1], item[0])):
            obs = obs_by_key[key]
            fb = fb_by_key[key]
            row = {
                "run_id": run_id,
                "node_id": obs.node_id,
                "window_end_s": obs.window_end_s,
                "available_s": fb.available_s,
                **{k: float(obs.features[k]) for k in FEATURE_KEYS},
                "label": fb.label,
            }
            writer.writerow(row)
