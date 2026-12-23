"""Run repeatable MANET experiments and collect comparison metrics."""

import json
from dataclasses import asdict, is_dataclass, replace

import pandas as pd

from evaluation.metrics import detection_metrics, network_metrics
from evaluation.runner import run_simulation
from ml.detector import create_detector


VALID_MODES = ("clean", "attack_only", "static", "adaptive")
MIN_TEST_SEEDS = 5


def run_experiments(configs, modes, calibration_path, seeds):
    """
    Run every configuration, mode and seed combination.

    A fresh detector is created for every run. The same seed is used
    across modes so traffic and mobility use matched random seeds.

    Returns:
        pandas.DataFrame: One row per completed experiment.
    """
    configs = list(configs)
    modes = list(modes)
    seeds = list(seeds)

    if not configs:
        raise ValueError("At least one configuration is required")

    if not modes:
        raise ValueError("At least one simulation mode is required")

    if len(seeds) < MIN_TEST_SEEDS:
        raise ValueError(
            f"At least {MIN_TEST_SEEDS} distinct test seeds are required"
        )

    if len(set(seeds)) != len(seeds):
        raise ValueError("Test seeds must be unique")

    invalid_modes = [
        mode for mode in modes
        if mode not in VALID_MODES
    ]

    if invalid_modes:
        raise ValueError(f"Invalid simulation modes: {invalid_modes}")

    if len(set(modes)) != len(modes):
        raise ValueError("Simulation modes must be unique")

    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("Every seed must be an integer")

    for cfg in configs:
        if not is_dataclass(cfg) or isinstance(cfg, type):
            raise TypeError(
                "Each configuration must be a dataclass instance"
            )

    rows = []

    for config_index, cfg in enumerate(configs):

        for seed in seeds:

            # Each mode receives the same seed for a matched comparison.
            run_cfg = replace(cfg, seed=seed)

            for mode in modes:

                # A fresh calibrated detector is created for this run.
                detector = create_detector(
                    mode,
                    run_cfg,
                    calibration_path,
                )

                result = run_simulation(
                    run_cfg,
                    mode,
                    detector,
                )

                outcomes = [
                    outcome
                    for snapshot in result.snapshots
                    for outcome in snapshot.outcomes
                ]

                network = network_metrics(
                    outcomes,
                    run_cfg.duration_s,
                )

                detection = detection_metrics(
                    result.detections,
                    result.feedback,
                )

                # M3's adaptive detector exposes these experiment logs.
                retrain_times = list(
                    getattr(detector, "retrain_times", [])
                )

                retrain_sample_counts = list(
                    getattr(detector, "retrain_rows", [])
                )

                row = {
                    "run_id": (
                        f"config{config_index}_{mode}_seed{seed}"
                    ),
                    "config_index": config_index,
                    "mode": mode,
                    "seed": seed,
                    "attack": run_cfg.attack,
                    "num_nodes": run_cfg.num_nodes,
                    "duration_s": run_cfg.duration_s,
                    "runtime_s": result.runtime_s,

                    **network,
                    **detection,

                    "snapshots": len(result.snapshots),
                    "observations": len(result.observations),
                    "detections": len(result.detections),
                    "feedback": len(result.feedback),

                    "retrain_count": len(retrain_times),
                    "retrain_times": retrain_times,
                    "retrain_sample_counts": retrain_sample_counts,

                    "config_json": json.dumps(
                        asdict(run_cfg),
                        sort_keys=True,
                    ),
                }

                rows.append(row)

    return pd.DataFrame(rows)
