
"""Run repeatable MANET experiments and collect comparison metrics."""

import json
from dataclasses import asdict, is_dataclass, replace

import pandas as pd

from config import SimConfig
from evaluation.metrics import detection_metrics, network_metrics
from evaluation.runner import run_simulation
from ml.detector import create_detector


VALID_MODES = ("clean", "attack_only", "static", "adaptive")
MIN_TEST_SEEDS = 5


def build_comparison_config(cfg):
    """
    Build an attack-enabled base configuration for comparison experiments.

    The dashboard may set cfg.attack to 'none' when the Clean sidebar
    mode is selected. Restore the default attack configuration so that
    the comparison can still evaluate attack_only, static and adaptive.

    The clean experiment disables attacks separately inside
    run_experiments().
    """
    if not is_dataclass(cfg) or isinstance(cfg, type):
        raise TypeError(
            "Configuration must be a dataclass instance"
        )

    default_attack = SimConfig().attack

    if cfg.attack == "none":
        return replace(cfg, attack=default_attack)

    return replace(cfg)


def run_experiments(configs, modes, calibration_path, seeds):
    """
    Run every configuration, mode and seed combination.

    A fresh detector is created for every run. The same seed is used
    across modes so traffic and mobility use matched random seeds.

    Each mode receives its effective configuration:
    - clean: attacks disabled
    - attack_only, static and adaptive: configured attack preserved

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

                # Use the effective configuration for the selected mode.
                if mode == "clean":
                    effective_cfg = replace(
                        run_cfg,
                        attack="none",
                    )
                else:
                    effective_cfg = replace(run_cfg)

                # A fresh calibrated detector is created for this run.
                detector = create_detector(
                    mode,
                    effective_cfg,
                    calibration_path,
                )

                result = run_simulation(
                    effective_cfg,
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
                    effective_cfg.duration_s,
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

                    # Record the configuration actually used.
                    "attack": effective_cfg.attack,
                    "num_nodes": effective_cfg.num_nodes,
                    "duration_s": effective_cfg.duration_s,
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

                    # Export the effective configuration, not the base one.
                    "config_json": json.dumps(
                        asdict(effective_cfg),
                        sort_keys=True,
                    ),
                }

                rows.append(row)

    return pd.DataFrame(rows)
