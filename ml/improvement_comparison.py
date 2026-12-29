import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

from sklearn.tree import DecisionTreeClassifier

from config import SimConfig
from ml.comparison import (
    compare_held_out_stream,
    compare_simulation,
    evaluate_results,
    evaluate_simulation,
    export_records,
)
from ml.train import train_static

FRESH_TEST_SEEDS = (210, 211, 212, 213, 214)

TRAINING_WINDOW = 180
RETRAIN_INTERVAL = 90
MIN_SAMPLES_LEAF = 2


def regularized_refit(observations, feedback, seed):
    """Apply regularization only during experimental adaptive refits."""
    with patch(
        "ml.train.DecisionTreeClassifier",
        partial(
            DecisionTreeClassifier,
            min_samples_leaf=MIN_SAMPLES_LEAF,
        ),
    ):
        return train_static(observations, feedback, seed)


def run_comparison(experiment, seeds, base_cfg=None):
    original_cfg = SimConfig() if base_cfg is None else base_cfg

    improved_cfg = replace(
        original_cfg,
        training_window_s=TRAINING_WINDOW,
        retrain_interval_s=RETRAIN_INTERVAL,
    )

    records = []

    for seed in seeds:
        if experiment == "held_out":
            compare = compare_held_out_stream
        elif experiment == "closed_loop":
            compare = compare_simulation
        else:
            raise ValueError("Unknown experiment")

        static, original, _ = compare(original_cfg, seed)

        with patch(
            "ml.adaptive_model.train_static",
            new=regularized_refit,
        ):
            _, improved, _ = compare(improved_cfg, seed)

        for mode, result in [
            ("static", static),
            ("adaptive_original", original),
            ("adaptive_improved", improved),
        ]:
            if experiment == "held_out":
                metrics = evaluate_results(result)
            else:
                metrics = evaluate_simulation(
                    result, original_cfg
                )

            records.append({
                "seed": seed,
                "experiment": experiment,
                "mode": mode,
                **metrics,
            })

            print(
                f"Seed: {seed} | "
                f"Mode: {mode} | "
                f"F1: {metrics['f1']:.4f}"
            )

    return records


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce adaptive ML improvement experiments."
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=FRESH_TEST_SEEDS,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/experiments/m3/improvement_reproduction"
        ),
    )

    args = parser.parse_args()

    held_out_path = args.output_dir / "held_out.csv"
    closed_loop_path = args.output_dir / "closed_loop.csv"

    for path in (held_out_path, closed_loop_path):
        if path.exists():
            raise FileExistsError(path)

    held_out_records = run_comparison(
        "held_out", args.seeds
    )

    export_records(held_out_records, held_out_path)

    closed_loop_records = run_comparison(
        "closed_loop", args.seeds
    )

    export_records(closed_loop_records, closed_loop_path)


if __name__ == "__main__":
    main()