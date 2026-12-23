
"""Export actual MANET simulation and experiment results."""

import csv
import json
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from evaluation.metrics import detection_metrics, network_metrics


VALID_MODES = {
    "clean",
    "attack_only",
    "static",
    "adaptive",
}

# Metrics included in experiment summary exports.
SUMMARY_METRICS = [
    "pdr_pct",
    "loss_pct",
    "goodput_bps",
    "mean_delay_ms",
    "precision",
    "recall",
    "f1",
    "fp",
    "fpr",
    "prediction_coverage",
    "runtime_s",
]


def _record(item):
    """Convert a dataclass or dictionary into a dictionary."""
    if is_dataclass(item):
        return asdict(item)

    if isinstance(item, dict):
        return dict(item)

    raise TypeError(
        "Export records must be dataclasses or dictionaries"
    )


def _csv_value(value):
    """Serialize nested values safely for CSV."""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
        )

    return value


def _write_csv(path, records, columns=None):
    """Write records to CSV, including headers for empty collections."""
    records = [_record(item) for item in records]

    if columns is None:
        columns = sorted({
            key
            for record in records
            for key in record
        })

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore",
            lineterminator="\n",
        )

        writer.writeheader()

        for record in records:
            writer.writerow({
                key: _csv_value(record.get(key))
                for key in columns
            })


def _create_unique_directory(output_dir, prefix):
    """Create a unique output directory without overwriting old results."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    run_dir = root / (
        f"{prefix}_{timestamp}_{uuid4().hex[:8]}"
    )

    run_dir.mkdir(parents=False, exist_ok=False)

    return run_dir


def export_run(result, cfg, mode, output_dir):
    """
    Export one completed simulation run.

    Returns:
        Path: The unique directory containing the exported files.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid simulation mode: {mode}")

    if not is_dataclass(cfg) or isinstance(cfg, type):
        raise TypeError("cfg must be a dataclass instance")

    run_dir = _create_unique_directory(
        output_dir,
        mode,
    )

    outcomes = [
        outcome
        for snapshot in result.snapshots
        for outcome in snapshot.outcomes
    ]

    metrics = {
        **network_metrics(outcomes, cfg.duration_s),
        **detection_metrics(
            result.detections,
            result.feedback,
        ),
        "runtime_s": result.runtime_s,
        "snapshots": len(result.snapshots),
        "observations": len(result.observations),
        "detections": len(result.detections),
        "feedback": len(result.feedback),
    }

    configuration = {
        "mode": mode,
        "config": asdict(cfg),
    }

    (run_dir / "config.json").write_text(
        json.dumps(
            configuration,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    (run_dir / "metrics.json").write_text(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    _write_csv(
        run_dir / "snapshots.csv",
        result.snapshots,
        columns=(
            "time_s",
            "nodes",
            "edges",
            "events",
            "outcomes",
        ),
    )

    _write_csv(
        run_dir / "outcomes.csv",
        outcomes,
        columns=(
            "packet_id",
            "time_s",
            "size_bytes",
            "delivered",
            "delay_ms",
            "reason",
            "route",
        ),
    )

    observation_records = [
        {
            "node_id": obs.node_id,
            "window_end_s": obs.window_end_s,
            **obs.features,
        }
        for obs in result.observations
    ]

    _write_csv(
        run_dir / "observations.csv",
        observation_records,
    )

    _write_csv(
        run_dir / "detections.csv",
        result.detections,
        columns=(
            "node_id",
            "window_end_s",
            "prediction",
            "risk",
            "status",
        ),
    )

    _write_csv(
        run_dir / "feedback.csv",
        result.feedback,
        columns=(
            "node_id",
            "window_end_s",
            "available_s",
            "label",
        ),
    )

    _write_csv(
        run_dir / "summary.csv",
        [{"mode": mode, **metrics}],
    )

    return run_dir


def export_experiments(metrics_df, output_dir):
    """
    Export a multi-seed experiment comparison.

    Creates:
        experiments.csv
        summary.csv
        summary.json
        retraining.csv

    Returns:
        Path: The unique experiment output directory.
    """
    if not isinstance(metrics_df, pd.DataFrame):
        raise TypeError(
            "metrics_df must be a pandas DataFrame"
        )

    if metrics_df.empty:
        raise ValueError(
            "Cannot export an empty experiment DataFrame"
        )

    required_columns = {
        "mode",
        "seed",
        *SUMMARY_METRICS,
    }

    missing = required_columns.difference(
        metrics_df.columns
    )

    if missing:
        raise ValueError(
            f"Missing experiment columns: {sorted(missing)}"
        )

    run_dir = _create_unique_directory(
        output_dir,
        "experiments",
    )

    # Convert list columns into valid JSON strings for CSV.
    export_df = metrics_df.copy()

    for column in (
        "retrain_times",
        "retrain_sample_counts",
    ):
        if column in export_df.columns:
            export_df[column] = export_df[column].apply(
                lambda value: json.dumps(
                    value if isinstance(value, list) else []
                )
            )

    export_df.to_csv(
        run_dir / "experiments.csv",
        index=False,
        encoding="utf-8",
    )

    # Summarize each mode. If multiple configurations were supplied,
    # keep their results separate.
    group_columns = []

    if "config_index" in metrics_df.columns:
        group_columns.append("config_index")

    group_columns.append("mode")

    summary = (
        metrics_df
        .groupby(group_columns, sort=True)[SUMMARY_METRICS]
        .agg(["mean", "std", "count"])
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    summary.to_csv(
        run_dir / "summary.csv",
        index=False,
        encoding="utf-8",
    )

    (run_dir / "summary.json").write_text(
        summary.to_json(
            orient="records",
            indent=2,
        ),
        encoding="utf-8",
    )

    # Keep adaptive refit times and sample counts for analysis.
    retraining_records = []

    adaptive_runs = metrics_df[
        metrics_df["mode"] == "adaptive"
    ]

    for _, row in adaptive_runs.iterrows():
        retraining_records.append({
            "run_id": row.get("run_id"),
            "config_index": row.get("config_index"),
            "mode": row["mode"],
            "seed": row["seed"],
            "retrain_count": row.get("retrain_count", 0),
            "retrain_times": row.get("retrain_times", []),
            "retrain_sample_counts": row.get(
                "retrain_sample_counts",
                [],
            ),
            "runtime_s": row["runtime_s"],
        })

    _write_csv(
        run_dir / "retraining.csv",
        retraining_records,
    )

    return run_dir
