import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from common.schemas import FEATURE_KEYS, Feedback, Observation
from config import SimConfig
from evaluation.metrics import detection_metrics, network_metrics
from evaluation.runner import run_simulation
from ml.detector import create_detector
from security.dataset_generator import export_dataset

FIXTURE_DIR = Path("data/fixtures/m3")

CALIBRATION_PATH = FIXTURE_DIR / "calibration.csv"
STREAM_PATH = FIXTURE_DIR / "stream.csv"
CALIBRATION_SEEDS = (100, 101, 102, 103, 104)
VALIDATION_SEEDS = (110, 111, 112)
TEST_SEEDS = (200, 201, 202, 203, 204)

EXPERIMENT_DIR = Path("data/experiments/m3")


def create_models(cfg, calibration_path=CALIBRATION_PATH):
    static = create_detector(
        "static", cfg, calibration_path
    )

    adaptive = create_detector(
        "adaptive", cfg, calibration_path
    )

    return static, adaptive


def load_stream():
    records = []
    ids = {}

    with open(STREAM_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):

            key = (row["run_id"], int(row["node_id"]))
            node = ids.setdefault(key, len(ids))

            t = int(row["window_end_s"])

            features = {
                k: float(row[k]) for k in FEATURE_KEYS
            }

            obs = Observation(node, t, features)

            feedback = Feedback(
                node,
                t,
                int(row["available_s"]),
                int(row["label"])
            )

            records.append((obs, feedback))

    return records
def run_experiment(detector, records, cfg, end_time=None):
    predictions = []
    pending = []
    retrain_runtime_ms = []

    if end_time is None:
        end_time = max(
            (obs.window_end_s for obs, feedback in records),
            default=0
        )

    for t in range(0, end_time + 1, cfg.tick_s):

        # 1. Release available feedback
        due = [
            (obs, fb) for obs, fb in pending
            if fb.available_s <= t
        ]

        due.sort(
            key=lambda pair: (
                pair[1].available_s,
                pair[0].window_end_s,
                pair[0].node_id
            )
        )

        for obs, fb in due:
            detector.learn(obs, fb)

        pending = [
            (obs, fb) for obs, fb in pending
            if fb.available_s > t
        ]

        # 2. Check whether retraining is due
        start = perf_counter()

        retrained = detector.retrain_if_due(t)

        elapsed_ms = (perf_counter() - start) * 1000

        if retrained:
            retrain_runtime_ms.append(elapsed_ms)

        # 3. Predict current observations
        for obs, fb in records:
            if obs.window_end_s == t:
                detection = detector.predict(obs)

                predictions.append((detection, fb))

                pending.append((obs, fb))

    return predictions, retrain_runtime_ms

def evaluate_results(results):
    detections = [
        detection for detection, fb in results
    ]

    feedback = [
        fb for detection, fb in results
    ]

    metrics = detection_metrics(detections, feedback)

    return metrics

def generate_calibration(cfg, seed):
    run_cfg = replace(cfg, seed=seed)

    result = run_simulation(
        run_cfg,
        "attack_only",
        None
    )

    path = EXPERIMENT_DIR / f"calibration_{seed}.csv"

    export_dataset(
        result.observations,
        result.feedback,
        path,
        run_id=f"calibration_{seed}"
    )

    print("Calibration seed:", seed)
    print("Total observations:", len(result.observations))
    print("Total feedback:", len(result.feedback))
    print("Simulation runtime:", result.runtime_s)
    print("Dataset saved at:", path)

    return path

def combine_calibration():
    combined_path = EXPERIMENT_DIR / "calibration.csv"

    total_rows = 0

    with combined_path.open(
        "w", newline="", encoding="utf-8"
    ) as out_file:

        writer = None

        for seed in CALIBRATION_SEEDS:
            path = EXPERIMENT_DIR / f"calibration_{seed}.csv"

            with path.open(
                newline="", encoding="utf-8"
            ) as in_file:

                reader = csv.DictReader(in_file)

                if writer is None:
                    writer = csv.DictWriter(
                        out_file,
                        fieldnames=reader.fieldnames
                    )
                    writer.writeheader()

                for row in reader:
                    writer.writerow(row)
                    total_rows += 1

    print("Combined calibration rows:", total_rows)
    print("Dataset saved at:", combined_path)

    return combined_path


def generate_held_out_stream(cfg, seed):
    run_cfg = replace(cfg, seed=seed)

    result = run_simulation(
        run_cfg, "attack_only", None
    )

    return result

def prepare_stream_records(result):
    feedback_by_key = {
        (fb.node_id, fb.window_end_s): fb
        for fb in result.feedback
    }

    records = []

    for obs in result.observations:
        key = (obs.node_id, obs.window_end_s)

        feedback = feedback_by_key[key]

        records.append((obs, feedback))

    return records

def compare_held_out_stream(cfg, seed):
    run_cfg = replace(cfg, seed=seed)

    calibration_path = EXPERIMENT_DIR / "calibration.csv"

    static, adaptive = create_models(
        run_cfg, calibration_path
    )

    result = generate_held_out_stream(run_cfg, seed)

    records = prepare_stream_records(result)

    runtimes, class_distribution = track_retraining(adaptive)

    static_results, _static_runtime = run_experiment(
        static, records, run_cfg,
        end_time=run_cfg.duration_s
    )

    adaptive_results, _adaptive_runtime = run_experiment(
        adaptive, records, run_cfg,
        end_time=run_cfg.duration_s
    )

    retraining_log = build_retraining_log(
        seed,
        adaptive,
        runtimes,
        class_distribution
    )

    return static_results, adaptive_results, retraining_log

def track_retraining(detector):
    retrain_runtime_ms = []
    class_distribution = []

    original_retrain = detector.retrain_if_due

    def timed_retrain(time_s):
        start = perf_counter()

        retrained = original_retrain(time_s)

        elapsed_ms = (perf_counter() - start) * 1000

        if retrained:
            retrain_runtime_ms.append(elapsed_ms)

            cutoff = time_s - detector.cfg.training_window_s

            labels = [
                fb.label
                for obs, fb in detector.rows
                if cutoff < obs.window_end_s <= time_s
                and fb.available_s <= time_s
            ]

            class_distribution.append({
                "normal_rows": labels.count(0),
                "malicious_rows": labels.count(1)
            })

        return retrained

    detector.retrain_if_due = timed_retrain

    return retrain_runtime_ms, class_distribution

def build_retraining_log(
    seed, adaptive, runtimes, class_distribution
):
    retraining_log = []

    for time_s, rows, runtime_ms, counts in zip(
        adaptive.retrain_times,
        adaptive.retrain_rows,
        runtimes,
        class_distribution,
        strict=True
    ):
        if counts["normal_rows"] + counts["malicious_rows"] != rows:
            raise ValueError("Retraining row count mismatch")

        retraining_log.append({
            "seed": seed,
            "time_s": time_s,
            "training_rows": rows,
            "normal_rows": counts["normal_rows"],
            "malicious_rows": counts["malicious_rows"],
            "runtime_ms": runtime_ms
        })

    return retraining_log

def compare_simulation(cfg, seed):
    run_cfg = replace(cfg, seed=seed)

    calibration_path = EXPERIMENT_DIR / "calibration.csv"

    static, adaptive = create_models(
        run_cfg, calibration_path
    )

    retrain_runtime_ms, class_distribution = track_retraining(adaptive)

    static_result = run_simulation(
        run_cfg, "static", static
    )

    adaptive_result = run_simulation(
        run_cfg, "adaptive", adaptive
    )

    retraining_log = build_retraining_log(
        seed,
        adaptive,
        retrain_runtime_ms,
        class_distribution
    )

    return static_result, adaptive_result, retraining_log

def evaluate_simulation(result, cfg):
    metrics = detection_metrics(
        result.detections, result.feedback
    )

    outcomes = []

    for snapshot in result.snapshots:
        outcomes.extend(snapshot.outcomes)

    network = network_metrics(
        outcomes, cfg.duration_s
    )

    metrics.update(network)

    metrics["runtime_s"] = result.runtime_s

    return metrics

def run_seed_experiments(cfg, seed):
    metric_records = []
    retraining_records = []
        # Baseline experiments
    run_cfg = replace(cfg, seed=seed)

    for mode in ("clean", "attack_only"):
        result = run_simulation(run_cfg, mode, None)

        metrics = evaluate_simulation(result, run_cfg)

        metric_records.append({
            "seed": seed,
            "experiment": "closed_loop",
            "mode": mode,
            **metrics
        })

    # Closed-loop comparison
    static, adaptive, log = compare_simulation(cfg, seed)

    for mode, result in [
        ("static", static),
        ("adaptive", adaptive)
    ]:
        metrics = evaluate_simulation(result, cfg)

        metric_records.append({
            "seed": seed,
            "experiment": "closed_loop",
            "mode": mode,
            **metrics
        })

    for event in log:
        retraining_records.append({
            "experiment": "closed_loop",
            **event
        })

    # Identical held-out stream comparison
    static, adaptive, log = compare_held_out_stream(
        cfg, seed
    )

    for mode, result in [
        ("static", static),
        ("adaptive", adaptive)
    ]:
        metrics = evaluate_results(result)

        metric_records.append({
            "seed": seed,
            "experiment": "held_out",
            "mode": mode,
            **metrics
        })

    for event in log:
        retraining_records.append({
            "experiment": "held_out",
            **event
        })

    return metric_records, retraining_records

def run_multiple_seeds(cfg, seeds):
    all_metrics = []
    all_retraining = []

    for seed in seeds:
        print(f"Running experiments for seed {seed}...")

        metrics, logs = run_seed_experiments(cfg, seed)

        all_metrics.extend(metrics)
        all_retraining.extend(logs)

        print(f"Seed {seed} completed.")

    return all_metrics, all_retraining

def export_records(records, path):
    if not records:
        raise ValueError("No records to export")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(dict.fromkeys(
        key
        for record in records
        for key in record
    ))

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)

    print("Records exported:", len(records))
    print("Saved at:", path)

    return path

def summarize_metrics(records):
    summaries = []

    for experiment in ("closed_loop", "held_out"):
        for mode in ("clean", "attack_only", "static", "adaptive"):

            group = [
                row for row in records
                if row["experiment"] == experiment
                and row["mode"] == mode
            ]

            metric_names = dict.fromkeys(
                key
                for row in group
                for key in row
                if key not in ("seed", "experiment", "mode")
            )

            for metric in metric_names:
                values = [
                    row[metric]
                    for row in group
                    if row.get(metric) is not None
                ]

                if not values:
                    continue

                summaries.append({
                    "experiment": experiment,
                    "mode": mode,
                    "metric": metric,
                    "mean": mean(values),
                    "std": stdev(values) if len(values) > 1 else None,
                    "sample_count": len(values)
                })

    return summaries

if __name__ == "__main__":
    cfg = SimConfig()

    static, adaptive = create_models(cfg)

    print("Static model:", type(static).__name__)
    print("Adaptive model:", type(adaptive).__name__)

    records = load_stream()

    print("Total stream records:", len(records))
    print("First observation:", records[0][0])
    print("First feedback:", records[0][1])
    static_results, static_runtime = run_experiment(
        static, records, cfg
    )

    adaptive_results, adaptive_runtime = run_experiment(
        adaptive, records, cfg
    )

    print("Static predictions:", len(static_results))
    print("Adaptive predictions:", len(adaptive_results))

    print("Retraining times:", adaptive.retrain_times)
    print("Retraining rows:", adaptive.retrain_rows)
    static_metrics = evaluate_results(static_results)
    adaptive_metrics = evaluate_results(adaptive_results)

    print("\nStatic model metrics:")
    print(static_metrics)

    print("\nAdaptive model metrics:")
    print(adaptive_metrics)
    print("\nStatic retraining runtime (ms):", static_runtime)
    print("Adaptive retraining runtime (ms):", adaptive_runtime)