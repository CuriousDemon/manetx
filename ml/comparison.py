import csv
from time import perf_counter
from pathlib import Path
from config import SimConfig
from common.schemas import Observation, Feedback, FEATURE_KEYS
from ml.detector import create_detector
from evaluation.metrics import detection_metrics

FIXTURE_DIR = Path("data/fixtures/m3")

CALIBRATION_PATH = FIXTURE_DIR / "calibration.csv"
STREAM_PATH = FIXTURE_DIR / "stream.csv"


def create_models(cfg):
    static = create_detector(
        "static", cfg, CALIBRATION_PATH
    )

    adaptive = create_detector(
        "adaptive", cfg, CALIBRATION_PATH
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
def run_experiment(detector, records, cfg):
    predictions = []
    pending = []
    retrain_runtime_ms = []

    end_time = max(
        obs.window_end_s for obs, feedback in records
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