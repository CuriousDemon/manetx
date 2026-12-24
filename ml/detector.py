import csv

from common.schemas import FEATURE_KEYS, Feedback, Observation
from ml.adaptive_model import AdaptiveDetector
from ml.static_model import StaticDetector
from ml.train import train_static, warm_start_adaptive


def create_detector(mode, cfg, calibration_path):
    if mode in ("clean", "attack_only"):
        return None
    if mode not in ("static", "adaptive"):
        raise ValueError("Invalid detection mode")
    # Calibration namespaces node IDs by run; these IDs are not features.
    observations, feedback, ids = [], [], {}
    with open(calibration_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["run_id"], int(row["node_id"]))
            node = ids.setdefault(key, len(ids))
            t = int(row["window_end_s"])
            observations.append(Observation(node, t, {k: float(row[k]) for k in FEATURE_KEYS}))
            feedback.append(Feedback(node, t, int(row["available_s"]), int(row["label"])))
    if mode == "static":
        return StaticDetector(train_static(observations, feedback, cfg.seed), cfg)
    return warm_start_adaptive(AdaptiveDetector(cfg), observations, feedback)
