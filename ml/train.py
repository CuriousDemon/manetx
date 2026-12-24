from sklearn.tree import DecisionTreeClassifier

from ml.preprocessing import feature_vector

TREE_MAX_DEPTH = 5

def train_static(observations, feedback, seed):
    # Keys must be unique within this training batch.
    labels = {}
    for f in feedback:
        key = (f.node_id, f.window_end_s)
        if key in labels or f.label not in (0, 1) or f.available_s < f.window_end_s:
            raise ValueError("Invalid or duplicate feedback")
        labels[key] = f.label
    X, y, seen = [], [], set()
    for o in observations:
        key = (o.node_id, o.window_end_s)
        if key in seen or key not in labels:
            raise ValueError("Duplicate observation or missing feedback")
        seen.add(key)
        X.append(feature_vector(o))
        y.append(labels[key])
    if seen != set(labels) or set(y) != {0, 1}:
        raise ValueError("Training requires matched rows and both classes")
    return DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH,
                                  random_state=seed).fit(X, y)

def warm_start_adaptive(detector, observations, feedback):
    detector.model = train_static(observations, feedback, detector.cfg.seed)
    detector.rows.clear()
    detector.seen.clear()
    detector.last_attempt_s = 0
    detector.clock_s = 0
    detector.retrain_times.clear()
    detector.retrain_rows.clear()
    return detector
