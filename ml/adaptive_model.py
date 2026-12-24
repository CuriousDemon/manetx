from ml.preprocessing import feature_vector
from ml.train import train_static
from ml.trust_manager import to_detection


class AdaptiveDetector:
    def __init__(self, cfg):
        if (cfg.retrain_interval_s <= 0 or cfg.training_window_s <= 0
                or cfg.min_training_rows < 2 or cfg.tick_s <= 0
                or cfg.retrain_interval_s % cfg.tick_s):
            raise ValueError("Invalid retraining configuration")
        self.cfg = cfg
        self.model = None
        self.rows = []
        self.seen = set()
        self.clock_s = 0
        self.last_attempt_s = 0
        self.retrain_times = []
        self.retrain_rows = []

    def predict(self, obs):
        x = feature_vector(obs)
        if self.model is None:
            return to_detection(obs, None, self.cfg)
        index = list(self.model.classes_).index(1)
        risk = float(self.model.predict_proba([x])[0][index])
        return to_detection(obs, risk, self.cfg)

    def learn(self, obs, feedback):
        key = (obs.node_id, obs.window_end_s)
        if (key != (feedback.node_id, feedback.window_end_s)
                or key in self.seen or feedback.label not in (0, 1)
                or feedback.available_s < feedback.window_end_s):
            raise ValueError("Invalid or duplicate feedback")
        feature_vector(obs)
        # M4 must call only once feedback is due. Copy mutable feature map.
        from common.schemas import Observation
        self.rows.append((Observation(obs.node_id, obs.window_end_s,
                                      dict(obs.features)), feedback))
        self.seen.add(key)

    def retrain_if_due(self, time_s):
        if time_s < self.clock_s or time_s < 0 or time_s % self.cfg.tick_s:
            raise ValueError("Clock must advance on simulation ticks")
        self.clock_s = time_s
        cutoff = time_s - self.cfg.training_window_s
        self.rows = [(o, f) for o, f in self.rows if o.window_end_s > cutoff]
        if time_s <= 0 or time_s % self.cfg.retrain_interval_s:
            return False
        if time_s == self.last_attempt_s:
            return False
        self.last_attempt_s = time_s
        due = [(o, f) for o, f in self.rows
               if o.window_end_s <= time_s and f.available_s <= time_s]
        if len(due) < self.cfg.min_training_rows or {f.label for o, f in due} != {0, 1}:
            return False
        # Stable input order for reproducible fitting.
        due.sort(key=lambda pair: (pair[0].window_end_s, pair[0].node_id))
        new_model = train_static([o for o, f in due], [f for o, f in due], self.cfg.seed)
        self.model = new_model
        self.retrain_times.append(time_s)
        self.retrain_rows.append(len(due))
        return True
