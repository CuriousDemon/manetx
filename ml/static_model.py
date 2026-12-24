from ml.preprocessing import feature_vector
from ml.trust_manager import to_detection


class StaticDetector:
    def __init__(self, trained_model, cfg):
        self.model = trained_model
        self.cfg = cfg

    def predict(self, obs):
        x = feature_vector(obs)
        if self.model is None:
            return to_detection(obs, None, self.cfg)
        index = list(self.model.classes_).index(1)
        risk = float(self.model.predict_proba([x])[0][index])
        return to_detection(obs, risk, self.cfg)

    def learn(self, obs, feedback):
        # The baseline never trains on test data.
        return None

    def retrain_if_due(self, time_s):
        return False
