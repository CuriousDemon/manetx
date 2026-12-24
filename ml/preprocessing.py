import math

from common.schemas import FEATURE_KEYS


def feature_vector(obs):
    if set(obs.features) != set(FEATURE_KEYS):
        raise ValueError("Invalid feature keys")
    result = [float(obs.features[k]) for k in FEATURE_KEYS]
    if not all(math.isfinite(v) for v in result):
        raise ValueError("Features must be finite")
    return result
