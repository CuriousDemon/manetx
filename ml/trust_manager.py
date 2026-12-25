import math

from common.schemas import Detection


def to_detection(obs, risk, cfg):
    if risk is None:
        return Detection(obs.node_id, obs.window_end_s, None, None, "unknown")
    risk = float(risk)
    if not math.isfinite(risk) or not 0 <= risk <= 1:
        raise ValueError("Risk must be in [0, 1]")
    if not 0.3 <= cfg.risk_threshold <= 1:
        raise ValueError("Risk threshold must be in [0.3, 1]")
    status = "high_risk" if risk >= cfg.risk_threshold else (
        "suspicious" if risk >= 0.3 else "normal")
    return Detection(obs.node_id, obs.window_end_s,
                     int(status == "high_risk"), risk, status)
