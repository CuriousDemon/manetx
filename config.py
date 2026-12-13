from dataclasses import dataclass

@dataclass(frozen=True)
class SimConfig:
    num_nodes: int = 50
    area_m: float = 500.0
    range_m: float = 150.0
    duration_s: int = 300
    tick_s: int = 1
    min_speed_mps: float = 1.0
    max_speed_mps: float = 20.0
    packets_per_tick: int = 20
    packet_bytes: int = 512
    hop_delay_ms: float = 5.0
    normal_loss: float = 0.05
    malicious_fraction: float = 0.20
    attack: str = "on_off"
    grayhole_loss: float = 0.50
    on_off_period_s: int = 20
    feature_window_s: int = 5
    min_relay_attempts: int = 3
    label_delay_s: int = 10
    risk_threshold: float = 0.80
    risk_penalty: float = 5.0
    risk_ttl_s: int = 15
    seed: int = 42
    retrain_interval_s: int = 30
    training_window_s: int = 60
    min_training_rows: int = 10
