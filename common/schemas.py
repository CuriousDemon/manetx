from dataclasses import dataclass
from typing import Literal

@dataclass(frozen=True)
class Packet:
    packet_id: int
    source: int
    destination: int
    created_s: int
    size_bytes: int

@dataclass(frozen=True)
class NodeState:
    node_id: int
    x_m: float
    y_m: float
    speed_mps: float
    neighbors: tuple[int, ...]

@dataclass(frozen=True)
class HopEvent:
    time_s: int
    packet_id: int
    from_node: int
    to_node: int
    is_relay: bool
    forwarded: bool
    link_available: bool
    delay_ms: float

@dataclass(frozen=True)
class PacketOutcome:
    packet_id: int
    time_s: int
    size_bytes: int
    delivered: bool
    delay_ms: float | None
    reason: Literal["delivered", "no_route", "hop_failed"]
    route: tuple[int, ...]

@dataclass(frozen=True)
class StepResult:
    time_s: int
    nodes: tuple[NodeState, ...]
    edges: tuple[tuple[int, int], ...]
    events: tuple[HopEvent, ...]
    outcomes: tuple[PacketOutcome, ...]

FeatureMap = dict[str, float]
FEATURE_KEYS = (
    "relay_attempts", "forwarding_ratio", "drop_ratio",
    "neighbor_count", "neighbor_churn", "link_failure_rate",
    "average_delay_ms", "node_speed_mps",
)

@dataclass(frozen=True)
class Observation:
    node_id: int
    window_end_s: int
    features: FeatureMap

@dataclass(frozen=True)
class Feedback:
    node_id: int
    window_end_s: int
    available_s: int
    label: int

@dataclass(frozen=True)
class Detection:
    node_id: int
    window_end_s: int
    prediction: int | None
    risk: float | None
    status: Literal["unknown", "normal", "suspicious", "high_risk"]

@dataclass(frozen=True)
class RunResult:
    snapshots: tuple[StepResult, ...]
    observations: tuple[Observation, ...]
    detections: tuple[Detection, ...]
    feedback: tuple[Feedback, ...]
    runtime_s: float
