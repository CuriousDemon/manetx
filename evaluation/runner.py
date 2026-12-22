
"""Canonical public API. Orchestrate a complete MANET simulation run."""

from dataclasses import replace
from time import perf_counter

from common.schemas import RunResult
from security.attacks import AttackController
from security.behavior_monitor import BehaviorMonitor
from security.dataset_generator import make_feedback
from simulation.simulator import Simulator


VALID_MODES = {"clean", "attack_only", "static", "adaptive"}


def run_simulation(cfg, mode, detector):
    """
    Run one complete simulation.

    Modes:
        clean       : No malicious nodes and no detector.
        attack_only : Attacks enabled, but no detector.
        static      : Attacks enabled with a static detector.
        adaptive    : Attacks enabled with an adaptive detector.

    Returns:
        RunResult containing snapshots, observations, detections,
        feedback and runtime.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid simulation mode: {mode}")

    if mode in ("clean", "attack_only") and detector is not None:
        raise ValueError(f"{mode} mode must not use a detector")

    if mode in ("static", "adaptive") and detector is None:
        raise ValueError(f"{mode} mode requires a detector")

    # Validate timing configuration before initializing the simulation.
    if cfg.tick_s <= 0:
        raise ValueError("tick_s must be greater than zero")

    if cfg.feature_window_s <= 0:
        raise ValueError("feature_window_s must be greater than zero")

    if cfg.feature_window_s % cfg.tick_s != 0:
        raise ValueError(
            "feature_window_s must be divisible by tick_s"
        )

    # Clean mode uses a copied configuration; the original is unchanged.
    run_cfg = replace(cfg, attack="none") if mode == "clean" else cfg

    started = perf_counter()

    simulator = Simulator(run_cfg)
    controller = AttackController(run_cfg)
    monitor = BehaviorMonitor(run_cfg)

    snapshots = []
    observations = []
    detections = []
    all_feedback = []

    # Feedback waiting for its scheduled availability time.
    pending_feedback = []

    # Latest detection risk for each node.
    risks = {}

    # Remember the window associated with each risk.
    risk_window_times = {}

    current_s = 0

    while current_s < run_cfg.duration_s:

        # Remove expired risks before routing the next simulation tick.
        expired_nodes = [
            node_id
            for node_id, window_end_s in risk_window_times.items()
            if current_s - window_end_s >= run_cfg.risk_ttl_s
        ]

        for node_id in expired_nodes:
            risks.pop(node_id, None)
            risk_window_times.pop(node_id, None)

        # M1 advances the network by one tick.
        step = simulator.step(
            attack_policy=controller.should_forward,
            risks=risks.copy(),
        )

        snapshots.append(step)
        monitor.ingest(step)

        current_s = step.time_s

        # Process only feedback available at this simulation time.
        due_feedback = [
            item for item in pending_feedback
            if item.available_s <= current_s
        ]

        pending_feedback = [
            item for item in pending_feedback
            if item.available_s > current_s
        ]

        due_feedback.sort(
            key=lambda item: (
                item.available_s,
                item.window_end_s,
                item.node_id,
            )
        )

        if detector is not None:
            for feedback in due_feedback:
                # Find the observation associated with this feedback.
                matching = next(
                    (
                        obs for obs in observations
                        if obs.node_id == feedback.node_id
                        and obs.window_end_s == feedback.window_end_s
                    ),
                    None,
                )

                if matching is not None:
                    detector.learn(matching, feedback)

            # Called at every tick boundary, even without a new window.
            detector.retrain_if_due(current_s)

        # Generate features only when a feature window closes.
        if current_s % run_cfg.feature_window_s == 0:
            window_observations = monitor.close_window(current_s)

            for obs in window_observations:
                observations.append(obs)

                if detector is not None:
                    detection = detector.predict(obs)
                    detections.append(detection)

                    # The new risk affects routing from the next tick.
                    if detection.risk is not None:
                        risks[obs.node_id] = detection.risk
                        risk_window_times[obs.node_id] = obs.window_end_s

                # Create delayed ground-truth feedback.
                attempts = monitor.relay_attempts(
                    obs.node_id,
                    obs.window_end_s,
                )

                feedback = make_feedback(
                    obs,
                    attempts,
                    controller,
                    run_cfg,
                )

                all_feedback.append(feedback)
                pending_feedback.append(feedback)

    runtime = perf_counter() - started

    return RunResult(
        snapshots=tuple(snapshots),
        observations=tuple(observations),
        detections=tuple(detections),
        feedback=tuple(all_feedback),
        runtime_s=runtime,
    )
