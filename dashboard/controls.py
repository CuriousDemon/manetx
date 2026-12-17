

"""Dashboard controls for simulation configuration."""

from dataclasses import replace

import streamlit as st

from config import SimConfig


def read_config() -> tuple[SimConfig, str]:
    """Read dashboard widgets and return validated simulation config and mode."""

    st.sidebar.header("Simulation Controls")

    modes = ["clean", "attack_only", "static", "adaptive"]

    mode = st.sidebar.selectbox(
        "Simulation Mode",
        options=modes,
        index=3,
    )

    defaults = SimConfig()

    num_nodes = st.sidebar.number_input(
        "Number of Nodes",
        min_value=2,
        max_value=500,
        value=defaults.num_nodes,
        step=1,
    )

    duration_s = st.sidebar.number_input(
        "Simulation Duration (seconds)",
        min_value=1,
        max_value=3600,
        value=defaults.duration_s,
        step=10,
    )

    tick_s = st.sidebar.number_input(
        "Tick Interval (seconds)",
        min_value=1,
        max_value=60,
        value=defaults.tick_s,
        step=1,
    )

    seed = st.sidebar.number_input(
        "Random Seed",
        min_value=0,
        max_value=1000000,
        value=defaults.seed,
        step=1,
    )

    # Validate simulation duration against tick interval.
    if tick_s > duration_s:
        st.sidebar.error("Tick interval cannot exceed simulation duration.")
        st.stop()

    if duration_s % tick_s != 0:
        st.sidebar.error(
            "Simulation duration must be divisible by the tick interval."
        )
        st.stop()

    # Validate feature window against tick interval.
    if defaults.feature_window_s % tick_s != 0:
        st.sidebar.error(
            "Feature window must be divisible by the tick interval."
        )
        st.stop()

    cfg = replace(
        defaults,
        num_nodes=int(num_nodes),
        duration_s=int(duration_s),
        tick_s=int(tick_s),
        seed=int(seed),
    )

    if mode == "clean":
        cfg = replace(cfg, attack="none")

    return cfg, mode
