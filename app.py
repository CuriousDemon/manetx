"""M4: Streamlit dashboard entry point."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from common.schemas import PacketOutcome, Detection, Feedback
from dashboard.controls import read_config
from dashboard.network_view import draw_network
from dashboard.charts import plot_comparison
from evaluation.metrics import network_metrics, detection_metrics
from evaluation.experiments import (
    run_experiments,
    build_comparison_config,
)
from evaluation.exports import export_experiments


ROOT = Path(__file__).resolve().parent

CALIBRATION_PATH = (
    ROOT
    / "data"
    / "fixtures"
    / "m3"
    / "calibration.csv"
)

RESULTS_PATH = ROOT / "results"

EXPERIMENT_MODES = [
    "clean",
    "attack_only",
    "static",
    "adaptive",
]

EXPERIMENT_SEEDS = [
    200,
    201,
    202,
    203,
    204,
]


def apply_custom_style():
    """Apply ManetX dark cybersecurity dashboard theme."""

    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #07111f, #101d32, #0b1728);
        color: #eaf2ff;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: #101e33;
        border-right: 1px solid #294765;
    }

    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span {
        color: #eaf2ff !important;
    }

    .stApp h1,
    .stApp h2,
    .stApp h3 {
        color: #42d9ff !important;
    }

    .stApp p,
    .stApp label {
        color: #dceaff;
    }

    [data-baseweb="select"] > div {
        background-color: #172b46 !important;
        border: 1px solid #42a9d5 !important;
    }

    [data-baseweb="select"] div,
    [data-baseweb="select"] span {
        color: #ffffff !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"] {
        background-color: #172b46 !important;
    }

    [role="option"] {
        background-color: #172b46 !important;
        color: #ffffff !important;
    }

    [role="option"]:hover {
        background-color: #087eae !important;
    }

    .stNumberInput input {
        background-color: #172b46 !important;
        color: #ffffff !important;
        border: 1px solid #355574 !important;
    }

    [data-testid="stMetric"] {
        background: #172b46 !important;
        border: 1px solid #294765;
        padding: 20px;
        border-radius: 14px;
    }

    [data-testid="stMetricLabel"] {
        color: #b9cce3 !important;
    }

    [data-testid="stMetricValue"] {
        color: #42d9ff !important;
    }

    .dashboard-card {
        background: #172b46;
        border: 1px solid #315879;
        border-radius: 14px;
        padding: 22px;
        margin-bottom: 15px;
        color: #eaf2ff !important;
    }

    .dashboard-card h3 {
        color: #42d9ff !important;
    }

    .dashboard-card p {
        color: #eaf2ff !important;
    }

    .info-card {
        background: #142b43;
        border: 1px solid #42a9d5;
        border-left: 5px solid #42d9ff;
        border-radius: 12px;
        padding: 20px 24px;
        margin: 12px 0 22px 0;
        color: #eaf2ff !important;
    }

    .info-card p {
        color: #eaf2ff !important;
        font-size: 15px;
        line-height: 1.6;
        margin: 0;
    }

    .section-heading {
        color: #42d9ff !important;
        font-size: 23px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 12px;
    }

    [data-testid="stCaptionContainer"] {
        color: #a9bfd9 !important;
    }

    hr {
        border-color: #294765 !important;
    }

    [data-testid="stDownloadButton"] button {
        background-color: #173b5c !important;
        color: #ffffff !important;
        border: 2px solid #42d9ff !important;
        border-radius: 9px !important;
        font-weight: 700 !important;
        min-height: 45px !important;
    }

    [data-testid="stDownloadButton"] button p,
    [data-testid="stDownloadButton"] button span,
    [data-testid="stDownloadButton"] button div {
        color: #ffffff !important;
    }

    [data-testid="stDownloadButton"] button:hover {
        background-color: #087eae !important;
        border: 2px solid #42d9ff !important;
    }

    [data-testid="stDownloadButton"] button:focus {
        outline: 2px solid #42d9ff !important;
        outline-offset: 3px !important;
    }

    [data-testid="stAlert"] {
        background-color: #123d35 !important;
        border: 1px solid #35d39a !important;
        border-radius: 10px !important;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div {
        color: #ffffff !important;
    }

    #MainMenu,
    footer {
        visibility: hidden;
    }
    </style>
    """, unsafe_allow_html=True)


def show_info_card(message):
    """Display readable information inside a custom dark card."""

    st.markdown(
        f"""
        <div class="info-card">
            <p>{message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_snapshot():
    """Load the official M4 network snapshot fixture."""

    fixture_path = (
        ROOT
        / "data"
        / "fixtures"
        / "m4"
        / "snapshot.json"
    )

    with fixture_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_performance_metrics():
    """Load synthetic M4 fixtures and calculate performance metrics."""

    fixture_dir = ROOT / "data" / "fixtures" / "m4"

    def read_csv(filename):
        with (fixture_dir / filename).open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            return list(csv.DictReader(file))

    outcomes = []

    for row in read_csv("outcomes.csv"):
        outcomes.append(
            PacketOutcome(
                packet_id=int(row["packet_id"]),
                time_s=int(row["time_s"]),
                size_bytes=int(row["size_bytes"]),
                delivered=bool(int(row["delivered"])),
                delay_ms=(
                    float(row["delay_ms"])
                    if row["delay_ms"]
                    else None
                ),
                reason=row["reason"],
                route=(
                    tuple(map(int, row["route"].split(";")))
                    if row["route"]
                    else ()
                ),
            )
        )

    detections = []

    for row in read_csv("detections.csv"):
        detections.append(
            Detection(
                node_id=int(row["node_id"]),
                window_end_s=int(row["window_end_s"]),
                prediction=(
                    int(row["prediction"])
                    if row["prediction"]
                    else None
                ),
                risk=(
                    float(row["risk"])
                    if row["risk"]
                    else None
                ),
                status=row["status"],
            )
        )

    feedback = []

    for row in read_csv("feedback.csv"):
        feedback.append(
            Feedback(
                node_id=int(row["node_id"]),
                window_end_s=int(row["window_end_s"]),
                available_s=int(row["available_s"]),
                label=int(row["label"]),
            )
        )

    network = network_metrics(
        outcomes,
        duration_s=5,
    )

    detection = detection_metrics(
        detections,
        feedback,
    )

    return network, detection


def display_percentage(value):
    """Format a ratio as a percentage or N/A."""

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:.2%}"


def display_number(value, unit=""):
    """Format a numeric metric or N/A."""

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:.2f} {unit}".strip()


def render_experiment_results(cfg):
    """Run, display and export actual multi-seed experiments."""

    st.divider()

    st.markdown(
        '<div class="section-heading">'
        '🧪 Actual Multi-Seed Experiment Results'
        '</div>',
        unsafe_allow_html=True,
    )

    show_info_card(
        "This section runs actual simulation experiments. "
        "It compares clean, attack-only, static and adaptive modes "
        "using the same five random seeds. These results are separate "
        "from the synthetic M4 fixture metrics displayed above."
    )

    # Restore an attack-enabled configuration for comparisons.
    comparison_cfg = build_comparison_config(cfg)

    st.write(
        f"**Simulation duration:** "
        f"{comparison_cfg.duration_s} seconds"
    )
    st.write(f"**Test seeds:** {EXPERIMENT_SEEDS}")
    st.write(
        f"**Experiment modes:** {', '.join(EXPERIMENT_MODES)}"
    )

    st.caption(
        "One configuration × four modes × five seeds = 20 runs."
    )

    if not CALIBRATION_PATH.exists():
        st.error(
            "Calibration file not found: "
            f"{CALIBRATION_PATH}"
        )
        return

    # Experiments run only after an explicit button click.
    if st.button(
        "Run Actual Experiments",
        type="primary",
        use_container_width=True,
    ):
        try:
            with st.spinner(
                "Running 20 simulation experiments. Please wait..."
            ):
                experiment_df = run_experiments(
                    configs=[comparison_cfg],
                    modes=EXPERIMENT_MODES,
                    calibration_path=str(CALIBRATION_PATH),
                    seeds=EXPERIMENT_SEEDS,
                )

                export_dir = export_experiments(
                    experiment_df,
                    RESULTS_PATH,
                )

                st.session_state["m4_experiment_df"] = experiment_df
                st.session_state["m4_experiment_dir"] = str(export_dir)
                st.session_state["m4_experiment_config"] = asdict(
                    comparison_cfg
                )
                st.session_state["m4_experiment_seeds"] = list(
                    EXPERIMENT_SEEDS
                )
                st.session_state["m4_experiment_modes"] = list(
                    EXPERIMENT_MODES
                )

            show_info_card(
                "✅ All experiments completed and exported successfully."
            )

        except Exception as error:
            st.error(f"Unable to run experiments: {error}")
            return

    if "m4_experiment_df" not in st.session_state:
        st.info(
            "Click 'Run Actual Experiments' to generate "
            "the actual multi-seed comparison results."
        )
        return

    experiment_df = st.session_state["m4_experiment_df"]

    export_dir = Path(
        st.session_state["m4_experiment_dir"]
    )

    if not export_dir.exists():
        st.warning(
            "The previous experiment export directory is missing. "
            "Run the experiments again."
        )
        return

    # Display the configuration associated with stored results.
    stored_config = st.session_state.get(
        "m4_experiment_config"
    )

    stored_seeds = st.session_state.get(
        "m4_experiment_seeds",
        [],
    )

    stored_modes = st.session_state.get(
        "m4_experiment_modes",
        [],
    )

    st.subheader("Configuration Used for These Results")

    if stored_config is not None:

        with st.expander(
            "View stored experiment configuration",
            expanded=False,
        ):
            st.json(stored_config)

        current_config = asdict(comparison_cfg)

        # The run seed is overridden by the five experiment seeds.
        current_signature = {
            key: value
            for key, value in current_config.items()
            if key != "seed"
        }

        stored_signature = {
            key: value
            for key, value in stored_config.items()
            if key != "seed"
        }

        configuration_changed = (
            current_signature != stored_signature
            or list(EXPERIMENT_SEEDS) != list(stored_seeds)
            or list(EXPERIMENT_MODES) != list(stored_modes)
        )

        if configuration_changed:
            st.warning(
                "Sidebar settings have changed since these results "
                "were generated. The displayed results still belong "
                "to the stored configuration shown above. "
                "Click 'Run Actual Experiments' to generate results "
                "using the current settings."
            )
        else:
            st.success(
                "The current experiment settings match the "
                "configuration used for these results."
            )

    else:
        st.warning(
            "Configuration metadata is unavailable for these cached "
            "results. Run the experiments again to save it."
        )

    st.divider()

    st.subheader("Experiment Run Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Runs", len(experiment_df))
    col2.metric(
        "Simulation Modes",
        experiment_df["mode"].nunique(),
    )
    col3.metric(
        "Test Seeds",
        experiment_df["seed"].nunique(),
    )

    st.subheader("Individual Experiment Results")

    display_columns = [
        "mode",
        "seed",
        "pdr_pct",
        "loss_pct",
        "goodput_bps",
        "mean_delay_ms",
        "precision",
        "recall",
        "f1",
        "fp",
        "fpr",
        "prediction_coverage",
        "runtime_s",
        "retrain_count",
    ]

    available_columns = [
        column
        for column in display_columns
        if column in experiment_df.columns
    ]

    st.dataframe(
        experiment_df[available_columns],
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.subheader(
        "Performance Comparison: Mean and Standard Deviation"
    )

    comparison_fig = plot_comparison(experiment_df)

    st.plotly_chart(
        comparison_fig,
        use_container_width=True,
    )

    st.divider()

    st.subheader("Mean and Variability Summary")

    summary_metrics = [
        "pdr_pct",
        "loss_pct",
        "goodput_bps",
        "mean_delay_ms",
        "precision",
        "recall",
        "f1",
        "fp",
        "fpr",
        "prediction_coverage",
        "runtime_s",
    ]

    available_summary_metrics = [
        metric
        for metric in summary_metrics
        if metric in experiment_df.columns
    ]

    summary_df = (
        experiment_df
        .groupby("mode")[available_summary_metrics]
        .agg(["mean", "std", "count"])
    )

    summary_df.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary_df.columns
    ]

    summary_df = summary_df.reset_index()

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.subheader("Adaptive Model Retraining")

    adaptive_df = experiment_df[
        experiment_df["mode"] == "adaptive"
    ]

    if adaptive_df.empty:
        st.info("No adaptive experiment records are available.")
    else:
        retraining_columns = [
            column
            for column in [
                "seed",
                "retrain_count",
                "retrain_times",
                "retrain_sample_counts",
                "runtime_s",
            ]
            if column in adaptive_df.columns
        ]

        st.dataframe(
            adaptive_df[retraining_columns],
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    st.subheader("Download Experiment Results")

    experiments_file = export_dir / "experiments.csv"
    summary_file = export_dir / "summary.csv"
    retraining_file = export_dir / "retraining.csv"
    summary_json_file = export_dir / "summary.json"

    download_col1, download_col2 = st.columns(2)

    with download_col1:

        if experiments_file.exists():
            st.download_button(
                "Download All Experiment Runs",
                data=experiments_file.read_bytes(),
                file_name="experiments.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_experiments",
            )

        if summary_file.exists():
            st.download_button(
                "Download Mean and Standard Deviation",
                data=summary_file.read_bytes(),
                file_name="summary.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_summary",
            )

    with download_col2:

        if retraining_file.exists():
            st.download_button(
                "Download Adaptive Retraining Log",
                data=retraining_file.read_bytes(),
                file_name="retraining.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_retraining",
            )

        if summary_json_file.exists():
            st.download_button(
                "Download Summary JSON",
                data=summary_json_file.read_bytes(),
                file_name="summary.json",
                mime="application/json",
                use_container_width=True,
                key="download_summary_json",
            )

    st.caption(f"Experiment files saved in: {export_dir}")


def main():

    st.set_page_config(
        page_title="ManetX Dashboard",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_custom_style()

    st.title("📡 ManetX")

    st.subheader(
        "Malicious Node Detection in Dynamic MANET Networks"
    )

    st.markdown(
        "An intelligent monitoring dashboard for detecting "
        "malicious nodes in dynamic Mobile Ad-hoc Networks."
    )

    st.divider()

    # Read simulation configuration.
    cfg, mode = read_config()

    # Simulation overview.
    st.markdown(
        '<div class="section-heading">⚙️ Simulation Overview</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Network Nodes", cfg.num_nodes)
    col2.metric("Simulation Duration", f"{cfg.duration_s} s")
    col3.metric("Tick Interval", f"{cfg.tick_s} s")

    col4.metric(
        "Simulation Mode",
        mode.replace("_", " ").title(),
    )

    st.divider()

    # Network configuration.
    st.markdown(
        '<div class="section-heading">🔧 Network Configuration</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:
        st.markdown(
            """
            <div class="dashboard-card">
                <h3>🌐 Network Parameters</h3>
            """,
            unsafe_allow_html=True,
        )

        st.write(f"**Network Area:** {cfg.area_m} m")
        st.write(f"**Transmission Range:** {cfg.range_m} m")
        st.write(f"**Packet Size:** {cfg.packet_bytes} bytes")
        st.write(f"**Packets Per Tick:** {cfg.packets_per_tick}")

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown(
            """
            <div class="dashboard-card">
                <h3>🛡️ Security Parameters</h3>
            """,
            unsafe_allow_html=True,
        )

        st.write(f"**Attack Type:** {cfg.attack}")

        st.write(
            f"**Malicious Node Fraction:** "
            f"{cfg.malicious_fraction:.0%}"
        )

        st.write(f"**Risk Threshold:** {cfg.risk_threshold}")
        st.write(f"**Random Seed:** {cfg.seed}")

        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # Network visualization.
    st.markdown(
        '<div class="section-heading">🌐 Network Visualization</div>',
        unsafe_allow_html=True,
    )

    try:
        snapshot = load_snapshot()

        latest_predictions = []

        fig = draw_network(
            snapshot,
            latest_predictions,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.caption(
            f"Snapshot time: {snapshot['time_s']} seconds | "
            f"Nodes: {len(snapshot['nodes'])} | "
            f"Connections: {len(snapshot['edges'])}"
        )

    except (FileNotFoundError, json.JSONDecodeError) as error:
        st.error(f"Unable to load network snapshot: {error}")

    st.divider()

    # Existing synthetic fixture metrics.
    st.markdown(
        '<div class="section-heading">📊 Performance Metrics</div>',
        unsafe_allow_html=True,
    )

    try:
        network, detection = load_performance_metrics()

        show_info_card(
            "The following values are calculated from the official "
            "synthetic M4 test fixtures. They are sample test results, "
            "not measured research experiment results."
        )

        st.markdown("### 🌐 Network Performance")

        col1, col2, col3 = st.columns(3)

        col1.metric("Packets Generated", network["generated"])
        col2.metric("Packets Delivered", network["delivered"])

        col3.metric(
            "Packet Delivery Ratio",
            display_number(network["pdr_pct"], "%"),
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Packet Loss",
            display_number(network["loss_pct"], "%"),
        )

        col2.metric(
            "Goodput",
            display_number(network["goodput_bps"], "bps"),
        )

        col3.metric(
            "Mean Packet Delay",
            display_number(network["mean_delay_ms"], "ms"),
        )

        st.divider()

        st.markdown("### 🛡️ Malicious Node Detection")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("True Positives", detection["tp"])
        col2.metric("False Positives", detection["fp"])
        col3.metric("True Negatives", detection["tn"])
        col4.metric("False Negatives", detection["fn"])

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Precision",
            display_percentage(detection["precision"]),
        )

        col2.metric(
            "Recall",
            display_percentage(detection["recall"]),
        )

        col3.metric(
            "F1 Score",
            display_percentage(detection["f1"]),
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "False Positive Rate",
            display_percentage(detection["fpr"]),
        )

        col2.metric(
            "Prediction Coverage",
            display_percentage(detection["prediction_coverage"]),
        )

        st.divider()

        st.markdown("### 📈 Fixture Performance Chart")

        chart_data = {
            **network,
            **detection,
        }

        metrics_df = pd.DataFrame([chart_data])

        comparison_fig = plot_comparison(metrics_df)

        st.plotly_chart(
            comparison_fig,
            use_container_width=True,
        )

    except (
        FileNotFoundError,
        json.JSONDecodeError,
        ValueError,
        KeyError,
    ) as error:
        st.error(
            f"Unable to calculate performance metrics: {error}"
        )

    # Actual multi-seed experiment section.
    render_experiment_results(cfg)

    st.divider()

    st.caption(
        "ManetX | Dynamic MANET Security Monitoring | "
        "Decision Tree Detection"
    )


if __name__ == "__main__":
    main()