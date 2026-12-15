
"""M4: Streamlit dashboard entry point."""

import json
from pathlib import Path

import streamlit as st

from dashboard.controls import read_config
from dashboard.network_view import draw_network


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

    #MainMenu, footer {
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
        Path(__file__).resolve().parent
        / "data"
        / "fixtures"
        / "m4"
        / "snapshot.json"
    )

    with fixture_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():

    st.set_page_config(
        page_title="ManetX Dashboard",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_custom_style()

    # Dashboard header
    st.title("📡 ManetX")

    st.subheader(
        "Malicious Node Detection in Dynamic MANET Networks"
    )

    st.markdown(
        "An intelligent monitoring dashboard for detecting "
        "malicious nodes in dynamic Mobile Ad-hoc Networks."
    )

    st.divider()

    # Read simulation configuration
    cfg, mode = read_config()

    # Simulation overview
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

    # Network configuration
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

    # Network visualization using official M4 fixture
    st.markdown(
        '<div class="section-heading">🌐 Network Visualization</div>',
        unsafe_allow_html=True,
    )

    try:
        snapshot = load_snapshot()

        # No detector predictions are connected yet.
        latest_predictions = []

        fig = draw_network(snapshot, latest_predictions)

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

    # Performance metrics
    st.markdown(
        '<div class="section-heading">📊 Performance Metrics</div>',
        unsafe_allow_html=True,
    )

    show_info_card(
        "Network performance and malicious-node detection metrics "
        "will be displayed here after evaluation integration."
    )

    st.divider()

    st.caption(
        "ManetX | Dynamic MANET Security Monitoring | "
        "Decision Tree Detection"
    )


if __name__ == "__main__":
    main()


