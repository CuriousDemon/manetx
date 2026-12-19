
"""Performance comparison charts for ManetX."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_comparison(metrics_df):
    """Return a Plotly figure comparing measured metrics with units.

    Expected input:
        One row per simulation run.
        Optional label columns: mode, seed, run_id.
        Metric columns use the keys returned by network_metrics()
        and detection_metrics().
    """

    metric_details = {
        "pdr_pct": ("Packet Delivery Ratio", "%"),
        "loss_pct": ("Packet Loss", "%"),
        "goodput_bps": ("Goodput", "bps"),
        "mean_delay_ms": ("Mean Packet Delay", "ms"),
        "precision": ("Precision", "score"),
        "recall": ("Recall", "score"),
        "f1": ("F1 Score", "score"),
        "fpr": ("False Positive Rate", "score"),
        "prediction_coverage": ("Prediction Coverage", "score"),
    }

    fig = make_subplots(
        rows=3,
        cols=3,
        subplot_titles=[
            metric_details[key][0] for key in metric_details
        ],
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )

    if metrics_df is None or metrics_df.empty:
        fig.add_annotation(
            text="No performance data available",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=18),
        )
        fig.update_layout(
            title="ManetX Performance Comparison",
            template="plotly_dark",
        )
        return fig

    if not isinstance(metrics_df, pd.DataFrame):
        raise TypeError("metrics_df must be a pandas DataFrame")

    available_metrics = [
        key for key in metric_details
        if key in metrics_df.columns
    ]

    if not available_metrics:
        raise ValueError(
            "metrics_df must contain at least one supported metric column"
        )

    # Create readable labels for each simulation run.
    if "mode" in metrics_df.columns:
        labels = metrics_df["mode"].astype(str)
    else:
        labels = pd.Series(
            [f"Run {i + 1}" for i in range(len(metrics_df))],
            index=metrics_df.index,
        )

    if "seed" in metrics_df.columns:
        labels = labels + " (Seed " + metrics_df["seed"].astype(str) + ")"
    elif "run_id" in metrics_df.columns:
        labels = labels + " (" + metrics_df["run_id"].astype(str) + ")"

    # Plot each metric separately because their units differ.
    for index, metric in enumerate(available_metrics):
        row = index // 3 + 1
        col = index % 3 + 1

        values = pd.to_numeric(
            metrics_df[metric],
            errors="coerce",
        )

        fig.add_trace(
            go.Bar(
                x=labels.tolist(),
                y=values.tolist(),
                name=metric_details[metric][0],
                showlegend=False,
                hovertemplate=(
                    "%{x}<br>"
                    + metric_details[metric][0]
                    + ": %{y:.3f} "
                    + metric_details[metric][1]
                    + "<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )

        fig.update_yaxes(
            title_text=metric_details[metric][1],
            row=row,
            col=col,
        )

    fig.update_layout(
        title="ManetX Performance Comparison",
        template="plotly_dark",
        height=850,
        showlegend=False,
        margin=dict(t=100, b=60, l=60, r=40),
    )

    return fig
