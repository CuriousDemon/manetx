
"""Performance comparison charts for ManetX."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


METRIC_DETAILS = {
    "pdr_pct": ("Packet Delivery Ratio", "%"),
    "loss_pct": ("Packet Loss", "%"),
    "goodput_bps": ("Goodput", "bps"),
    "mean_delay_ms": ("Mean Packet Delay", "ms"),
    "precision": ("Precision", "score"),
    "recall": ("Recall", "score"),
    "f1": ("F1 Score", "score"),
    "fp": ("False Positives", "count"),
    "fpr": ("False Positive Rate", "score"),
    "prediction_coverage": ("Prediction Coverage", "score"),
}


def plot_comparison(metrics_df):
    """
    Return a Plotly figure comparing measured experiment metrics.

    Expected input:
        One row per simulation run.

        Optional grouping columns:
            config_index, mode, seed, run_id

        Metric columns:
            Keys returned by network_metrics()
            and detection_metrics().

    Multiple seeds are summarized using mean and standard deviation.
    """

    if metrics_df is None or (
        isinstance(metrics_df, pd.DataFrame)
        and metrics_df.empty
    ):
        fig = make_subplots(rows=1, cols=1)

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
        raise TypeError(
            "metrics_df must be a pandas DataFrame"
        )

    available_metrics = [
        metric
        for metric in METRIC_DETAILS
        if metric in metrics_df.columns
    ]

    if not available_metrics:
        raise ValueError(
            "metrics_df must contain at least one supported metric column"
        )

    # Group all seeds belonging to the same configuration and mode.
    group_columns = []

    if "config_index" in metrics_df.columns:
        group_columns.append("config_index")

    if "mode" in metrics_df.columns:
        group_columns.append("mode")

    working_df = metrics_df.copy()

    for metric in available_metrics:
        working_df[metric] = pd.to_numeric(
            working_df[metric],
            errors="coerce",
        )

    if group_columns:
        grouped = (
            working_df
            .groupby(group_columns, sort=True)[available_metrics]
            .agg(["mean", "std"])
            .reset_index()
        )

        labels = []

        for _, item in grouped.iterrows():
            parts = []

            if "config_index" in group_columns:
                parts.append(
                    f"Config {item[('config_index', '')]}"
                )

            if "mode" in group_columns:
                parts.append(
                    str(item[("mode", "")])
                )

            labels.append(" / ".join(parts))

    else:
        # Retain individual-run plotting for older dashboard inputs.
        grouped = working_df.copy()

        for metric in available_metrics:
            grouped[(metric, "mean")] = grouped[metric]
            grouped[(metric, "std")] = 0.0

        labels = []

        for index, item in grouped.iterrows():
            label = f"Run {index + 1}"

            if "mode" in working_df.columns:
                label = str(item["mode"])

            if "seed" in working_df.columns:
                label += f" (Seed {item['seed']})"

            if "run_id" in working_df.columns:
                label += f" ({item['run_id']})"

            labels.append(label)

    total_metrics = len(available_metrics)
    cols = min(3, total_metrics)
    rows = (total_metrics + cols - 1) // cols

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[
            METRIC_DETAILS[metric][0]
            for metric in available_metrics
        ],
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )

    for index, metric in enumerate(available_metrics):
        row = index // cols + 1
        col = index % cols + 1

        means = pd.to_numeric(
            grouped[(metric, "mean")],
            errors="coerce",
        )

        deviations = pd.to_numeric(
            grouped[(metric, "std")],
            errors="coerce",
        ).fillna(0.0)

        metric_name, unit = METRIC_DETAILS[metric]

        fig.add_trace(
            go.Bar(
                x=labels,
                y=means.tolist(),
                error_y={
                    "type": "data",
                    "array": deviations.tolist(),
                    "visible": True,
                },
                name=metric_name,
                showlegend=False,
                hovertemplate=(
                    "%{x}<br>"
                    + metric_name
                    + ": %{y:.3f} "
                    + unit
                    + "<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )

        fig.update_yaxes(
            title_text=unit,
            row=row,
            col=col,
        )

    fig.update_layout(
        title="ManetX Performance Comparison",
        template="plotly_dark",
        height=max(350, rows * 300),
        showlegend=False,
        margin=dict(
            t=100,
            b=60,
            l=60,
            r=40,
        ),
    )

    return fig
