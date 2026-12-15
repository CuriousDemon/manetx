
"""Network topology visualization for the ManetX dashboard."""

import plotly.graph_objects as go


def draw_network(snapshot, latest_predictions):
    """
    Return a Plotly figure showing network nodes, edges,
    and predicted malicious-node status.

    The input snapshot is never modified.
    """

    # Support both dictionary snapshots and StepResult objects.
    if isinstance(snapshot, dict):
        nodes = snapshot.get("nodes", [])
        edges = snapshot.get("edges", [])
        time_s = snapshot.get("time_s", 0)
    else:
        nodes = snapshot.nodes
        edges = snapshot.edges
        time_s = snapshot.time_s

    # Convert predictions into a node_id -> prediction mapping.
    predictions = {}

    if latest_predictions is not None:
        if isinstance(latest_predictions, dict):
            predictions = latest_predictions
        else:
            for prediction in latest_predictions:
                if isinstance(prediction, dict):
                    node_id = prediction["node_id"]
                else:
                    node_id = prediction.node_id

                predictions[node_id] = prediction

    # Extract node information without modifying the snapshot.
    node_data = []

    for node in nodes:
        if isinstance(node, dict):
            node_id = node["node_id"]
            x = node["x_m"]
            y = node["y_m"]
        else:
            node_id = node.node_id
            x = node.x_m
            y = node.y_m

        prediction = predictions.get(node_id)

        if isinstance(prediction, dict):
            status = prediction.get("status", "unknown")
            predicted_value = prediction.get("prediction")
        elif prediction is not None and hasattr(prediction, "status"):
            status = prediction.status
            predicted_value = prediction.prediction
        else:
            status = "unknown"
            predicted_value = prediction

        if status == "unknown" and predicted_value is not None:
            status = "malicious" if predicted_value == 1 else "normal"

        if status == "high_risk":
            color = "#ff3b5c"
        elif status == "suspicious":
            color = "#ffb020"
        elif status == "normal":
            color = "#22d3a6"
        elif status == "malicious":
            color = "#ff3b5c"
        else:
            color = "#8b9bb4"

        node_data.append({
            "id": node_id,
            "x": x,
            "y": y,
            "status": status,
            "color": color,
        })

    # Create network edge coordinates.
    edge_x = []
    edge_y = []

    positions = {
        node["id"]: (node["x"], node["y"])
        for node in node_data
    }

    for edge in edges:
        source, target = edge

        if source not in positions or target not in positions:
            continue

        x1, y1 = positions[source]
        x2, y2 = positions[target]

        edge_x.extend([x1, x2, None])
        edge_y.extend([y1, y2, None])

    # Build Plotly figure.
    fig = go.Figure()

    # Draw network connections.
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(
                color="#42617f",
                width=3,
            ),
            hoverinfo="none",
            name="Network Links",
        )
    )

    # Draw network nodes.
    fig.add_trace(
        go.Scatter(
            x=[node["x"] for node in node_data],
            y=[node["y"] for node in node_data],
            mode="markers+text",
            text=[f"Node {node['id']}" for node in node_data],
            textposition="top center",
            textfont=dict(
                color="#eaf2ff",
                size=12,
            ),
            marker=dict(
                size=24,
                color=[node["color"] for node in node_data],
                line=dict(
                    color="#ffffff",
                    width=1.5,
                ),
            ),
            customdata=[
                [node["id"], node["status"]]
                for node in node_data
            ],
            hovertemplate=(
                "<b>Node %{customdata[0]}</b><br>"
                "Status: %{customdata[1]}<br>"
                "X: %{x}<br>"
                "Y: %{y}<extra></extra>"
            ),
            name="Network Nodes",
        )
    )

    # Dark dashboard layout.
    fig.update_layout(
        title=dict(
            text=f"MANET Network Topology | Time: {time_s}s",
            font=dict(
                color="#42d9ff",
                size=20,
            ),
        ),
        paper_bgcolor="#101d32",
        plot_bgcolor="#101d32",
        font=dict(color="#eaf2ff"),
        xaxis=dict(
            title="X Position (m)",
            gridcolor="#294765",
            zerolinecolor="#294765",
        ),
        yaxis=dict(
            title="Y Position (m)",
            gridcolor="#294765",
            zerolinecolor="#294765",
            scaleanchor="x",
            scaleratio=1,
        ),
        legend=dict(
            font=dict(color="#eaf2ff"),
            bgcolor="#172b46",
        ),
        margin=dict(l=30, r=30, t=60, b=30),
        height=500,
    )

    # Add status legend.
    for status, color in [
        ("Normal", "#22d3a6"),
        ("Suspicious", "#ffb020"),
        ("High Risk / Malicious", "#ff3b5c"),
        ("Unknown", "#8b9bb4"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=12, color=color),
                name=status,
                showlegend=True,
            )
        )

    return fig


