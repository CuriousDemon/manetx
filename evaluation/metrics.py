"""Canonical public API. Implement bodies; do not rename signatures."""

def network_metrics(outcomes, duration_s):
    """Return dict. Counts, PDR, loss, goodput and mean delay."""
    raise NotImplementedError("M4: network_metrics")

def detection_metrics(detections, feedback):
    """Return dict. Aligned binary scores and prediction coverage."""
    raise NotImplementedError("M4: detection_metrics")

