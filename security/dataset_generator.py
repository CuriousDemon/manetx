"""Canonical public API. Implement bodies; do not rename signatures."""

def make_feedback(obs, attempts, controller, cfg):
    """Return Feedback. Active at any eligible attempt; available at end+delay."""
    raise NotImplementedError("M2: make_feedback")

def export_dataset(observations, feedback, path, run_id):
    """Return None. Write exact CSV header; reject duplicate or missing keys."""
    raise NotImplementedError("M2: export_dataset")

