
"""Canonical public API. Implement bodies; do not rename signatures."""


def network_metrics(outcomes, duration_s):
    """Return counts, PDR, loss, goodput and mean delay."""

    generated = len(outcomes)

    delivered_outcomes = [
        outcome for outcome in outcomes if outcome.delivered
    ]

    delivered = len(delivered_outcomes)

    # Packet delivery ratio and packet loss percentage
    if generated > 0:
        pdr_pct = (delivered / generated) * 100
        loss_pct = ((generated - delivered) / generated) * 100
    else:
        pdr_pct = None
        loss_pct = None

    # Goodput in bits per second
    if duration_s > 0:
        delivered_bytes = sum(
            outcome.size_bytes for outcome in delivered_outcomes
        )
        goodput_bps = (delivered_bytes * 8) / duration_s
    else:
        goodput_bps = None

    # Mean delay of successfully delivered packets
    delays = [
        outcome.delay_ms
        for outcome in delivered_outcomes
        if outcome.delay_ms is not None
    ]

    mean_delay_ms = (
        sum(delays) / len(delays)
        if delays
        else None
    )

    return {
        "generated": generated,
        "delivered": delivered,
        "pdr_pct": pdr_pct,
        "loss_pct": loss_pct,
        "goodput_bps": goodput_bps,
        "mean_delay_ms": mean_delay_ms,
    }


def detection_metrics(detections, feedback):
    """Return aligned binary scores and prediction coverage."""

    # Match detections and feedback using the official join key.
    feedback_by_key = {
        (item.node_id, item.window_end_s): item.label
        for item in feedback
    }

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    predicted_count = 0

    for detection in detections:

        prediction = detection.prediction

        # Unknown predictions count toward coverage denominator,
        # but are excluded from confusion-matrix calculations.
        if prediction is None:
            continue

        predicted_count += 1

        key = (detection.node_id, detection.window_end_s)

        # Only score detections with matching feedback.
        if key not in feedback_by_key:
            continue

        actual = feedback_by_key[key]

        if prediction == 1 and actual == 1:
            tp += 1

        elif prediction == 1 and actual == 0:
            fp += 1

        elif prediction == 0 and actual == 0:
            tn += 1

        elif prediction == 0 and actual == 1:
            fn += 1

    # Precision
    precision_denominator = tp + fp

    precision = (
        tp / precision_denominator
        if precision_denominator > 0
        else None
    )

    # Recall
    recall_denominator = tp + fn

    recall = (
        tp / recall_denominator
        if recall_denominator > 0
        else None
    )

    # F1 score
    f1_denominator = (2 * tp) + fp + fn

    f1 = (
        (2 * tp) / f1_denominator
        if f1_denominator > 0
        else None
    )

    # False positive rate
    fpr_denominator = fp + tn

    fpr = (
        fp / fpr_denominator
        if fpr_denominator > 0
        else None
    )

    # Prediction coverage
    prediction_coverage = (
        predicted_count / len(detections)
        if detections
        else None
    )

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "prediction_coverage": prediction_coverage,
    }


