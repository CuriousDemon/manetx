
# Adaptive ML Improvement Experiments

## Objective

Improve adaptive malicious node detection and MANET network
performance while retaining the Decision Tree algorithm.

## Problem Identified

The original adaptive model exhibited lower detection F1 scores
than the static baseline.

Analysis identified two potential contributing factors:

- Limited malicious observations in each retraining window.
- Overfitting and unstable predictions during frequent retraining.

## Experimental Configuration

| Parameter | Original | Improved |
|---|---|---|
| Algorithm | Decision Tree | Decision Tree |
| Maximum tree depth | 5 | 5 |
| Training window | 60s | 180s |
| Retraining interval | 30s | 90s |
| Minimum samples per leaf during refit | 1 | 2 |
| Risk threshold | 0.80 | 0.80 |

Both models retain the same initial calibration procedure.
Delayed feedback and temporal separation are preserved.

## Experimental Methodology

- Calibration seeds: 100–104
- Validation seeds: 110–112
- Fresh evaluation seeds: 210–214

Training window sizes, retraining intervals, leaf regularization,
and risk thresholds were investigated using validation seeds.

The selected configuration was frozen before fresh evaluation.

## Fresh Held-Out Results

| Model | Mean F1 |
|---|---:|
| Static | 79.66% |
| Original Adaptive | 74.03% |
| Improved Adaptive | 78.13% |

## Fresh Closed-Loop Results

| Model | Mean F1 | Mean PDR |
|---|---:|---:|
| Static | 78.63% | 86.50% |
| Original Adaptive | 66.80% | 87.50% |
| Improved Adaptive | 78.43% | 87.44% |

## Key Findings

- Improved adaptive closed-loop F1 by approximately 11.63
  percentage points over the original adaptive configuration.
- Reduced the closed-loop F1 gap with static ML to approximately
  0.19 percentage points.
- Outperformed static ML in closed-loop F1 on 3 of 5 fresh seeds.
- Outperformed static ML in PDR on all 5 fresh seeds.
- Retained the Decision Tree algorithm and depth constraint.

## Limitations

The improved adaptive model does not outperform static ML
in average detection F1.

Its mean PDR is also slightly lower than the original adaptive model.

Results are based on five fresh simulation seeds and should not
be generalized to every MANET configuration without further testing.

## Reproducibility

Run from the repository root:

    python -m ml.improvement_comparison

A reproducibility smoke test using seed 210 matched all six
previously reported F1 scores.

## Evidence Files

- data/experiments/m3/tuning_fresh_held_out_210_214.csv
- data/experiments/m3/tuning_fresh_closed_loop_210_214.csv

## Integration Status

The improved configuration is experimental.

The original handbook defaults, production ML implementation
and public API signatures remain unchanged.

Any permanent integration requires team review and approval.
