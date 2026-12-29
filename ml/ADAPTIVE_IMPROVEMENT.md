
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

## Sensitivity Analysis

The selected adaptive configuration was held fixed while
varying the on-off attack period across 10, 20 and 40 seconds.

Independent evaluation seeds 220–224 were used for each
scenario. No additional model tuning was performed.

### Held-Out Mean F1

| Attack Period | Static | Original Adaptive | Improved Adaptive |
|---|---:|---:|---:|
| 10s | 76.06% | 67.06% | 78.14% |
| 20s | 76.89% | 68.27% | 72.66% |
| 40s | 77.61% | 63.33% | 69.13% |

### Closed-Loop Mean F1

| Attack Period | Static | Original Adaptive | Improved Adaptive |
|---|---:|---:|---:|
| 10s | 83.24% | 67.32% | 74.36% |
| 20s | 82.33% | 61.20% | 75.45% |
| 40s | 78.52% | 62.27% | 74.48% |

### Closed-Loop Mean PDR

| Attack Period | Static | Original Adaptive | Improved Adaptive |
|---|---:|---:|---:|
| 10s | 85.87% | 87.12% | 87.03% |
| 20s | 86.51% | 87.44% | 87.44% |
| 40s | 86.63% | 87.57% | 87.75% |

### Conclusion

The improved adaptive configuration demonstrates higher
held-out detection F1 than the static baseline under the
10-second attack period.

It also achieves higher mean PDR than static ML across all
three tested attack periods.

However, static ML retains higher closed-loop detection F1
across these scenarios. The results demonstrate a trade-off
between detection accuracy and network performance rather
than universal superiority.

### Reproducibility

    python -m ml.sensitivity_analysis

### Evidence Files

- data/experiments/m3/sensitivity_held_out_220_224.csv
- data/experiments/m3/sensitivity_closed_loop_220_224.csv
