# M3-04: Static vs Adaptive ML Comparison

## Experimental setup

- Calibration seeds: 100–104
- Validation seeds: 110–112
- Test seeds: 200–204
- Model: Decision Tree, maximum depth 5
- Retraining interval: 30 seconds
- Training window: 60 seconds
- Feedback delay: 10 seconds
- Attack type: on-off
- Attack phase duration: 20 seconds

Both detectors use separate calibration data and fresh model instances for each experiment. No ML algorithm or configuration changes were introduced during the comparison.

## Experiment types

1. Closed-loop simulation: clean, attack-only, static and adaptive modes.
2. Held-out stream: static and adaptive detectors evaluated on identical observations with delayed feedback.

## Final test results

Results are means across five test seeds.

| Metric | Static | Adaptive |
|---|---:|---:|
| Closed-loop precision | 93.67% | 68.83% |
| Closed-loop recall | 64.52% | 68.91% |
| Closed-loop F1 | 76.27% | 68.67% |
| Closed-loop FPR | 0.45% | 2.62% |
| Held-out precision | 95.62% | 70.48% |
| Held-out recall | 69.63% | 74.53% |
| Held-out F1 | 80.51% | 72.31% |
| Held-out FPR | 0.41% | 4.48% |
| Prediction coverage (both experiments) | 100% | 100% |

## Network performance

| Mode | Mean PDR (%) | PDR standard deviation |
|---|---:|---:|
| Clean | 90.19 | 0.23 |
| Attack-only | 84.65 | 1.79 |
| Static | 86.19 | 0.39 |
| Adaptive | 86.73 | 1.06 |

## Findings and limitations

The adaptive detector achieved higher recall but lower precision and F1-score than the static detector. Adaptive routing achieved a slightly higher mean packet delivery ratio, although this difference does not establish statistical superiority.

Retraining diagnostics indicate class imbalance in the live training windows. This may contribute to reduced classification performance, but further investigation is required to establish causation.

The results demonstrate the trade-off between detection sensitivity, false positives and network performance. They do not establish that adaptive detection is universally superior.

## Experimental evidence

Generated files under `data/experiments/m3/`:

- calibration.csv
- validation_metrics.csv
- validation_retraining.csv
- validation_summary.csv
- test_metrics.csv
- test_retraining.csv
- test_summary.csv

The final test experiments produced 30 metric records, 100 retraining records and 72 statistical summary records.

## Verification

| Check | Result |
|---|---|
| python tools/check_api.py | PASS - 42 API signatures matched |
| python tools/check_fixtures.py | PASS - fixture consistency verified |
| Targeted M3 and runner tests | 35 passed |
| python -m pytest -q | 141 passed after synchronization with develop |

All checks completed successfully.
## Reproducing the experiments

Run the following commands from the repository root
with the virtual environment activated.

### 1. Generate calibration data

```powershell
python -c "from ml.comparison import generate_calibration, combine_calibration, CALIBRATION_SEEDS; from config import SimConfig; [generate_calibration(SimConfig(), seed) for seed in CALIBRATION_SEEDS]; combine_calibration()"
```

### 2. Run validation experiments

```powershell
python -c "from ml.comparison import run_multiple_seeds, summarize_metrics, export_records, VALIDATION_SEEDS, EXPERIMENT_DIR; from config import SimConfig; metrics, logs = run_multiple_seeds(SimConfig(), VALIDATION_SEEDS); export_records(metrics, EXPERIMENT_DIR / 'validation_metrics.csv'); export_records(logs, EXPERIMENT_DIR / 'validation_retraining.csv'); export_records(summarize_metrics(metrics), EXPERIMENT_DIR / 'validation_summary.csv')"
```

### 3. Run final test experiments

```powershell
python -c "from ml.comparison import run_multiple_seeds, summarize_metrics, export_records, TEST_SEEDS, EXPERIMENT_DIR; from config import SimConfig; metrics, logs = run_multiple_seeds(SimConfig(), TEST_SEEDS); export_records(metrics, EXPERIMENT_DIR / 'test_metrics.csv'); export_records(logs, EXPERIMENT_DIR / 'test_retraining.csv'); export_records(summarize_metrics(metrics), EXPERIMENT_DIR / 'test_summary.csv')"
```

Runtime measurements may vary depending on hardware
and system load.