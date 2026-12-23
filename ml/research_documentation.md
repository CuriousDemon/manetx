# ManetX – Adaptive ML Research Documentation

## 1. Objective

The objective of the Adaptive ML module is to detect
malicious nodes in a dynamic Mobile Ad Hoc Network
(MANET) using lightweight machine learning.

The module compares two approaches:

- Static Decision Tree: A fixed model trained on
  calibration data.
- Adaptive Decision Tree: A model that periodically
  retrains using recent observations and delayed feedback.

The study evaluates whether periodic retraining can
improve malicious node detection and network performance
under changing network conditions.

## 2. Methodology

### 2.1 Feature Extraction

The ML module uses eight observable features to identify
suspicious node behaviour.

| Feature | Description |
|---|---|
| relay_attempts | Number of intermediate packet forwarding attempts |
| forwarding_ratio | Ratio of successful forwarding attempts |
| drop_ratio | Ratio of unsuccessful forwarding attempts |
| neighbor_count | Average number of neighbouring nodes |
| neighbor_churn | Average change in neighbouring nodes |
| link_failure_rate | Ratio of unavailable links during relay attempts |
| average_delay_ms | Average delay of attempted relay hops |
| node_speed_mps | Average movement speed of the node |

Node IDs, attack types and labels are excluded from
the input features to prevent data leakage.

Observations are generated using 5-second feature
windows with a minimum of three eligible relay attempts.

### 2.2 Static Decision Tree

The static detector uses a DecisionTreeClassifier
with a maximum depth of 5.

The model is trained on separate calibration data
containing both normal and malicious observations.

Once trained, the model remains unchanged throughout
the simulation and serves as the baseline for comparison.

### 2.3 Adaptive Decision Tree

The adaptive detector starts with the same calibration
procedure as the static detector.

It periodically updates its model using recent
observations and verified feedback.

The retraining mechanism follows these rules:

- Retraining interval: 30 seconds.
- Sliding training window: 60 seconds.
- Feedback delay: 10 seconds.
- Minimum training samples: 10.
- Both normal and malicious classes must be present.
- Only feedback available at the current time is used.
- If retraining conditions are not satisfied, the
  previous model is retained.

This approach allows the model to adapt to changing
network behaviour without continuously retraining
at every simulation tick.

### 2.4 Risk-Based Detection

The trained model produces a malicious-class risk score
between 0 and 1.

The risk score is converted into a detection status
and supplied to the routing mechanism.

Risk-aware routing uses these scores to penalize paths
through potentially malicious intermediate nodes
rather than permanently isolating them.

The risk score is not treated as a calibrated probability.

## 3. Experimental Setup

### 3.1 Simulation Configuration

The experiments follow the default ManetX simulation
configuration and research protocol.

| Parameter | Value |
|---|---|
| Number of nodes | 50 |
| Simulation area | 500 m x 500 m |
| Communication range | 150 m |
| Node speed | 1-20 m/s |
| Simulation duration | 300 seconds |
| Simulation tick | 1 second |
| Packets per tick | 20 |
| Packet size | 512 bytes |
| Feature window | 5 seconds |
| Malicious node fraction | 20% |
| Default attack type | On-off |
| On-off period | 20 seconds |
| Normal packet loss probability | 0.05 |
| Hop delay | 5 ms |
| Malicious risk threshold | 0.80 |
| Routing risk penalty | 5.0 |
| Risk time-to-live | 15 seconds |
| Minimum relay attempts | 3 |
| Feedback delay | 10 seconds |
| Retraining interval | 30 seconds |
| Training window | 60 seconds |
| Minimum training samples | 10 |

### 3.2 Dataset Separation

Separate random seeds are used for calibration,
validation and testing to maintain independence.

| Dataset | Seeds |
|---|---|
| Calibration | 100-104 |
| Validation | 110-112 |
| Testing | 200-204 |

Calibration data is used for initial model training.
Validation data is used for performance assessment
before final testing.

Test observations are not used for initial training.
During adaptive evaluation, observations become
eligible for retraining only after their feedback
becomes available.

### 3.3 Evaluation Approaches

Two evaluation approaches are used:

- Held-out evaluation: Both models are evaluated on
  identical observation streams to compare their
  detection performance independently of routing.

- Closed-loop evaluation: Model predictions influence
  routing decisions during the simulation, allowing
  evaluation of both detection and network performance.

The closed-loop experiments compare four modes:

1. Clean: No malicious attacks or detection.
2. Attack-only: Malicious attacks without detection.
3. Static: Malicious attacks with a fixed detector.
4. Adaptive: Malicious attacks with periodic retraining.

### 3.4 Evaluation Metrics

Detection performance is measured using:

- Precision
- Recall
- F1 score
- False positive rate (FPR)
- Prediction coverage

Network performance is measured using:

- Packet Delivery Ratio (PDR)
- Packet loss percentage
- Goodput
- Average packet delay
- Execution runtime

Results are summarized using the mean and standard
deviation across independent seeds.
### 3.5 Dynamic Network Conditions

Node positions are updated at every simulation tick
using waypoint-based mobility.

The network topology is reconstructed after movement,
allowing connectivity and routing paths to change
throughout the simulation.

The on-off attack policy alternates between:

- Active attacking behaviour for 20 seconds.
- Inactive attacking behaviour for 20 seconds.

This creates recurring changes in malicious node
behaviour during the simulation.

The adaptive model periodically retrains under these
changing conditions, while the static model remains
unchanged.

The current comparison uses a fixed mobility
configuration and attack policy. Separate experiments
with different mobility configurations or attack
intensities are outside the scope of this comparison.

## 4. Experimental Results

### 4.1 Validation Results

The following results represent mean detection
performance across three validation seeds.

| Evaluation | Model | Precision | Recall | F1 | FPR | Coverage |
|---|---|---:|---:|---:|---:|---:|
| Held-out | Static | 0.9381 | 0.5890 | 0.7228 | 0.0032 | 1.0000 |
| Held-out | Adaptive | 0.5934 | 0.5461 | 0.5676 | 0.0310 | 1.0000 |
| Closed-loop | Static | 0.9390 | 0.6368 | 0.7581 | 0.0042 | 1.0000 |
| Closed-loop | Adaptive | 0.6053 | 0.5862 | 0.5946 | 0.0257 | 1.0000 |
Closed-loop validation packet delivery results
across three independent seeds:

| Mode | PDR (%) |
|---|---:|
| Clean | 90.00 +/- 0.05 |
| Attack-only | 87.02 +/- 0.79 |
| Static | 86.86 +/- 0.61 |
| Adaptive | 87.49 +/- 0.57 |

The adaptive approach achieves higher mean PDR
than the static approach in both validation
and test experiments.

However, the static approach achieves slightly
lower mean PDR than the attack-only baseline
during validation.

These results indicate that the network-level
benefits of malicious node detection may vary
across experimental conditions.

### 4.2 Held-out Test Results

The following results represent mean and standard
deviation across five independent test seeds.

| Metric | Static | Adaptive |
|---|---:|---:|
| Precision | 0.9562 +/- 0.0236 | 0.7048 +/- 0.0744 |
| Recall | 0.6963 +/- 0.0619 | 0.7453 +/- 0.0476 |
| F1 score | 0.8051 +/- 0.0499 | 0.7231 +/- 0.0552 |
| False positive rate | 0.0041 +/- 0.0019 | 0.0448 +/- 0.0187 |
| Prediction coverage | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 |

The adaptive model achieves higher mean recall,
while the static model achieves higher precision,
higher F1 score and a lower false positive rate.

### 4.3 Closed-loop Detection Results

| Metric | Static | Adaptive |
|---|---:|---:|
| Precision | 0.9367 +/- 0.0253 | 0.6883 +/- 0.0704 |
| Recall | 0.6452 +/- 0.0543 | 0.6891 +/- 0.0779 |
| F1 score | 0.7627 +/- 0.0352 | 0.6867 +/- 0.0625 |
| False positive rate | 0.0045 +/- 0.0021 | 0.0262 +/- 0.0049 |
| Prediction coverage | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 |

### 4.4 Closed-loop Network Results

Mean and standard deviation across five test seeds:

| Metric | Clean | Attack-only | Static | Adaptive |
|---|---:|---:|---:|---:|
| PDR (%) | 90.19 +/- 0.23 | 84.65 +/- 1.79 | 86.19 +/- 0.39 | 86.73 +/- 1.06 |
| Loss (%) | 9.81 +/- 0.23 | 15.35 +/- 1.79 | 13.81 +/- 0.39 | 13.27 +/- 1.06 |
| Goodput (bps) | 73880.92 +/- 187.55 | 69342.55 +/- 1466.27 | 70609.58 +/- 319.85 | 71049.22 +/- 869.24 |
| Mean delay (ms) | 9.75 +/- 0.04 | 9.52 +/- 0.09 | 9.62 +/- 0.04 | 9.64 +/- 0.07 |
| Runtime (s) | 2.14 +/- 0.07 | 2.16 +/- 0.11 | 2.96 +/- 0.76 | 2.74 +/- 0.57 |

Both detection approaches achieve higher mean PDR
than the attack-only baseline.

The adaptive approach achieves slightly higher mean
PDR and goodput than the static approach, although
statistical significance has not been established.

### 4.5 Retraining Evidence

Example retraining records from the closed-loop
test experiment using seed 200:

| Time (s) | Training rows | Normal rows | Malicious rows | Runtime (ms) |
|---|---:|---:|---:|---:|
| 30 | 44 | 36 | 8 | 4.473 |
| 60 | 102 | 89 | 13 | 3.080 |
| 90 | 112 | 105 | 7 | 2.473 |
| 120 | 113 | 105 | 8 | 2.461 |
| 150 | 110 | 100 | 10 | 2.464 |
| 180 | 131 | 119 | 12 | 2.629 |
| 210 | 125 | 118 | 7 | 2.691 |
| 240 | 106 | 98 | 8 | 2.318 |
| 270 | 93 | 84 | 9 | 2.448 |
| 300 | 99 | 90 | 9 | 2.289 |

These records demonstrate successful periodic
retraining at 30-second boundaries for this run.

Each recorded training set contains both classes
and satisfies the minimum training sample requirement.

The complete retraining records are available in
data/experiments/m3/test_retraining.csv.
## 5. Discussion

The experimental results demonstrate a trade-off
between detection performance and network performance.

### 5.1 Detection Performance

The static model achieves higher precision and F1
scores in both validation and test experiments.

During testing, the adaptive model achieves higher
recall but also produces more false positive
predictions.

This indicates that the adaptive model identifies
a greater proportion of malicious observations,
but incorrectly classifies more normal observations
as malicious.

### 5.2 Network Performance

Both detection approaches improve mean packet
delivery compared with the attack-only baseline
in the test experiments.

The adaptive model achieves a mean PDR of 86.73%,
compared with 86.19% for the static model and
84.65% for the attack-only baseline.

This suggests that periodic adaptation may provide
network-level benefits despite lower overall
classification performance.

However, the observed differences do not establish
statistical significance.

### 5.3 Retraining Behaviour

The recorded retraining events demonstrate that
the adaptive model can update periodically using
recent labelled observations.

The displayed retraining records contain unequal
numbers of normal and malicious samples.

Class imbalance and limited recent training data
may contribute to reduced precision and increased
false positive rates.

Further controlled experiments are required to
determine the causes of these performance differences.

## 6. Limitations

### 6.1 Class Imbalance

Normal observations frequently outnumber malicious
observations in the recent training window.

This may affect the ability of the adaptive model
to learn balanced classification boundaries.

### 6.2 Limited Training Window

The adaptive model uses a fixed 60-second training
window.

Although this allows the model to focus on recent
network behaviour, useful historical information
may be discarded.

### 6.3 Delayed Feedback

The model receives labels after a delay of
10 seconds.

In a real-world MANET, obtaining reliable labels
for malicious behaviour may be more difficult.

The current feedback mechanism relies on labels
generated by the simulation.

### 6.4 Fixed Retraining Interval

Retraining occurs at fixed 30-second intervals.

The model does not implement automatic concept
drift detection or dynamically adjust its
retraining schedule.

### 6.5 Simulation-Based Evaluation

The experiments are conducted using a graph-level
MANET simulation rather than a physical wireless
network or a complete AODV/IEEE 802.11 simulator.

Real-world communication conditions may introduce
additional challenges.

### 6.6 Limited Model Selection

The current implementation uses Decision Trees.

Other machine learning algorithms and alternative
adaptive learning strategies have not been
evaluated in this comparison.

### 6.7 Statistical Limitations

The experiments use three validation seeds and
five test seeds.

The results provide an initial comparison but
do not establish statistical significance or
generalizability across all MANET environments.

## 7. Conclusion

The ManetX Adaptive ML module implements a static
Decision Tree and a periodically retrained
adaptive Decision Tree for malicious node detection.

The adaptive approach supports periodic learning
from recent observations and delayed feedback.

Experimental results show that the static model
achieves higher precision and F1 scores, while
the adaptive model achieves higher test recall
and slightly higher mean packet delivery.

These findings demonstrate a trade-off between
classification performance and network performance.

The current results do not establish overall
superiority of adaptive learning.

Future improvements may include:

- Class imbalance handling.
- Alternative training window sizes.
- Retraining interval optimization.
- Concept drift detection.
- Risk threshold optimization.
- Evaluation under additional network conditions.

The current implementation provides a reproducible
foundation for further investigation of adaptive
malicious node detection in dynamic MANET networks.
## 8. Reproducibility

All experiments can be reproduced from the project
root directory using the Python environment and
dependencies specified in requirements.txt.

### 8.1 Environment Setup

Activate the virtual environment and install the
required dependencies if they are not already installed.

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 8.2 Calibration Data Generation

Generate calibration data using the five designated
calibration seeds.

```powershell
python -c "from ml.comparison import generate_calibration, CALIBRATION_SEEDS; from config import SimConfig; [generate_calibration(SimConfig(), seed) for seed in CALIBRATION_SEEDS]"
```

Combine the five individual calibration datasets
into a single calibration dataset.

```powershell
python -c "from ml.comparison import combine_calibration; combine_calibration()"
```

The resulting calibration.csv file is used for
initial model training.
```

### 8.3 Validation Experiments

Run the validation experiments and export the
evaluation metrics, retraining records and summaries.

```powershell
python -c "from ml.comparison import run_multiple_seeds, summarize_metrics, export_records, VALIDATION_SEEDS, EXPERIMENT_DIR; from config import SimConfig; metrics, logs = run_multiple_seeds(SimConfig(), VALIDATION_SEEDS); export_records(metrics, EXPERIMENT_DIR / 'validation_metrics.csv'); export_records(logs, EXPERIMENT_DIR / 'validation_retraining.csv'); export_records(summarize_metrics(metrics), EXPERIMENT_DIR / 'validation_summary.csv')"
```

### 8.4 Test Experiments

Run the final experiments using the five independent
test seeds.

```powershell
python -c "from ml.comparison import run_multiple_seeds, summarize_metrics, export_records, TEST_SEEDS, EXPERIMENT_DIR; from config import SimConfig; metrics, logs = run_multiple_seeds(SimConfig(), TEST_SEEDS); export_records(metrics, EXPERIMENT_DIR / 'test_metrics.csv'); export_records(logs, EXPERIMENT_DIR / 'test_retraining.csv'); export_records(summarize_metrics(metrics), EXPERIMENT_DIR / 'test_summary.csv')"
```

### 8.5 Experimental Evidence

The experimental outputs are stored in
`data/experiments/m3/`.

| File | Description |
|---|---|
| calibration.csv | Combined calibration dataset |
| validation_metrics.csv | Individual validation seed results |
| validation_retraining.csv | Validation retraining records |
| validation_summary.csv | Aggregated validation results |
| test_metrics.csv | Individual test seed results |
| test_retraining.csv | Test retraining records |
| test_summary.csv | Aggregated test results |

### 8.6 Implementation References

| File | Responsibility |
|---|---|
| config.py | Simulation and ML configuration |
| ml/preprocessing.py | Feature vector preparation |
| ml/static_model.py | Static Decision Tree |
| ml/adaptive_model.py | Adaptive Decision Tree and retraining |
| ml/train.py | Model training |
| ml/detector.py | Malicious node detection |
| ml/trust_manager.py | Risk and trust management |
| ml/comparison.py | Comparative experiments and result export |

Fixed random seeds support reproducibility of the
experimental results. Execution and retraining
runtimes may vary depending on hardware and system
conditions.

## 9. References

- ManetX Team Handbook v4.
- ManetX simulation and ML implementation.
- M3-04: ML comparison experiments (Issue #15).
- Experimental datasets and evaluation summaries
  stored in data/experiments/m3/.