# INT-05 - Final System Verification

Related issue: #48
Owner: Himangshu - Project Manager
Tested code SHA: 3244aef38c5de030322fcf820095455dd6a6f31d
Date: 2026-12-26
CI evidence: https://github.com/CuriousDemon/manetx/actions/runs/51969306038

## Prerequisites
- INT-01: Completed
- INT-02: Completed
- INT-03: Completed
- INT-04: Completed

## Automated Test Evidence

### api.txt
```text
PASS: 42 API signatures match. Bodies and return values are NOT tested.
Exit code: 0
```

### fixtures.txt
```text
M1 fixture: 5 edges, node 4 isolated
M2 fixture: all eight expected features match
M3 fixture: 80 calibration and 40 stream rows; keys and delays valid
M3 schedule: four expected boundary checks match
M4 fixture: all 15 expected metrics match
PASS: fixture consistency only; production modules not tested.
Exit code: 0
```

### integration.txt
```text
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0 -- D:\Projects\ManetX\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: D:\Projects\ManetX
plugins: anyio-4.16.0
collecting ... collected 33 items

tests/test_m4_runner.py::test_runner_processes_delayed_feedback PASSED   [  3%]
tests/test_m4_runner.py::test_runner_sends_detection_risk_to_next_tick PASSED [  6%]
tests/test_m4_runner.py::test_runner_expires_old_risk PASSED             [  9%]
tests/test_m4_runner.py::test_clean_mode_disables_attacks PASSED         [ 12%]
tests/test_m4_runner.py::test_attack_only_mode_has_no_detector PASSED    [ 15%]
tests/test_m4_runner.py::test_static_mode_accepts_detector PASSED        [ 18%]
tests/test_m4_runner.py::test_invalid_mode_is_rejected PASSED            [ 21%]
tests/test_m4_runner.py::test_invalid_feature_window_divisibility_is_rejected PASSED [ 24%]
tests/test_m4_acceptance.py::test_network_metrics PASSED                 [ 27%]
tests/test_m4_acceptance.py::test_detection_metrics PASSED               [ 30%]
tests/test_m4_acceptance.py::test_m4_03_zero_denominators_return_none_and_display_na PASSED [ 33%]
tests/test_m4_acceptance.py::test_m4_04_dashboard_snapshot_has_three_nodes_two_edges_without_mutation PASSED [ 36%]
tests/test_m4_dashboard_replay.py::test_snapshot_replay_uses_stored_data_without_rerunning_or_showing_future_predictions PASSED [ 39%]
tests/test_m4_reproducibility.py::test_different_seeds_produce_different_snapshots PASSED [ 42%]
tests/test_integration_m1.py::test_integrated_network_snapshots[clean] PASSED [ 45%]
tests/test_integration_m1.py::test_integrated_network_snapshots[attack_only] PASSED [ 48%]
tests/test_integration_m1.py::test_integrated_network_snapshots[static] PASSED [ 51%]
tests/test_integration_m1.py::test_integrated_network_snapshots[adaptive] PASSED [ 54%]
tests/test_integration_m1.py::test_integrated_attack_callback PASSED     [ 57%]
tests/test_integration_m1.py::test_integrated_disconnected_network PASSED [ 60%]
tests/test_integration_m1.py::test_integrated_ml_risk_feedback PASSED    [ 63%]
tests/test_integration_m1.py::test_integrated_seed_reproducibility PASSED [ 66%]
tests/test_integration_m1.py::test_integrated_controlled_risk_transition PASSED [ 69%]
tests/test_integration_m2_security.py::test_real_events_blackhole_relay_ingestion_features_and_csv PASSED [ 72%]
tests/test_integration_m2_security.py::test_real_events_on_off_and_grayhole_behavior PASSED [ 75%]
tests/test_integration_m2_security.py::test_behavior_monitor_blocks_future_tick_and_clears_closed_attempts PASSED [ 78%]
tests/test_integration_m2_security.py::test_run_simulation_no_future_leakage_and_ml_contract PASSED [ 81%]
tests/test_integration_m2_security.py::test_real_ml_detector_compatibility_and_clean_mode[static] PASSED [ 84%]
tests/test_integration_m2_security.py::test_real_ml_detector_compatibility_and_clean_mode[adaptive] PASSED [ 87%]
tests/test_integration_m2_security.py::test_clean_mode_disables_attacks_and_preserves_config PASSED [ 90%]
tests/test_integration_m3.py::test_adaptive_retraining_in_real_simulation PASSED [ 93%]
tests/test_integration_m3.py::test_unknown_risk_not_sent_to_routing PASSED [ 96%]
tests/test_integration_m3.py::test_routing_uses_predicted_risk_not_ground_truth PASSED [100%]

============================= 33 passed in 15.72s =============================
Exit code: 0
```

### full_pytest.txt
```text
........................................................................ [ 37%]
........................................................................ [ 75%]
...............................................                          [100%]
191 passed in 14.53s
Exit code: 0
```

### four_modes.txt
```text
PASS | Mode: clean | Snapshots: 60 | Generated: 1200 | Delivered: 1099 | PDR: 91.58333333333334 | Detections: 0
PASS | Mode: attack_only | Snapshots: 60 | Generated: 1200 | Delivered: 975 | PDR: 81.25 | Detections: 0
PASS | Mode: static | Snapshots: 60 | Generated: 1200 | Delivered: 1018 | PDR: 84.83333333333334 | Detections: 118
PASS | Mode: adaptive | Snapshots: 60 | Generated: 1200 | Delivered: 1022 | PDR: 85.16666666666667 | Detections: 124
All four simulation modes passed.
```

## Manual Dashboard Verification
- Four modes: Clean: 1200 generated, 1099 delivered, 0 detections; Attack-only: 1200 generated, 975 delivered, 0 detections; Static: 1200 generated, 1018 delivered, 118 detections; Adaptive: 1200 generated, 1022 delivered, 124 detections.
- Snapshot replay and metrics: Snapshot replay verified at the first, middle and last snapshots. Network topology and simulation time updated correctly without rerunning the simulation. Full-run performance metrics remained unchanged during replay.
- Reproducibility and fresh state: Two adaptive runs with identical configuration and seed produced matching simulation results. Switching from adaptive to clean and running a new simulation cleared previous ML detection results.
- Invalid inputs: Duration 10 and tick 3 rejected; duration 12 and tick 3 rejected because the feature window is incompatible; duration 1 and tick 2 rejected because the tick interval exceeds simulation duration. Valid configuration restored successfully.
- Demonstration rehearsal: Mentor demonstration rehearsal completed successfully on Windows. All four simulation modes, dynamic network visualization, snapshot replay, actual network performance metrics and ML detection metrics were demonstrated without application crashes.

## Final Assessment
Essential I1-I8 and UI-1 to UI-3 gates verified.
No unresolved critical defects found during verification.
Working prototype ready for peer sign-off.

## Calibration and Limitations
- Live calibration: data/experiments/m3/calibration.csv
- Controlled acceptance tests use fixture data.
- ManetX is a graph-level fixed-tick MANET simulation.
- Milestone A does not establish research superiority.
