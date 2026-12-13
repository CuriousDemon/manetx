# ManetX
Malicious Node Detection Using Adaptive ML in Dynamic MANET Network.
A Python graph-based MANET simulator with NetworkX, scikit-learn Decision Tree with periodic retraining and a Streamlit dashboard. SimPy is optional, not required.

## Status
Starter scaffold (not a working simulation). Public signatures are frozen in
`common/api_registry.json`; M3 reference is implemented; M1/M2/M4 stubs raise NotImplementedError.
Fixtures are synthetic, not measured research data.

## Windows setup (PowerShell, from repository root)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/check_api.py
python tools/check_fixtures.py
python -m pytest tests/test_contract.py tests/test_m3_acceptance.py -q
```
If activation is blocked, use `.\.venv\Scripts\python.exe` instead of `python`.
Each member can install `requirements/m1.txt` (or m2/m3/m4) for isolated development.

## Test and run (after implementation)
```powershell
python -m pytest tests/test_m1_acceptance.py -q
python -m pytest -q
python -m streamlit run app.py
```
Replace m1 with your member number. M3 reference tests run immediately; other functional tests fail
until the assigned functions are implemented. The starter app only displays a status message.

## Ownership
M1: simulation/, routing/; M2: security/, data/; M3: ml/; M4: dashboard/,
evaluation/, app.py, cli.py. Shared: common/, config.py, requirements/, CI.
Use feature/m1-network, feature/m2-security, feature/m3-ml, feature/m4-dashboard.
Open PRs into develop; main is stable. Never change shared names without team approval.

## Adaptive model contract (v4)
Both modes start from the same calibration data and a depth-5 DecisionTreeClassifier.
`static` never refits; `adaptive` buffers delayed verified feedback through `learn`.
At every tick, the runner delivers all due feedback before calling
`detector.retrain_if_due(time_s)` (if detector exists), then predicts new observations.
Default interval: 30 simulated seconds; observation window: last 60 seconds;
minimum 10 verified rows and both classes. Otherwise retain the old model.
Keep synthetic calibration and streaming fixtures separate; use independently generated
simulation traces for measured experiments. No automatic drift detector or River required.
See `data/fixtures/m3/retrain_schedule.csv` for expected fixture refits and row counts.

## Scope and assumptions
Abstract fixed-tick simulation, not full AODV or Wi-Fi. Labels are delayed simulated
oracle feedback. No real traffic or external devices. Results must be measured.
