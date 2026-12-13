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

## Team Members and Responsibilities

| Member | Name | Role | Responsibilities | Assigned branch |
| --- | --- | --- | --- | --- |
| M1 | **Himangshu** | Project Manager & Network Simulation Developer | Team coordination, GitHub management, node creation, mobility, dynamic topology, packet transmission, simulation engine and risk-aware routing | `feature/m1-network` |
| M2 | **Kanchan** | Security & Dataset Developer | Malicious node behavior, attack simulation, behavior monitoring, feature extraction and dataset generation | `feature/m2-security` |
| M3 | **Debanjali** | Machine Learning Developer | Static Decision Tree, adaptive Decision Tree with periodic retraining, delayed feedback, risk scoring and ML evaluation | `feature/m3-ml` |
| M4 | **Onkita** | Dashboard & Integration Developer | Streamlit dashboard, network visualization, simulation orchestration, performance metrics, experiments and module integration | `feature/m4-dashboard` |

## Folder Ownership

| Member | Owned implementation files and folders |
| --- | --- |
| M1 — Himangshu | `simulation/`, `routing/` |
| M2 — Kanchan | `security/`, `data/` |
| M3 — Debanjali | `ml/` |
| M4 — Onkita | `dashboard/`, `evaluation/`, `app.py`, `cli.py` |

Each member owns their corresponding acceptance tests and test log. Shared files include
`common/`, `config.py`, `requirements/`, root dependency files and CI configuration.
Changes to shared contracts or fixtures require agreement with affected members and the project manager.

## Collaboration Rules

- Work on the assigned feature branch and submit pull requests into `develop`.
- `main` is the stable release branch. Do not push development work directly into `main` or `develop`.
- Preserve the mandatory function signatures in `common/api_registry.json`.
- Run the relevant tests and API checker before opening a pull request.
- At least one teammate must review each pull request, including Himangshu's own changes.
- Use meaningful commits, e.g. `feat(network): implement node mobility`.
- All members support integration testing, documentation and the final demonstration.

## Adaptive model contract 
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
