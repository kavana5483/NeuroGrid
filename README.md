# NeuroGrid: Neuro-Genetic Electricity Demand Forecasting and Power Allocation (academic simulation)

ANN (scikit-learn MLP) forecasts 24 h demand per zone → Genetic Algorithm allocates power across conventional, solar, wind and battery sources → compared against a rule-based baseline. Not a real grid controller. Data is synthetic unless you upload a CSV.

## Run
```
./run.sh            # Linux/macOS: creates .venv, installs, starts server
# Windows / manual:
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
cd backend && python -m uvicorn app:app --port 8000
```
Open http://localhost:8000 (dashboard) and http://localhost:8000/docs (Swagger). A year of simulated data is generated on first start. Click **Run full pipeline** on Overview. (Dashboard loads Chart.js from cdnjs, so the browser needs internet once.)

Tests: `python -m pytest tests` (power balance, SoC, essential priority, demand-response energy conservation, forecast→GA pipeline).

## Method
**ANN**: MLP 48-24 ReLU, Adam, MSE. Inputs: lag-1/24/168 demand (scaled by training-period zone mean), temperature, humidity, hour sin/cos, weekday, holiday, zone one-hot. Chronological 70/15/15 split; StandardScaler fitted on train only; best-validation epoch kept. 24 h forecast is recursive; future weather = last observed day.
**Chromosome** (120 genes): fraction of demand served per hour/zone (24×4) + battery action per hour (24, in [-1,1]). Repair: zone caps, battery power and SoC limits, then supply shortage is shed from non-essential zones first, essential last; remaining shortfall is reported as unserved.
**Balance** each hour: renewable_used + conventional + battery = delivered + losses. Losses: Σ k_z·P_z² (simplified quadratic model, not power flow).
**Objective**: J = w1·Cost + w2·Unserved + w3·Losses + w4·Peak + w5·Curtailment + w6·EssentialShortfall; each term normalised (cost by demand×conventional price, energy terms by total demand/renewable/essential demand, peak by forecast peak).
**GA**: tournament selection (k=3), uniform crossover, Gaussian mutation with decaying step, elitism, seeded RNG.
**Baseline**: serve all demand with same repair; battery charges 11–15h, discharges 18–22h. Percent improvements are shown only when the baseline value is non-zero.
**Demand response**: 15% of commercial/industrial load moved from top-15% demand hours to the 8 lowest-demand hours; energy preserved, essential untouched.

## Layout
`backend/core.py` (data, ANN, GA, simulation) · `backend/app.py` (REST + SQLite) · `frontend/index.html` · `tests/` · `datasets/` · `models/` · `data/runs.db`
