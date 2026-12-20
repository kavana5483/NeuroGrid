# NeuroGrid: Intelligent Electricity Demand Forecasting and Power Distribution Optimization Using Neuro-Genetic Algorithms

**Project Type:** Academic Simulation

## Project Overview

NeuroGrid is an intelligent electricity demand forecasting and power allocation system that combines Artificial Neural Networks (ANN) and Genetic Algorithms (GA).

The ANN (scikit-learn MLP) forecasts 24-hour electricity demand per zone. The Genetic Algorithm then optimizes power allocation across conventional, solar, wind and battery sources. Results are compared against a rule-based baseline.

**Note:** This is an academic simulation, not a real-world electricity grid controller. The default dataset is synthetic unless a custom CSV is uploaded.

## Technologies Used

- Python
- FastAPI
- Scikit-learn
- Artificial Neural Networks (ANN)
- Genetic Algorithms (GA)
- NumPy and Pandas
- SQLite
- HTML, CSS and JavaScript

## Installation and Execution

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn backend.app:app --reload --port 8000
```

### Linux/macOS

```bash
./run.sh
```

Open the following URLs:

- Dashboard: http://localhost:8000
- API documentation: http://localhost:8000/docs

A year of simulated data is generated on first startup. Select **Run full pipeline** on the Overview dashboard.

The dashboard loads Chart.js from cdnjs, so an internet connection is required for the charts.

## Methodology

### 1. Artificial Neural Network (ANN)

- Architecture: MLP 48-24 ReLU, Adam, MSE.
- Inputs: Lag-1, lag-24 and lag-168 demand, temperature, humidity, hour sine/cosine, weekday, holiday and zone one-hot encoding.
- Chronological 70/15/15 split.
- StandardScaler fitted on training data only.
- Best validation epoch retained.
- Recursive 24-hour forecasting; future weather uses the last observed day.

### 2. Genetic Algorithm (GA)

The chromosome contains 120 genes:

- 96 genes representing demand served per hour and zone (24 × 4).
- 24 genes representing battery action per hour, within [-1, 1].

The algorithm applies zone capacity constraints, battery power and state-of-charge limits. Supply shortages are handled by reducing non-essential demand first, followed by essential demand. Remaining shortages are reported as unserved energy.

### 3. Power Balance

Hourly balance:

Renewable Used + Conventional + Battery = Delivered + Losses

Losses are calculated using a simplified quadratic model:

Σ k_z × P_z²

This is a simplified academic model, not a full electrical power-flow simulation.

### 4. Optimization Objective

The objective function combines:

- Operating cost
- Unserved energy
- Distribution losses
- Peak demand
- Renewable curtailment
- Essential demand shortfall

Each objective term is normalized before weighted optimization.

### 5. Baseline Comparison

A rule-based allocation strategy serves demand using the same repair constraints. Battery charging is scheduled during 11:00–15:00 and discharging during 18:00–22:00.

Percentage improvements are displayed only when the baseline value is non-zero.

### 6. Demand Response

15% of commercial and industrial demand is shifted from the highest-demand hours to the eight lowest-demand hours.

Total energy is preserved, and essential demand remains untouched.

## Project Structure

```text
NeuroGrid/
├── backend/
│   ├── app.py
│   └── core.py
├── data/
├── datasets/
├── frontend/
│   └── index.html
├── models/
├── tests/
│   └── test_core.py
├── requirements.txt
├── README.md
├── .gitignore
└── run.sh
```

## Testing

Run the test suite using:

```powershell
python -m pytest tests -v
```

Tests cover power balance, battery state of charge, essential demand priority, demand-response energy conservation and the forecast-to-GA pipeline.

## Project Scope and Limitations

NeuroGrid is designed for academic research and demonstration of intelligent demand forecasting and optimization.

It does not directly control physical power grids or guarantee real-world operational feasibility.
