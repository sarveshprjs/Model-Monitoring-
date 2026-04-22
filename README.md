# 📡 Model Monitoring & Evaluation System

A full-stack ML model monitoring platform — track performance metrics, detect data drift, fire threshold alerts, and visualize evaluation history across all your models.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat-square&logo=fastapi)
![React](https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react)
![Recharts](https://img.shields.io/badge/Recharts-2.x-blue?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    React Dashboard                               │
│  Overview · Model Detail · Drift · Alerts · Register · Log      │
└────────────────────────┬────────────────────────────────────────┘
                         │ REST API
┌────────────────────────▼────────────────────────────────────────┐
│                     FastAPI Backend                              │
│                                                                  │
│  ┌──────────────┐  ┌───────────────┐  ┌──────────────────────┐ │
│  │  ModelMonitor │  │  Metric Engine│  │  Drift Detector      │ │
│  │  (per model)  │  │  Classification│  │  PSI per feature     │ │
│  │  log/evaluate │  │  Regression   │  │  reference vs current│ │
│  └──────────────┘  └───────────────┘  └──────────────────────┘ │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Alert Engine — threshold rules + severity classification │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Features

- **Multi-model registry** — Register and monitor any number of models
- **Classification metrics** — Accuracy, F1, Precision, Recall, Specificity, Confusion Matrix
- **Regression metrics** — MAE, MSE, RMSE, R², MAPE, Residual Std
- **Time-series charts** — Performance trends across evaluation runs (Recharts area charts)
- **Data drift detection** — PSI (Population Stability Index) per feature and prediction distribution
- **Threshold alerting** — Define per-metric thresholds; alerts fired automatically on violation
- **Severity classification** — Critical vs. Warning based on deviation magnitude
- **Continuous validation** — Log predictions + ground truth → auto-evaluate → auto-alert
- **Batch logging** — Multi-dataset support (production, staging, test)
- **Demo data** — 3 pre-seeded models with 8 weeks of simulated history on startup

---

## Getting Started

### Local development

**Backend:**
```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

API docs: `http://localhost:8000/docs`

**Frontend:**
```bash
cd frontend
npm install && npm start
```

Dashboard: `http://localhost:3000`

### Docker
```bash
docker-compose up --build
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/models/register` | Register a new model |
| `GET`  | `/models` | List all models |
| `GET`  | `/models/{id}` | Get model info + latest metrics |
| `DELETE` | `/models/{id}` | Remove a model |
| `POST` | `/log` | Log predictions + ground truth |
| `POST` | `/evaluate` | Run evaluation on logged data |
| `GET`  | `/models/{id}/history` | Get metric time-series |
| `GET`  | `/models/{id}/drift` | Get drift analysis |
| `GET`  | `/models/{id}/alerts` | Get alert rules + fired alerts |
| `POST` | `/alerts/add` | Add alert threshold rule |
| `GET`  | `/dashboard` | Aggregate system overview |

### Example: Register + Log + Evaluate

```python
import requests, random

BASE = "http://localhost:8000"

# Register
requests.post(f"{BASE}/models/register", json={
    "model_id": "my_classifier",
    "name": "My Classifier",
    "task_type": "classification",
    "thresholds": {"accuracy": 0.85, "f1": 0.80}
})

# Log predictions
gt = [random.randint(0, 1) for _ in range(100)]
preds = [g if random.random() > 0.1 else 1-g for g in gt]
requests.post(f"{BASE}/log", json={
    "model_id": "my_classifier",
    "predictions": preds,
    "ground_truth": gt,
    "dataset_name": "production"
})

# Evaluate
result = requests.post(f"{BASE}/evaluate", json={
    "model_id": "my_classifier",
    "dataset_name": "production"
}).json()

print(result["metrics"])
# → {"accuracy": 0.91, "f1": 0.87, "precision": 0.89, "recall": 0.85, ...}
```

---

## Drift Detection

Uses **PSI (Population Stability Index)**:
- PSI < 0.1 → Stable (no action needed)
- PSI 0.1–0.2 → Warning (monitor closely)
- PSI > 0.2 → Drift detected (investigate)

Computed for:
- Prediction distribution (reference batch vs. current batch)
- Each logged feature individually

---

## Metrics Reference

### Classification
| Metric | Description |
|--------|-------------|
| Accuracy | Overall correct predictions |
| F1 | Harmonic mean of precision & recall |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| Specificity | TN / (TN + FP) |
| Error Rate | 1 - Accuracy |

### Regression
| Metric | Description |
|--------|-------------|
| MAE | Mean Absolute Error |
| MSE | Mean Squared Error |
| RMSE | Root Mean Squared Error |
| R² | Coefficient of Determination |
| MAPE | Mean Absolute Percentage Error |

---

## Project Structure

```
model-monitor/
├── backend/
│   ├── main.py         → FastAPI endpoints + demo data seeding
│   ├── monitor.py      → ModelMonitor class, metrics, drift, alerts
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/App.jsx     → Full React dashboard
│   ├── public/
│   ├── package.json
│   ├── Dockerfile
│   └── nginx.conf
├── docker-compose.yml
├── .gitignore
└── README.md
```

---

## License

MIT
