"""
Model Monitoring & Evaluation System — FastAPI Backend
Endpoints for model registration, prediction logging, metric evaluation,
drift detection, alerting, and continuous validation.
"""

import uuid
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any, Optional

from monitor import ModelMonitor

app = FastAPI(title="Model Monitoring System", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# In-memory store of monitors keyed by model_id
monitors: dict[str, ModelMonitor] = {}


# ── Request models ─────────────────────────────────────────────────────────────

class RegisterModel(BaseModel):
    model_id: str
    name: str
    task_type: str          # "classification" | "regression" | "ranking"
    description: str = ""
    thresholds: dict = {}   # e.g. {"accuracy": 0.85, "f1": 0.80}

class LogPredictions(BaseModel):
    model_id: str
    predictions: list[Any]
    ground_truth: list[Any]
    features: Optional[list[dict]] = None   # for drift detection
    dataset_name: str = "default"
    timestamp: Optional[str] = None

class RunEvaluation(BaseModel):
    model_id: str
    dataset_name: str = "default"

class AddAlert(BaseModel):
    model_id: str
    metric: str
    threshold: float
    direction: str = "below"   # "below" | "above"


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "service": "Model Monitor"}


@app.post("/models/register")
def register_model(req: RegisterModel):
    if req.model_id in monitors:
        raise HTTPException(400, f"Model '{req.model_id}' already registered.")
    monitors[req.model_id] = ModelMonitor(
        model_id=req.model_id,
        name=req.name,
        task_type=req.task_type,
        description=req.description,
        thresholds=req.thresholds,
    )
    return {"status": "registered", "model_id": req.model_id}


@app.get("/models")
def list_models():
    return [m.info() for m in monitors.values()]


@app.get("/models/{model_id}")
def get_model(model_id: str):
    if model_id not in monitors:
        raise HTTPException(404, "Model not found.")
    return monitors[model_id].info()


@app.delete("/models/{model_id}")
def delete_model(model_id: str):
    if model_id not in monitors:
        raise HTTPException(404, "Model not found.")
    del monitors[model_id]
    return {"status": "deleted"}


@app.post("/log")
def log_predictions(req: LogPredictions):
    if req.model_id not in monitors:
        raise HTTPException(404, "Model not found. Register it first.")
    monitors[req.model_id].log(
        predictions=req.predictions,
        ground_truth=req.ground_truth,
        features=req.features,
        dataset_name=req.dataset_name,
        timestamp=req.timestamp or datetime.utcnow().isoformat(),
    )
    return {"status": "logged", "count": len(req.predictions)}


@app.post("/evaluate")
def evaluate(req: RunEvaluation):
    if req.model_id not in monitors:
        raise HTTPException(404, "Model not found.")
    result = monitors[req.model_id].evaluate(dataset_name=req.dataset_name)
    return result


@app.get("/models/{model_id}/history")
def get_history(model_id: str):
    if model_id not in monitors:
        raise HTTPException(404, "Model not found.")
    return monitors[model_id].get_history()


@app.get("/models/{model_id}/drift")
def get_drift(model_id: str):
    if model_id not in monitors:
        raise HTTPException(404, "Model not found.")
    return monitors[model_id].detect_drift()


@app.get("/models/{model_id}/alerts")
def get_alerts(model_id: str):
    if model_id not in monitors:
        raise HTTPException(404, "Model not found.")
    return monitors[model_id].get_alerts()


@app.post("/alerts/add")
def add_alert_rule(req: AddAlert):
    if req.model_id not in monitors:
        raise HTTPException(404, "Model not found.")
    monitors[req.model_id].add_alert_rule(req.metric, req.threshold, req.direction)
    return {"status": "alert rule added"}


@app.get("/dashboard")
def dashboard():
    """Aggregate stats across all models."""
    total_models = len(monitors)
    total_logs = sum(m.total_logs for m in monitors.values())
    alerts_fired = sum(len(m.get_alerts()["fired"]) for m in monitors.values())
    models_healthy = sum(1 for m in monitors.values() if m.is_healthy())
    return {
        "total_models": total_models,
        "total_logs": total_logs,
        "alerts_fired": alerts_fired,
        "models_healthy": models_healthy,
        "models_degraded": total_models - models_healthy,
        "models": [m.summary() for m in monitors.values()],
    }


# ── Seed demo data on startup ──────────────────────────────────────────────────

@app.on_event("startup")
def seed_demo():
    import random, math
    random.seed(42)

    demo_models = [
        {"model_id": "clf_v1", "name": "Customer Churn Classifier", "task_type": "classification",
         "description": "Predicts customer churn from usage patterns.", "thresholds": {"accuracy": 0.85, "f1": 0.80, "precision": 0.78}},
        {"model_id": "reg_v1", "name": "Revenue Forecaster", "task_type": "regression",
         "description": "Predicts monthly revenue from pipeline data.", "thresholds": {"r2": 0.80, "mae": 5000}},
        {"model_id": "clf_v2", "name": "Fraud Detector", "task_type": "classification",
         "description": "Binary classification for transaction fraud.", "thresholds": {"accuracy": 0.92, "f1": 0.88, "recall": 0.90}},
    ]

    for m in demo_models:
        monitors[m["model_id"]] = ModelMonitor(**m)

    # Log 8 weeks of classification data with gradual drift
    for week in range(8):
        ts = f"2025-0{1 + week // 4}-{1 + (week % 4) * 7:02d}T00:00:00"
        n = 200
        drift = week * 0.015  # gradual performance degradation

        # clf_v1
        gt = [random.randint(0, 1) for _ in range(n)]
        pred = [g if random.random() > 0.12 + drift else 1 - g for g in gt]
        features = [{"usage_days": random.gauss(20 + week * 0.5, 5), "spend": random.gauss(500, 80)} for _ in range(n)]
        monitors["clf_v1"].log(pred, gt, features=features, timestamp=ts, dataset_name="production")
        monitors["clf_v1"].evaluate(dataset_name="production")

        # reg_v1
        gt_r = [random.gauss(50000, 8000) for _ in range(n)]
        pred_r = [v + random.gauss(0, 3000 + week * 400) for v in gt_r]
        monitors["reg_v1"].log(pred_r, gt_r, timestamp=ts, dataset_name="production")
        monitors["reg_v1"].evaluate(dataset_name="production")

        # clf_v2 (stable then sudden drop week 6)
        drop = 0.05 if week < 6 else 0.18
        gt2 = [1 if random.random() < 0.08 else 0 for _ in range(n)]
        pred2 = [g if random.random() > drop else 1 - g for g in gt2]
        monitors["clf_v2"].log(pred2, gt2, timestamp=ts, dataset_name="production")
        monitors["clf_v2"].evaluate(dataset_name="production")

    # Add alert rules
    monitors["clf_v1"].add_alert_rule("accuracy", 0.85, "below")
    monitors["clf_v1"].add_alert_rule("f1", 0.80, "below")
    monitors["reg_v1"].add_alert_rule("r2", 0.80, "below")
    monitors["clf_v2"].add_alert_rule("accuracy", 0.92, "below")
    monitors["clf_v2"].add_alert_rule("recall", 0.90, "below")
