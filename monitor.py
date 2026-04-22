"""
ModelMonitor — Core Engine
Handles:
  - Multi-dataset prediction logging
  - Classification & Regression metric computation
  - Rolling evaluation history
  - Feature drift detection (PSI)
  - Threshold-based alert firing
"""

import math
import statistics
from collections import defaultdict
from datetime import datetime
from typing import Any, Optional


# ── Metric computation ─────────────────────────────────────────────────────────

def compute_classification_metrics(predictions: list, ground_truth: list) -> dict:
    n = len(predictions)
    if n == 0:
        return {}

    # Determine classes
    classes = sorted(set(ground_truth) | set(predictions))
    is_binary = len(classes) == 2

    # Confusion matrix counts
    tp = fp = tn = fn = 0
    correct = 0
    for p, g in zip(predictions, ground_truth):
        if p == g:
            correct += 1
        if is_binary:
            pos = classes[-1]
            if p == pos and g == pos:
                tp += 1
            elif p == pos and g != pos:
                fp += 1
            elif p != pos and g != pos:
                tn += 1
            elif p != pos and g == pos:
                fn += 1

    accuracy = correct / n

    metrics = {"accuracy": round(accuracy, 4), "sample_count": n}

    if is_binary:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics.update({
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "specificity": round(specificity, 4),
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
            "confusion_matrix": [[tn, fp], [fn, tp]],
        })

    # Error distribution (last 10 misclassified)
    errors = [(i, p, g) for i, (p, g) in enumerate(zip(predictions, ground_truth)) if p != g]
    metrics["error_rate"] = round(1 - accuracy, 4)
    metrics["error_count"] = len(errors)

    return metrics


def compute_regression_metrics(predictions: list, ground_truth: list) -> dict:
    n = len(predictions)
    if n == 0:
        return {}

    errors = [p - g for p, g in zip(predictions, ground_truth)]
    abs_errors = [abs(e) for e in errors]
    squared_errors = [e ** 2 for e in errors]

    mae = statistics.mean(abs_errors)
    mse = statistics.mean(squared_errors)
    rmse = math.sqrt(mse)

    gt_mean = statistics.mean(ground_truth)
    ss_tot = sum((g - gt_mean) ** 2 for g in ground_truth)
    ss_res = sum(e ** 2 for e in errors)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # MAPE
    mape_vals = [abs(e / g) for e, g in zip(errors, ground_truth) if g != 0]
    mape = statistics.mean(mape_vals) * 100 if mape_vals else None

    # Residual std
    residual_std = statistics.stdev(errors) if len(errors) > 1 else 0.0

    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mape": round(mape, 2) if mape is not None else None,
        "residual_std": round(residual_std, 4),
        "max_error": round(max(abs_errors), 4),
        "sample_count": n,
        "error_rate": None,
    }


# ── Drift detection (PSI — Population Stability Index) ────────────────────────

def compute_psi(reference: list[float], current: list[float], bins: int = 10) -> float:
    """PSI > 0.2 = significant drift. 0.1–0.2 = moderate. < 0.1 = stable."""
    if not reference or not current:
        return 0.0

    all_vals = reference + current
    min_v, max_v = min(all_vals), max(all_vals)
    if min_v == max_v:
        return 0.0

    bin_edges = [min_v + i * (max_v - min_v) / bins for i in range(bins + 1)]

    def bin_counts(data):
        counts = [0] * bins
        for v in data:
            idx = min(int((v - min_v) / (max_v - min_v) * bins), bins - 1)
            counts[idx] += 1
        return counts

    ref_counts = bin_counts(reference)
    cur_counts = bin_counts(current)
    n_ref, n_cur = len(reference), len(current)

    psi = 0.0
    for r, c in zip(ref_counts, cur_counts):
        r_pct = max(r / n_ref, 1e-6)
        c_pct = max(c / n_cur, 1e-6)
        psi += (c_pct - r_pct) * math.log(c_pct / r_pct)

    return round(psi, 4)


# ── ModelMonitor class ────────────────────────────────────────────────────────

class ModelMonitor:
    def __init__(self, model_id: str, name: str, task_type: str,
                 description: str = "", thresholds: dict = {}):
        self.model_id = model_id
        self.name = name
        self.task_type = task_type
        self.description = description
        self.thresholds = thresholds
        self.registered_at = datetime.utcnow().isoformat()

        # Storage
        self._logs: dict[str, list[dict]] = defaultdict(list)  # dataset -> [log entries]
        self._eval_history: list[dict] = []
        self._alert_rules: list[dict] = []
        self._fired_alerts: list[dict] = []
        self.total_logs = 0

    # ── Logging ───────────────────────────────────────────────────────────────

    def log(self, predictions: list, ground_truth: list,
            features: Optional[list[dict]] = None,
            dataset_name: str = "default",
            timestamp: str = ""):
        entry = {
            "predictions": predictions,
            "ground_truth": ground_truth,
            "features": features or [],
            "timestamp": timestamp or datetime.utcnow().isoformat(),
            "count": len(predictions),
        }
        self._logs[dataset_name].append(entry)
        self.total_logs += len(predictions)

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, dataset_name: str = "default") -> dict:
        logs = self._logs.get(dataset_name, [])
        if not logs:
            return {"error": f"No logs for dataset '{dataset_name}'"}

        # Combine all predictions and ground truth for this dataset
        all_preds = []
        all_gt = []
        for entry in logs:
            all_preds.extend(entry["predictions"])
            all_gt.extend(entry["ground_truth"])

        # Use latest batch for time-series tracking
        latest = logs[-1]

        if self.task_type == "classification":
            metrics = compute_classification_metrics(latest["predictions"], latest["ground_truth"])
        elif self.task_type == "regression":
            metrics = compute_regression_metrics(latest["predictions"], latest["ground_truth"])
        else:
            metrics = {}

        result = {
            "model_id": self.model_id,
            "dataset": dataset_name,
            "timestamp": latest["timestamp"],
            "metrics": metrics,
            "threshold_violations": self._check_thresholds(metrics),
        }

        self._eval_history.append(result)
        self._fire_alerts(metrics, latest["timestamp"])

        return result

    # ── History ───────────────────────────────────────────────────────────────

    def get_history(self) -> dict:
        # Build time-series for each metric
        series: dict[str, list] = defaultdict(list)
        timestamps = []

        for record in self._eval_history:
            ts = record["timestamp"]
            timestamps.append(ts)
            for k, v in record["metrics"].items():
                if isinstance(v, (int, float)) and v is not None:
                    series[k].append({"timestamp": ts, "value": v})

        # Threshold lines
        threshold_lines = {k: v for k, v in self.thresholds.items()}

        return {
            "model_id": self.model_id,
            "series": dict(series),
            "timestamps": timestamps,
            "thresholds": threshold_lines,
            "eval_count": len(self._eval_history),
        }

    # ── Drift detection ───────────────────────────────────────────────────────

    def detect_drift(self) -> dict:
        drift_results = {}

        for dataset, logs in self._logs.items():
            if len(logs) < 2:
                continue

            # Use first batch as reference, last as current
            ref_log = logs[0]
            cur_log = logs[-1]

            feature_drift = {}

            # Feature drift (if features logged)
            if ref_log["features"] and cur_log["features"]:
                ref_features = ref_log["features"]
                cur_features = cur_log["features"]
                feature_keys = list(ref_features[0].keys()) if ref_features else []

                for key in feature_keys:
                    ref_vals = [f.get(key, 0) for f in ref_features if isinstance(f.get(key), (int, float))]
                    cur_vals = [f.get(key, 0) for f in cur_features if isinstance(f.get(key), (int, float))]
                    if ref_vals and cur_vals:
                        psi = compute_psi(ref_vals, cur_vals)
                        feature_drift[key] = {
                            "psi": psi,
                            "status": "drift" if psi > 0.2 else "warning" if psi > 0.1 else "stable",
                            "ref_mean": round(statistics.mean(ref_vals), 3),
                            "cur_mean": round(statistics.mean(cur_vals), 3),
                        }

            # Prediction drift
            if self.task_type == "classification":
                ref_preds = [float(p) for p in ref_log["predictions"]]
                cur_preds = [float(p) for p in cur_log["predictions"]]
            else:
                ref_preds = ref_log["predictions"]
                cur_preds = cur_log["predictions"]

            pred_psi = compute_psi(ref_preds, cur_preds)

            drift_results[dataset] = {
                "prediction_drift": {
                    "psi": pred_psi,
                    "status": "drift" if pred_psi > 0.2 else "warning" if pred_psi > 0.1 else "stable",
                },
                "feature_drift": feature_drift,
                "reference_batch": ref_log["timestamp"],
                "current_batch": cur_log["timestamp"],
            }

        return {"model_id": self.model_id, "drift": drift_results}

    # ── Alerts ────────────────────────────────────────────────────────────────

    def add_alert_rule(self, metric: str, threshold: float, direction: str = "below"):
        self._alert_rules.append({
            "metric": metric,
            "threshold": threshold,
            "direction": direction,
        })

    def _fire_alerts(self, metrics: dict, timestamp: str):
        for rule in self._alert_rules:
            metric = rule["metric"]
            val = metrics.get(metric)
            if val is None:
                continue
            violated = (rule["direction"] == "below" and val < rule["threshold"]) or \
                       (rule["direction"] == "above" and val > rule["threshold"])
            if violated:
                self._fired_alerts.append({
                    "metric": metric,
                    "value": val,
                    "threshold": rule["threshold"],
                    "direction": rule["direction"],
                    "timestamp": timestamp,
                    "severity": "critical" if abs(val - rule["threshold"]) / rule["threshold"] > 0.1 else "warning",
                })

    def get_alerts(self) -> dict:
        return {
            "model_id": self.model_id,
            "rules": self._alert_rules,
            "fired": self._fired_alerts[-50:],  # last 50
            "total_fired": len(self._fired_alerts),
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _check_thresholds(self, metrics: dict) -> list[dict]:
        violations = []
        for metric, threshold in self.thresholds.items():
            val = metrics.get(metric)
            if val is None:
                continue
            # For error metrics like MAE, violation is above threshold; for score metrics, below
            error_metrics = {"mae", "mse", "rmse", "mape", "error_rate"}
            violated = val > threshold if metric in error_metrics else val < threshold
            if violated:
                violations.append({"metric": metric, "value": val, "threshold": threshold})
        return violations

    def is_healthy(self) -> bool:
        if not self._eval_history:
            return True
        latest = self._eval_history[-1]
        return len(latest.get("threshold_violations", [])) == 0

    def info(self) -> dict:
        latest_metrics = {}
        if self._eval_history:
            latest_metrics = self._eval_history[-1].get("metrics", {})
        return {
            "model_id": self.model_id,
            "name": self.name,
            "task_type": self.task_type,
            "description": self.description,
            "registered_at": self.registered_at,
            "thresholds": self.thresholds,
            "total_logs": self.total_logs,
            "eval_count": len(self._eval_history),
            "latest_metrics": latest_metrics,
            "is_healthy": self.is_healthy(),
            "alert_count": len(self._fired_alerts),
        }

    def summary(self) -> dict:
        latest_metrics = {}
        if self._eval_history:
            latest_metrics = self._eval_history[-1].get("metrics", {})
        key_metric = None
        if self.task_type == "classification":
            key_metric = ("accuracy", latest_metrics.get("accuracy"))
        elif self.task_type == "regression":
            key_metric = ("r2", latest_metrics.get("r2"))
        return {
            "model_id": self.model_id,
            "name": self.name,
            "task_type": self.task_type,
            "is_healthy": self.is_healthy(),
            "key_metric": key_metric,
            "alert_count": len(self._fired_alerts),
            "eval_count": len(self._eval_history),
        }
