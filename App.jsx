import { useState, useEffect, useCallback, useRef } from "react";
import axios from "axios";
import {
  LineChart, Line, AreaChart, Area, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  ReferenceLine, Legend
} from "recharts";

const API = "http://localhost:8000";
const POLL_MS = 30000;

const C = {
  bg: "#06080f",
  surface: "#0c0f1a",
  card: "#0f1320",
  border: "#1c2133",
  border2: "#252d45",
  text: "#e2e8f8",
  muted: "#4a5578",
  dim: "#2a3352",

  blue: "#3b82f6",
  cyan: "#06b6d4",
  green: "#10b981",
  yellow: "#f59e0b",
  red: "#ef4444",
  purple: "#8b5cf6",
  orange: "#f97316",

  healthy: "#10b981",
  degraded: "#ef4444",
  warning: "#f59e0b",
};

const METRIC_META = {
  accuracy:   { label: "Accuracy",   color: C.blue,   fmt: (v) => `${(v * 100).toFixed(1)}%`, good: "high" },
  f1:         { label: "F1 Score",   color: C.cyan,   fmt: (v) => `${(v * 100).toFixed(1)}%`, good: "high" },
  precision:  { label: "Precision",  color: C.purple, fmt: (v) => `${(v * 100).toFixed(1)}%`, good: "high" },
  recall:     { label: "Recall",     color: C.green,  fmt: (v) => `${(v * 100).toFixed(1)}%`, good: "high" },
  r2:         { label: "R²",         color: C.blue,   fmt: (v) => v.toFixed(3), good: "high" },
  mae:        { label: "MAE",        color: C.orange, fmt: (v) => v.toLocaleString(undefined, {maximumFractionDigits: 0}), good: "low" },
  rmse:       { label: "RMSE",       color: C.red,    fmt: (v) => v.toLocaleString(undefined, {maximumFractionDigits: 0}), good: "low" },
  mape:       { label: "MAPE",       color: C.yellow, fmt: (v) => `${v?.toFixed(1)}%`, good: "low" },
  error_rate: { label: "Error Rate", color: C.red,    fmt: (v) => `${(v * 100).toFixed(1)}%`, good: "low" },
  specificity:{ label: "Specificity",color: C.cyan,   fmt: (v) => `${(v * 100).toFixed(1)}%`, good: "high" },
};

// ── App ────────────────────────────────────────────────────────────────────────
export default function App() {
  const [view, setView] = useState("dashboard"); // dashboard | model | register | logs
  const [models, setModels] = useState([]);
  const [dashboard, setDashboard] = useState(null);
  const [selectedModel, setSelectedModel] = useState(null);
  const [modelDetail, setModelDetail] = useState(null);
  const [history, setHistory] = useState(null);
  const [drift, setDrift] = useState(null);
  const [alerts, setAlerts] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [lastRefresh, setLastRefresh] = useState(new Date());

  // Register form
  const [regForm, setRegForm] = useState({ model_id: "", name: "", task_type: "classification", description: "", thresholds: "" });

  // Log form
  const [logForm, setLogForm] = useState({ model_id: "", predictions: "", ground_truth: "", dataset_name: "production" });

  const fetchDashboard = useCallback(async () => {
    try {
      const [dashRes, modelsRes] = await Promise.all([
        axios.get(`${API}/dashboard`),
        axios.get(`${API}/models`),
      ]);
      setDashboard(dashRes.data);
      setModels(modelsRes.data);
      setLastRefresh(new Date());
    } catch (e) {
      setError("Cannot reach backend. Start the FastAPI server on port 8000.");
    }
  }, []);

  const fetchModelDetail = useCallback(async (modelId) => {
    setLoading(true);
    try {
      const [infoRes, histRes, driftRes, alertRes] = await Promise.all([
        axios.get(`${API}/models/${modelId}`),
        axios.get(`${API}/models/${modelId}/history`),
        axios.get(`${API}/models/${modelId}/drift`),
        axios.get(`${API}/models/${modelId}/alerts`),
      ]);
      setModelDetail(infoRes.data);
      setHistory(histRes.data);
      setDrift(driftRes.data);
      setAlerts(alertRes.data);
    } catch (e) {
      setError("Failed to load model details.");
    }
    setLoading(false);
  }, []);

  useEffect(() => {
    fetchDashboard();
    const interval = setInterval(fetchDashboard, POLL_MS);
    return () => clearInterval(interval);
  }, [fetchDashboard]);

  const openModel = (modelId) => {
    setSelectedModel(modelId);
    setView("model");
    fetchModelDetail(modelId);
  };

  const registerModel = async () => {
    try {
      let thresholds = {};
      if (regForm.thresholds.trim()) {
        thresholds = JSON.parse(regForm.thresholds);
      }
      await axios.post(`${API}/models/register`, { ...regForm, thresholds });
      setRegForm({ model_id: "", name: "", task_type: "classification", description: "", thresholds: "" });
      fetchDashboard();
      setView("dashboard");
    } catch (e) {
      setError(e.response?.data?.detail || "Registration failed.");
    }
  };

  const logPredictions = async () => {
    try {
      const preds = JSON.parse(logForm.predictions);
      const gt = JSON.parse(logForm.ground_truth);
      await axios.post(`${API}/log`, {
        model_id: logForm.model_id,
        predictions: preds,
        ground_truth: gt,
        dataset_name: logForm.dataset_name,
      });
      await axios.post(`${API}/evaluate`, { model_id: logForm.model_id, dataset_name: logForm.dataset_name });
      fetchDashboard();
      if (selectedModel === logForm.model_id) fetchModelDetail(logForm.model_id);
      setView("dashboard");
    } catch (e) {
      setError(e.response?.data?.detail || "Logging failed. Check JSON format.");
    }
  };

  const deleteModel = async (modelId) => {
    if (!window.confirm(`Delete model ${modelId}?`)) return;
    await axios.delete(`${API}/models/${modelId}`);
    fetchDashboard();
    if (selectedModel === modelId) setView("dashboard");
  };

  // ── Chart data builders ────────────────────────────────────────────────────

  const buildTimeSeries = (series, metric) => {
    const data = series?.[metric] || [];
    return data.map((p, i) => ({
      index: i + 1,
      value: typeof p.value === "number" ? parseFloat(p.value.toFixed(4)) : p.value,
      ts: p.timestamp?.slice(0, 10),
    }));
  };

  // ── Render ─────────────────────────────────────────────────────────────────

  return (
    <div style={S.root}>
      <style>{CSS}</style>

      {/* ── Sidebar ── */}
      <aside style={S.sidebar}>
        <div style={S.brand}>
          <div style={S.brandIcon}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={C.blue} strokeWidth="2">
              <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
            </svg>
          </div>
          <div>
            <div style={S.brandName}>ModelWatch</div>
            <div style={S.brandSub}>ML Monitoring</div>
          </div>
        </div>

        <NavItem icon="⊞" label="Dashboard" active={view === "dashboard"} onClick={() => setView("dashboard")} />
        <NavItem icon="+" label="Register Model" active={view === "register"} onClick={() => setView("register")} />
        <NavItem icon="↑" label="Log Predictions" active={view === "logs"} onClick={() => setView("logs")} />

        <div style={{ marginTop: 20, marginBottom: 8, fontSize: 9, color: C.muted, letterSpacing: 2, textTransform: "uppercase" }}>
          Models
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 2, overflowY: "auto", flex: 1 }}>
          {models.map((m) => (
            <button key={m.model_id} onClick={() => openModel(m.model_id)} className="model-nav-btn" style={{
              ...S.modelNavBtn,
              background: selectedModel === m.model_id && view === "model" ? "rgba(59,130,246,0.1)" : "transparent",
              borderLeft: `2px solid ${selectedModel === m.model_id && view === "model" ? C.blue : "transparent"}`,
            }}>
              <div style={{ width: 6, height: 6, borderRadius: "50%", background: m.is_healthy ? C.green : C.red, flexShrink: 0 }} />
              <span style={{ fontSize: 11, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{m.name}</span>
            </button>
          ))}
        </div>

        <div style={S.refreshBar}>
          <span style={{ color: C.muted, fontSize: 10 }}>Last: {lastRefresh.toLocaleTimeString()}</span>
          <button onClick={fetchDashboard} style={S.refreshBtn}>↻</button>
        </div>
      </aside>

      {/* ── Main ── */}
      <main style={S.main}>
        {/* Top bar */}
        <div style={S.topBar}>
          <div style={{ fontSize: 14, color: C.text, fontWeight: 600 }}>
            {view === "dashboard" && "System Overview"}
            {view === "model" && (modelDetail?.name || selectedModel)}
            {view === "register" && "Register New Model"}
            {view === "logs" && "Log Predictions"}
          </div>
          {view === "model" && (
            <div style={{ display: "flex", gap: 8 }}>
              <button onClick={() => setLogForm(f => ({ ...f, model_id: selectedModel }))} style={S.actionBtn} className="action-btn" onClick2={() => setView("logs")}>↑ Log</button>
              <button onClick={() => deleteModel(selectedModel)} style={{ ...S.actionBtn, borderColor: C.red, color: C.red }} className="action-btn">✕ Delete</button>
            </div>
          )}
        </div>

        {error && (
          <div style={S.errorBanner}>
            ⚠ {error}
            <button onClick={() => setError("")} style={{ background: "none", border: "none", color: C.red, cursor: "pointer", marginLeft: 8 }}>✕</button>
          </div>
        )}

        <div style={S.content}>

          {/* ── DASHBOARD ── */}
          {view === "dashboard" && dashboard && (
            <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
              {/* KPI row */}
              <div style={S.kpiRow}>
                {[
                  { label: "Total Models", value: dashboard.total_models, color: C.blue, icon: "⬡" },
                  { label: "Healthy", value: dashboard.models_healthy, color: C.green, icon: "✓" },
                  { label: "Degraded", value: dashboard.models_degraded, color: C.red, icon: "⚠" },
                  { label: "Alerts Fired", value: dashboard.alerts_fired, color: C.yellow, icon: "⚡" },
                  { label: "Total Logs", value: dashboard.total_logs.toLocaleString(), color: C.purple, icon: "◈" },
                ].map((kpi) => (
                  <div key={kpi.label} style={S.kpiCard}>
                    <div style={{ fontSize: 22, marginBottom: 4, color: kpi.color }}>{kpi.icon}</div>
                    <div style={{ fontSize: 28, fontWeight: 700, color: kpi.color, fontFamily: "Outfit, sans-serif" }}>{kpi.value}</div>
                    <div style={{ fontSize: 11, color: C.muted, marginTop: 2 }}>{kpi.label}</div>
                  </div>
                ))}
              </div>

              {/* Model cards grid */}
              <div style={S.modelGrid}>
                {dashboard.models.map((m) => {
                  const keyMetric = m.key_metric;
                  const meta = keyMetric ? METRIC_META[keyMetric[0]] : null;
                  return (
                    <div key={m.model_id} className="model-card" style={S.modelCard} onClick={() => openModel(m.model_id)}>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 14 }}>
                        <div>
                          <div style={{ fontSize: 13, fontWeight: 600, color: C.text, marginBottom: 3 }}>{m.name}</div>
                          <div style={{ fontSize: 10, color: C.muted, textTransform: "uppercase", letterSpacing: 1 }}>{m.task_type}</div>
                        </div>
                        <div style={{ ...S.healthBadge, background: m.is_healthy ? "rgba(16,185,129,0.12)" : "rgba(239,68,68,0.12)", color: m.is_healthy ? C.green : C.red, borderColor: m.is_healthy ? "rgba(16,185,129,0.3)" : "rgba(239,68,68,0.3)" }}>
                          {m.is_healthy ? "● Healthy" : "● Degraded"}
                        </div>
                      </div>

                      {keyMetric && meta && (
                        <div style={{ marginBottom: 14 }}>
                          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                            <span style={{ fontSize: 11, color: C.muted }}>{meta.label}</span>
                            <span style={{ fontSize: 14, fontWeight: 700, color: meta.color, fontFamily: "Fira Code, monospace" }}>
                              {keyMetric[1] !== null ? meta.fmt(keyMetric[1]) : "—"}
                            </span>
                          </div>
                          {keyMetric[1] !== null && (
                            <div style={{ height: 3, background: C.dim, borderRadius: 2 }}>
                              <div style={{ height: "100%", width: `${Math.min(Math.abs(keyMetric[1]) * 100, 100)}%`, background: meta.color, borderRadius: 2, transition: "width 0.8s ease" }} />
                            </div>
                          )}
                        </div>
                      )}

                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: C.muted }}>
                        <span>{m.eval_count} evaluations</span>
                        {m.alert_count > 0 && <span style={{ color: C.yellow }}>⚡ {m.alert_count} alerts</span>}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* ── MODEL DETAIL ── */}
          {view === "model" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
              {loading && <div style={{ color: C.muted, fontSize: 13, padding: 20 }}>Loading model data…</div>}

              {modelDetail && !loading && (
                <>
                  {/* Metric tiles */}
                  <div style={S.metricGrid}>
                    {Object.entries(modelDetail.latest_metrics || {}).filter(([k, v]) => typeof v === "number" && v !== null && !["sample_count","true_positives","false_positives","true_negatives","false_negatives","error_count"].includes(k)).map(([key, val]) => {
                      const meta = METRIC_META[key] || { label: key, color: C.blue, fmt: (v) => v?.toFixed(3), good: "high" };
                      const threshold = modelDetail.thresholds?.[key];
                      const ok = threshold === undefined ? true : meta.good === "high" ? val >= threshold : val <= threshold;
                      return (
                        <div key={key} style={{ ...S.metricTile, borderColor: ok ? C.border : "rgba(239,68,68,0.3)" }}>
                          <div style={{ fontSize: 10, color: C.muted, marginBottom: 6, textTransform: "uppercase", letterSpacing: 1 }}>{meta.label}</div>
                          <div style={{ fontSize: 22, fontWeight: 700, color: ok ? meta.color : C.red, fontFamily: "Fira Code, monospace" }}>{meta.fmt(val)}</div>
                          {threshold !== undefined && (
                            <div style={{ fontSize: 10, color: ok ? C.muted : C.red, marginTop: 4 }}>
                              {ok ? "✓" : "⚠"} threshold: {meta.fmt(threshold)}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  {/* Charts */}
                  {history && Object.keys(history.series || {}).length > 0 && (
                    <section style={S.card}>
                      <SectionHeader title="Performance Over Time" subtitle={`${history.eval_count} evaluations tracked`} />
                      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, marginTop: 16 }}>
                        {Object.keys(history.series).filter(k => ["accuracy","f1","precision","recall","r2","mae","rmse"].includes(k)).slice(0, 4).map((metric) => {
                          const meta = METRIC_META[metric] || { label: metric, color: C.blue, fmt: (v) => v };
                          const data = buildTimeSeries(history.series, metric);
                          const threshold = history.thresholds?.[metric];
                          return (
                            <div key={metric}>
                              <div style={{ fontSize: 11, color: C.muted, marginBottom: 8, display: "flex", justifyContent: "space-between" }}>
                                <span>{meta.label}</span>
                                {data.length > 0 && <span style={{ color: meta.color, fontFamily: "Fira Code" }}>{meta.fmt(data[data.length - 1]?.value)}</span>}
                              </div>
                              <ResponsiveContainer width="100%" height={130}>
                                <AreaChart data={data} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                                  <defs>
                                    <linearGradient id={`g_${metric}`} x1="0" y1="0" x2="0" y2="1">
                                      <stop offset="5%" stopColor={meta.color} stopOpacity={0.18} />
                                      <stop offset="95%" stopColor={meta.color} stopOpacity={0} />
                                    </linearGradient>
                                  </defs>
                                  <CartesianGrid strokeDasharray="3 3" stroke={C.border} vertical={false} />
                                  <XAxis dataKey="index" tick={{ fontSize: 9, fill: C.muted }} />
                                  <YAxis tick={{ fontSize: 9, fill: C.muted }} domain={["auto", "auto"]} />
                                  <Tooltip contentStyle={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 6, fontSize: 11 }} formatter={(v) => [meta.fmt(v), meta.label]} />
                                  {threshold !== undefined && <ReferenceLine y={threshold} stroke={C.yellow} strokeDasharray="4 4" strokeWidth={1} />}
                                  <Area type="monotone" dataKey="value" stroke={meta.color} strokeWidth={2} fill={`url(#g_${metric})`} dot={false} activeDot={{ r: 4 }} />
                                </AreaChart>
                              </ResponsiveContainer>
                            </div>
                          );
                        })}
                      </div>
                    </section>
                  )}

                  {/* Drift section */}
                  {drift && Object.keys(drift.drift || {}).length > 0 && (
                    <section style={S.card}>
                      <SectionHeader title="Data Drift Detection" subtitle="PSI — Population Stability Index" />
                      {Object.entries(drift.drift).map(([dataset, d]) => (
                        <div key={dataset} style={{ marginTop: 16 }}>
                          <div style={{ fontSize: 11, color: C.muted, marginBottom: 10 }}>
                            Dataset: <span style={{ color: C.text }}>{dataset}</span>
                            <span style={{ marginLeft: 12 }}>ref: {d.reference_batch?.slice(0, 10)}</span>
                            <span style={{ marginLeft: 8 }}>→ current: {d.current_batch?.slice(0, 10)}</span>
                          </div>

                          {/* Prediction drift */}
                          <div style={{ ...S.driftRow, borderColor: d.prediction_drift.status === "drift" ? "rgba(239,68,68,0.3)" : d.prediction_drift.status === "warning" ? "rgba(245,158,11,0.3)" : C.border }}>
                            <div style={{ flex: 1 }}>
                              <span style={{ fontSize: 12, color: C.text }}>Prediction Distribution</span>
                            </div>
                            <DriftBadge status={d.prediction_drift.status} psi={d.prediction_drift.psi} />
                          </div>

                          {/* Feature drift */}
                          {Object.entries(d.feature_drift || {}).map(([feat, fd]) => (
                            <div key={feat} style={{ ...S.driftRow, borderColor: fd.status === "drift" ? "rgba(239,68,68,0.3)" : fd.status === "warning" ? "rgba(245,158,11,0.3)" : C.border }}>
                              <div style={{ flex: 1 }}>
                                <span style={{ fontSize: 12, color: C.text }}>{feat}</span>
                                <span style={{ fontSize: 10, color: C.muted, marginLeft: 12 }}>
                                  {fd.ref_mean} → {fd.cur_mean}
                                </span>
                              </div>
                              <DriftBadge status={fd.status} psi={fd.psi} />
                            </div>
                          ))}
                        </div>
                      ))}
                    </section>
                  )}

                  {/* Alerts */}
                  {alerts && (
                    <section style={S.card}>
                      <SectionHeader title="Alerts" subtitle={`${alerts.total_fired} total fired`} />
                      {alerts.rules.length === 0 ? (
                        <div style={{ color: C.muted, fontSize: 12, marginTop: 12 }}>No alert rules configured.</div>
                      ) : (
                        <div style={{ marginTop: 12, display: "flex", flexDirection: "column", gap: 6 }}>
                          <div style={{ fontSize: 10, color: C.muted, marginBottom: 4 }}>RULES</div>
                          {alerts.rules.map((r, i) => (
                            <div key={i} style={S.alertRule}>
                              <span style={{ color: C.text, fontSize: 12 }}>{r.metric}</span>
                              <span style={{ color: C.muted, fontSize: 11 }}>{r.direction} {r.threshold}</span>
                            </div>
                          ))}

                          {alerts.fired.length > 0 && (
                            <>
                              <div style={{ fontSize: 10, color: C.muted, marginTop: 12, marginBottom: 4 }}>RECENT VIOLATIONS</div>
                              {alerts.fired.slice(-8).reverse().map((a, i) => (
                                <div key={i} style={{ ...S.alertFired, borderColor: a.severity === "critical" ? "rgba(239,68,68,0.4)" : "rgba(245,158,11,0.4)" }}>
                                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                                    <span style={{ fontSize: 12, color: a.severity === "critical" ? C.red : C.yellow }}>
                                      {a.severity === "critical" ? "⚡" : "⚠"} {a.metric}
                                    </span>
                                    <span style={{ fontSize: 10, color: C.muted }}>{a.timestamp?.slice(0, 10)}</span>
                                  </div>
                                  <div style={{ fontSize: 11, color: C.muted, marginTop: 3 }}>
                                    value: <span style={{ color: C.text, fontFamily: "Fira Code" }}>{typeof a.value === "number" ? a.value.toFixed(4) : a.value}</span>
                                    <span style={{ margin: "0 8px" }}>·</span>
                                    threshold: <span style={{ color: C.text, fontFamily: "Fira Code" }}>{a.threshold}</span>
                                  </div>
                                </div>
                              ))}
                            </>
                          )}
                        </div>
                      )}
                    </section>
                  )}

                  {/* Confusion matrix for classification */}
                  {modelDetail.latest_metrics?.confusion_matrix && (
                    <section style={S.card}>
                      <SectionHeader title="Confusion Matrix" subtitle="Latest evaluation batch" />
                      <div style={{ display: "flex", gap: 24, marginTop: 16, alignItems: "flex-start" }}>
                        <ConfusionMatrix matrix={modelDetail.latest_metrics.confusion_matrix} />
                        <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 12 }}>
                          {[
                            ["True Negatives", modelDetail.latest_metrics.true_negatives, C.green],
                            ["False Positives", modelDetail.latest_metrics.false_positives, C.red],
                            ["False Negatives", modelDetail.latest_metrics.false_negatives, C.orange],
                            ["True Positives", modelDetail.latest_metrics.true_positives, C.blue],
                          ].map(([label, val, color]) => (
                            <div key={label} style={{ display: "flex", justifyContent: "space-between", gap: 24 }}>
                              <span style={{ color: C.muted }}>{label}</span>
                              <span style={{ color, fontFamily: "Fira Code", fontWeight: 600 }}>{val}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </section>
                  )}
                </>
              )}
            </div>
          )}

          {/* ── REGISTER ── */}
          {view === "register" && (
            <div style={{ maxWidth: 560 }}>
              <section style={S.card}>
                <SectionHeader title="Register New Model" subtitle="Add a model to the monitoring system" />
                <div style={{ marginTop: 20, display: "flex", flexDirection: "column", gap: 14 }}>
                  <Field label="Model ID" value={regForm.model_id} onChange={(v) => setRegForm(f => ({ ...f, model_id: v }))} placeholder="e.g. churn_v2" />
                  <Field label="Display Name" value={regForm.name} onChange={(v) => setRegForm(f => ({ ...f, name: v }))} placeholder="e.g. Churn Classifier v2" />
                  <div>
                    <Label>Task Type</Label>
                    <select value={regForm.task_type} onChange={(e) => setRegForm(f => ({ ...f, task_type: e.target.value }))} style={S.select}>
                      <option value="classification">Classification</option>
                      <option value="regression">Regression</option>
                      <option value="ranking">Ranking</option>
                    </select>
                  </div>
                  <Field label="Description" value={regForm.description} onChange={(v) => setRegForm(f => ({ ...f, description: v }))} placeholder="What does this model do?" />
                  <div>
                    <Label>Alert Thresholds (JSON)</Label>
                    <textarea
                      value={regForm.thresholds}
                      onChange={(e) => setRegForm(f => ({ ...f, thresholds: e.target.value }))}
                      placeholder={'{"accuracy": 0.85, "f1": 0.80}'}
                      rows={3}
                      style={{ ...S.input, resize: "vertical" }}
                    />
                    <div style={{ fontSize: 10, color: C.muted, marginTop: 4 }}>
                      For classification: accuracy, f1, precision, recall · For regression: r2, mae, rmse
                    </div>
                  </div>
                  <button onClick={registerModel} className="run-btn" style={S.primaryBtn}>
                    Register Model
                  </button>
                </div>
              </section>
            </div>
          )}

          {/* ── LOG ── */}
          {view === "logs" && (
            <div style={{ maxWidth: 600 }}>
              <section style={S.card}>
                <SectionHeader title="Log Predictions" subtitle="Submit predictions + ground truth to trigger evaluation" />
                <div style={{ marginTop: 20, display: "flex", flexDirection: "column", gap: 14 }}>
                  <div>
                    <Label>Model</Label>
                    <select value={logForm.model_id} onChange={(e) => setLogForm(f => ({ ...f, model_id: e.target.value }))} style={S.select}>
                      <option value="">— select model —</option>
                      {models.map((m) => <option key={m.model_id} value={m.model_id}>{m.name}</option>)}
                    </select>
                  </div>
                  <Field label="Dataset Name" value={logForm.dataset_name} onChange={(v) => setLogForm(f => ({ ...f, dataset_name: v }))} placeholder="production" />
                  <div>
                    <Label>Predictions (JSON array)</Label>
                    <textarea value={logForm.predictions} onChange={(e) => setLogForm(f => ({ ...f, predictions: e.target.value }))} rows={3} placeholder="[1, 0, 1, 1, 0]  or  [12400, 13100, 11800]" style={{ ...S.input, resize: "vertical" }} />
                  </div>
                  <div>
                    <Label>Ground Truth (JSON array)</Label>
                    <textarea value={logForm.ground_truth} onChange={(e) => setLogForm(f => ({ ...f, ground_truth: e.target.value }))} rows={3} placeholder="[1, 0, 0, 1, 0]  or  [12000, 13500, 12000]" style={{ ...S.input, resize: "vertical" }} />
                  </div>
                  <button onClick={logPredictions} className="run-btn" style={S.primaryBtn}>
                    ↑ Log & Evaluate
                  </button>
                </div>
              </section>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

// ── Sub-components ─────────────────────────────────────────────────────────────

function NavItem({ icon, label, active, onClick }) {
  return (
    <button onClick={onClick} className="nav-item" style={{
      ...S.navItem,
      background: active ? "rgba(59,130,246,0.1)" : "transparent",
      color: active ? C.blue : C.muted,
      borderLeft: `2px solid ${active ? C.blue : "transparent"}`,
    }}>
      <span style={{ fontFamily: "Fira Code" }}>{icon}</span> {label}
    </button>
  );
}

function SectionHeader({ title, subtitle }) {
  return (
    <div>
      <div style={{ fontSize: 14, fontWeight: 600, color: C.text }}>{title}</div>
      {subtitle && <div style={{ fontSize: 11, color: C.muted, marginTop: 2 }}>{subtitle}</div>}
    </div>
  );
}

function Label({ children }) {
  return <div style={{ fontSize: 10, letterSpacing: 2, color: C.muted, textTransform: "uppercase", marginBottom: 6 }}>{children}</div>;
}

function Field({ label, value, onChange, placeholder }) {
  return (
    <div>
      <Label>{label}</Label>
      <input value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder} style={S.input} />
    </div>
  );
}

function DriftBadge({ status, psi }) {
  const colors = { stable: C.green, warning: C.yellow, drift: C.red };
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <span style={{ fontSize: 10, color: C.muted, fontFamily: "Fira Code" }}>PSI: {psi}</span>
      <div style={{ padding: "3px 8px", borderRadius: 20, background: colors[status] + "22", color: colors[status], fontSize: 10, border: `1px solid ${colors[status]}55` }}>
        {status}
      </div>
    </div>
  );
}

function ConfusionMatrix({ matrix }) {
  const [[tn, fp], [fn, tp]] = matrix;
  const total = tn + fp + fn + tp;
  const cells = [
    { label: "TN", value: tn, color: C.green },
    { label: "FP", value: fp, color: C.red },
    { label: "FN", value: fn, color: C.orange },
    { label: "TP", value: tp, color: C.blue },
  ];
  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 3, width: 160 }}>
      {cells.map((c) => (
        <div key={c.label} style={{ background: c.color + "18", border: `1px solid ${c.color}44`, borderRadius: 6, padding: "10px 12px", textAlign: "center" }}>
          <div style={{ fontSize: 18, fontWeight: 700, color: c.color, fontFamily: "Fira Code" }}>{c.value}</div>
          <div style={{ fontSize: 10, color: C.muted }}>{c.label}</div>
        </div>
      ))}
    </div>
  );
}

// ── Global CSS ─────────────────────────────────────────────────────────────────
const CSS = `
  @keyframes fadeIn { from{opacity:0;transform:translateY(6px)} to{opacity:1;transform:none} }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }

  .model-card { animation: fadeIn 0.3s ease; cursor: pointer; transition: border-color 0.2s, transform 0.15s !important; }
  .model-card:hover { border-color: #3b82f6 !important; transform: translateY(-1px); }
  .model-nav-btn:hover { background: rgba(59,130,246,0.06) !important; color: #94a3c8 !important; }
  .nav-item:hover { color: #94a3c8 !important; }
  .action-btn:hover { background: rgba(59,130,246,0.1) !important; }
  .run-btn:hover { opacity: 0.88 !important; }
`;

// ── Styles ─────────────────────────────────────────────────────────────────────
const S = {
  root: { display: "flex", height: "100vh", background: C.bg, color: C.text, fontFamily: "Outfit, sans-serif", overflow: "hidden" },
  sidebar: { width: 230, background: C.surface, borderRight: `1px solid ${C.border}`, display: "flex", flexDirection: "column", padding: "18px 12px", flexShrink: 0 },
  brand: { display: "flex", alignItems: "center", gap: 10, marginBottom: 24 },
  brandIcon: { width: 34, height: 34, background: "rgba(59,130,246,0.12)", border: `1px solid rgba(59,130,246,0.25)`, borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center" },
  brandName: { fontSize: 15, fontWeight: 700, color: C.text },
  brandSub: { fontSize: 9, color: C.muted, letterSpacing: 2, textTransform: "uppercase" },
  navItem: { display: "flex", alignItems: "center", gap: 8, width: "100%", padding: "8px 10px", border: "none", cursor: "pointer", fontSize: 12, fontFamily: "Outfit, sans-serif", textAlign: "left", borderRadius: "0 6px 6px 0", marginBottom: 2, transition: "all 0.15s" },
  modelNavBtn: { display: "flex", alignItems: "center", gap: 8, width: "100%", padding: "7px 10px", border: "none", cursor: "pointer", fontSize: 12, fontFamily: "Outfit, sans-serif", textAlign: "left", color: C.muted, borderRadius: "0 6px 6px 0", transition: "all 0.15s" },
  refreshBar: { display: "flex", alignItems: "center", justifyContent: "space-between", marginTop: 12, paddingTop: 12, borderTop: `1px solid ${C.border}` },
  refreshBtn: { background: "transparent", border: "none", color: C.muted, cursor: "pointer", fontSize: 14, padding: "2px 6px" },
  main: { flex: 1, display: "flex", flexDirection: "column", overflow: "hidden" },
  topBar: { display: "flex", alignItems: "center", justifyContent: "space-between", padding: "14px 28px", borderBottom: `1px solid ${C.border}`, background: C.surface },
  actionBtn: { padding: "5px 12px", background: "transparent", border: `1px solid ${C.border2}`, borderRadius: 5, color: C.muted, fontSize: 11, fontFamily: "Outfit, sans-serif", cursor: "pointer", transition: "all 0.15s" },
  errorBanner: { margin: "0 28px", marginTop: 12, padding: "9px 14px", background: "rgba(239,68,68,0.08)", border: `1px solid rgba(239,68,68,0.25)`, borderRadius: 6, fontSize: 12, color: C.red, display: "flex", alignItems: "center" },
  content: { flex: 1, overflowY: "auto", padding: "24px 28px 32px" },
  kpiRow: { display: "flex", gap: 14 },
  kpiCard: { flex: 1, background: C.card, border: `1px solid ${C.border}`, borderRadius: 10, padding: "16px 18px" },
  modelGrid: { display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))", gap: 14 },
  modelCard: { background: C.card, border: `1px solid ${C.border}`, borderRadius: 10, padding: 18 },
  healthBadge: { padding: "3px 9px", borderRadius: 20, fontSize: 10, fontWeight: 500, border: "1px solid", whiteSpace: "nowrap" },
  metricGrid: { display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(140px, 1fr))", gap: 12 },
  metricTile: { background: C.card, border: `1px solid ${C.border}`, borderRadius: 10, padding: "14px 16px" },
  card: { background: C.card, border: `1px solid ${C.border}`, borderRadius: 10, padding: 20 },
  driftRow: { display: "flex", alignItems: "center", padding: "10px 12px", background: C.surface, border: `1px solid ${C.border}`, borderRadius: 6, marginBottom: 6 },
  alertRule: { display: "flex", justifyContent: "space-between", padding: "8px 12px", background: C.surface, border: `1px solid ${C.border}`, borderRadius: 6 },
  alertFired: { padding: "10px 12px", background: C.surface, border: "1px solid", borderRadius: 6, marginBottom: 6 },
  input: { width: "100%", background: C.surface, border: `1px solid ${C.border}`, borderRadius: 6, color: C.text, padding: "8px 12px", fontSize: 13, fontFamily: "Fira Code, monospace", outline: "none" },
  select: { width: "100%", background: C.surface, border: `1px solid ${C.border}`, borderRadius: 6, color: C.text, padding: "8px 12px", fontSize: 13, fontFamily: "Outfit, sans-serif", outline: "none" },
  primaryBtn: { width: "100%", padding: "11px", background: C.blue, color: "#fff", border: "none", borderRadius: 8, fontSize: 13, fontFamily: "Outfit, sans-serif", fontWeight: 600, cursor: "pointer", transition: "opacity 0.15s" },
};
