"""Self-contained interactive web dashboard for the Telecom Churn Prediction Service."""
# ruff: noqa: E501

from __future__ import annotations

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Telecom Churn Prediction · AI381 MLOps</title>
  <style>
    :root {
      --bg: #0b1120;
      --surface: #111827;
      --surface-2: #1f2937;
      --border: #263245;
      --text: #f3f4f6;
      --muted: #9ca3af;
      --accent: #38bdf8;
      --accent-2: #6366f1;
      --green: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at top right, #172554 0%, var(--bg) 45%);
      color: var(--text);
      min-height: 100vh;
      line-height: 1.5;
    }
    .container { max-width: 1140px; margin: 0 auto; padding: 28px 20px 56px; }

    /* Header */
    header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 16px; padding-bottom: 20px; border-bottom: 1px solid var(--border); margin-bottom: 24px;
    }
    .brand { display: flex; align-items: center; gap: 14px; }
    .logo {
      width: 44px; height: 44px; border-radius: 12px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      display: grid; place-items: center; font-weight: 800; font-size: 18px; color: #fff;
      box-shadow: 0 8px 24px rgba(56, 189, 248, 0.25);
    }
    .brand h1 { font-size: 1.35rem; font-weight: 700; letter-spacing: -0.02em; }
    .brand p { font-size: 0.85rem; color: var(--muted); }
    .header-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
    .pill {
      display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px;
      border-radius: 999px; font-size: 0.8rem; font-weight: 600;
      background: var(--surface); border: 1px solid var(--border);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--amber); }
    .dot.ok { background: var(--green); box-shadow: 0 0 10px var(--green); }
    .dot.err { background: var(--red); }
    .nav-link {
      text-decoration: none; color: var(--text); font-size: 0.82rem; font-weight: 600;
      padding: 7px 13px; border-radius: 8px; background: var(--surface);
      border: 1px solid var(--border); transition: border-color .15s, background .15s;
    }
    .nav-link:hover { border-color: var(--accent); background: var(--surface-2); }

    /* KPI strip */
    .kpi-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px; margin-bottom: 24px;
    }
    .kpi {
      background: rgba(17, 24, 39, 0.85); border: 1px solid var(--border);
      border-radius: 14px; padding: 14px 16px;
    }
    .kpi-label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
    .kpi-val { font-size: 1.25rem; font-weight: 700; margin-top: 4px; color: #fff; }
    .kpi-sub { font-size: 0.76rem; color: var(--muted); margin-top: 2px; }

    /* Main layout */
    .grid { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 22px; }
    @media (max-width: 880px) { .grid { grid-template-columns: 1fr; } }

    .card {
      background: rgba(17, 24, 39, 0.9); border: 1px solid var(--border);
      border-radius: 16px; padding: 22px; box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25);
    }
    .card-header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px; margin-bottom: 18px;
    }
    .card-title { font-size: 1.02rem; font-weight: 700; }

    /* Presets */
    .presets { display: flex; flex-wrap: wrap; gap: 8px; }
    .preset-btn {
      font-size: 0.76rem; font-weight: 600; padding: 5px 10px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
      cursor: pointer; transition: all .15s;
    }
    .preset-btn:hover { border-color: var(--accent); color: var(--accent); }

    /* Form */
    .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    @media (max-width: 560px) { .form-grid { grid-template-columns: 1fr; } }
    .field label {
      display: block; font-size: 0.78rem; font-weight: 600; color: var(--muted); margin-bottom: 6px;
    }
    .field input, .field select {
      width: 100%; padding: 9px 12px; border-radius: 10px;
      border: 1px solid var(--border); background: #0f172a; color: var(--text);
      font-size: 0.9rem; outline: none; transition: border-color .15s;
    }
    .field input:focus, .field select:focus { border-color: var(--accent); }
    .toggles { display: flex; gap: 18px; margin-top: 14px; flex-wrap: wrap; }
    .toggle {
      display: inline-flex; align-items: center; gap: 8px; font-size: 0.85rem;
      cursor: pointer; user-select: none;
    }
    .toggle input { width: 16px; height: 16px; accent-color: var(--accent); }

    .submit-btn {
      margin-top: 20px; width: 100%; padding: 12px 18px; border: none; border-radius: 12px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #fff; font-size: 0.95rem; font-weight: 700; cursor: pointer;
      box-shadow: 0 8px 20px rgba(99, 102, 241, 0.35); transition: transform .1s, opacity .15s;
    }
    .submit-btn:hover { opacity: 0.94; }
    .submit-btn:active { transform: scale(0.99); }
    .submit-btn:disabled { opacity: 0.6; cursor: wait; }

    /* Result panel */
    .result-box {
      display: flex; flex-direction: column; align-items: center; text-align: center;
      padding: 18px 12px; border-radius: 14px; background: #0f172a; border: 1px solid var(--border);
    }
    .gauge-wrap { position: relative; width: 170px; height: 170px; margin: 6px 0 12px; }
    .gauge-wrap svg { transform: rotate(-90deg); width: 170px; height: 170px; }
    .gauge-bg { fill: none; stroke: #1e293b; stroke-width: 14; }
    .gauge-fg {
      fill: none; stroke: var(--accent); stroke-width: 14; stroke-linecap: round;
      stroke-dasharray: 440; stroke-dashoffset: 440; transition: stroke-dashoffset .6s ease, stroke .3s ease;
    }
    .gauge-text {
      position: absolute; inset: 0; display: flex; flex-direction: column;
      align-items: center; justify-content: center;
    }
    .gauge-pct { font-size: 2rem; font-weight: 800; letter-spacing: -0.03em; }
    .gauge-lbl { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; }

    .badge {
      display: inline-block; padding: 5px 14px; border-radius: 999px;
      font-size: 0.8rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em;
    }
    .badge.low { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }
    .badge.medium { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }
    .badge.high { background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }
    .badge.idle { background: rgba(148, 163, 184, 0.14); color: var(--muted); border: 1px solid var(--border); }

    .meta-row {
      display: flex; gap: 14px; margin-top: 12px; font-size: 0.78rem; color: var(--muted);
    }
    .factors {
      width: 100%; margin-top: 18px; text-align: left;
    }
    .factors h3 { font-size: 0.78rem; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin-bottom: 8px; }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; }
    .chip {
      font-size: 0.78rem; padding: 5px 10px; border-radius: 8px;
      background: var(--surface-2); border: 1px solid var(--border); color: var(--text);
    }

    /* History table */
    .history { margin-top: 22px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
    th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; font-size: 0.74rem; text-transform: uppercase; letter-spacing: .05em; }
    .empty { color: var(--muted); font-size: 0.84rem; padding: 12px 0; }
    .error-msg {
      margin-top: 12px; padding: 10px 12px; border-radius: 10px; font-size: 0.84rem;
      background: rgba(239, 68, 68, 0.15); border: 1px solid rgba(239, 68, 68, 0.4); color: #fca5a5;
      display: none;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <div class="logo">TC</div>
        <div>
          <h1>Telecom Churn Prediction Service</h1>
          <p>AI381 Machine Learning Operations · Group 27 · Production ML Dashboard</p>
        </div>
      </div>
      <div class="header-actions">
        <span class="pill" id="status-pill"><span class="dot" id="status-dot"></span><span id="status-text">Checking...</span></span>
        <a class="nav-link" href="/docs" target="_blank">Swagger API</a>
        <a class="nav-link" href="/metrics" target="_blank">Prometheus Metrics</a>
      </div>
    </header>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Active Model</div>
        <div class="kpi-val" id="kpi-version">--</div>
        <div class="kpi-sub" id="kpi-type">Loading metadata...</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Validation ROC-AUC</div>
        <div class="kpi-val" id="kpi-auc">--</div>
        <div class="kpi-sub" id="kpi-f1">F1: --</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Environment</div>
        <div class="kpi-val" id="kpi-env">--</div>
        <div class="kpi-sub" id="kpi-uptime">Uptime: --</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Decision Threshold</div>
        <div class="kpi-val" id="kpi-thresh">0.50</div>
        <div class="kpi-sub">Promoted via MLflow Gate</div>
      </div>
    </section>

    <div class="grid">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Subscriber Profile</h2>
          <div class="presets">
            <button type="button" class="preset-btn" onclick="applyPreset('high')">High Risk</button>
            <button type="button" class="preset-btn" onclick="applyPreset('medium')">Medium Risk</button>
            <button type="button" class="preset-btn" onclick="applyPreset('low')">Loyal</button>
          </div>
        </div>

        <form id="predict-form">
          <div class="form-grid">
            <div class="field">
              <label for="tenure_months">Tenure (Months)</label>
              <input id="tenure_months" type="number" min="0" max="120" value="3" required />
            </div>
            <div class="field">
              <label for="monthly_charges">Monthly Charges ($)</label>
              <input id="monthly_charges" type="number" step="0.5" min="1" max="1000" value="110" required />
            </div>
            <div class="field">
              <label for="total_charges">Total Charges ($)</label>
              <input id="total_charges" type="number" step="1" min="0" max="200000" value="330" required />
            </div>
            <div class="field">
              <label for="support_calls">Support Calls (90d)</label>
              <input id="support_calls" type="number" min="0" max="50" value="5" required />
            </div>
            <div class="field">
              <label for="monthly_data_gb">Monthly Data (GB)</label>
              <input id="monthly_data_gb" type="number" step="1" min="0" max="5000" value="190" required />
            </div>
            <div class="field">
              <label for="contract_type">Contract Type</label>
              <select id="contract_type">
                <option value="month-to-month" selected>Month-to-Month</option>
                <option value="one-year">One-Year</option>
                <option value="two-year">Two-Year</option>
              </select>
            </div>
            <div class="field">
              <label for="internet_service">Internet Service</label>
              <select id="internet_service">
                <option value="fiber" selected>Fiber</option>
                <option value="dsl">DSL</option>
                <option value="none">None</option>
              </select>
            </div>
            <div class="field">
              <label for="payment_method">Payment Method</label>
              <select id="payment_method">
                <option value="electronic_check" selected>Electronic Check</option>
                <option value="credit_card">Credit Card</option>
                <option value="bank_transfer">Bank Transfer</option>
                <option value="cash">Cash</option>
              </select>
            </div>
          </div>

          <div class="toggles">
            <label class="toggle"><input id="has_tech_support" type="checkbox" /> Tech Support Add-on</label>
            <label class="toggle"><input id="has_roaming_bundle" type="checkbox" /> Roaming Bundle</label>
          </div>

          <button class="submit-btn" id="submit-btn" type="submit">Predict Churn Risk</button>
          <div class="error-msg" id="error-msg"></div>
        </form>
      </div>

      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Prediction Result</h2>
        </div>

        <div class="result-box">
          <div class="gauge-wrap">
            <svg viewBox="0 0 160 160">
              <circle class="gauge-bg" cx="80" cy="80" r="70"></circle>
              <circle class="gauge-fg" id="gauge-fg" cx="80" cy="80" r="70"></circle>
            </svg>
            <div class="gauge-text">
              <div class="gauge-pct" id="res-pct">--%</div>
              <div class="gauge-lbl">Churn Prob</div>
            </div>
          </div>

          <span class="badge idle" id="res-badge">Awaiting Prediction</span>
          <div class="meta-row">
            <span id="res-ver">Model: --</span>
            <span id="res-lat">Latency: --</span>
          </div>

          <div class="factors">
            <h3>Key Risk Drivers</h3>
            <div class="chips" id="res-factors">
              <span class="chip">Submit a subscriber profile to see drivers</span>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div class="card history">
      <div class="card-header">
        <h2 class="card-title">Recent Live Predictions</h2>
      </div>
      <div id="history-empty" class="empty">No predictions yet in this session.</div>
      <table id="history-table" style="display:none;">
        <thead>
          <tr>
            <th>Time</th>
            <th>Contract</th>
            <th>Charges</th>
            <th>Calls</th>
            <th>Probability</th>
            <th>Risk Tier</th>
            <th>Latency</th>
          </tr>
        </thead>
        <tbody id="history-body"></tbody>
      </table>
    </div>
  </div>

  <script>
    const PRESETS = {
      high: {
        tenure_months: 3, monthly_charges: 110, total_charges: 330, support_calls: 5,
        monthly_data_gb: 190, contract_type: "month-to-month", internet_service: "fiber",
        payment_method: "electronic_check", has_tech_support: false, has_roaming_bundle: false
      },
      medium: {
        tenure_months: 14, monthly_charges: 72, total_charges: 1008, support_calls: 2,
        monthly_data_gb: 95, contract_type: "month-to-month", internet_service: "dsl",
        payment_method: "bank_transfer", has_tech_support: false, has_roaming_bundle: true
      },
      low: {
        tenure_months: 60, monthly_charges: 35, total_charges: 2100, support_calls: 0,
        monthly_data_gb: 45, contract_type: "two-year", internet_service: "dsl",
        payment_method: "credit_card", has_tech_support: true, has_roaming_bundle: true
      }
    };

    function applyPreset(name) {
      const p = PRESETS[name];
      if (!p) return;
      for (const [k, v] of Object.entries(p)) {
        const el = document.getElementById(k);
        if (!el) continue;
        if (el.type === "checkbox") el.checked = v;
        else el.value = v;
      }
    }

    async function loadStatus() {
      try {
        const [hRes, mRes] = await Promise.all([fetch("/health"), fetch("/model/info")]);
        const health = await hRes.json();
        const dot = document.getElementById("status-dot");
        const txt = document.getElementById("status-text");
        if (health.status === "ok") {
          dot.className = "dot ok";
          txt.textContent = "Service Healthy";
        } else {
          dot.className = "dot err";
          txt.textContent = "Degraded";
        }
        document.getElementById("kpi-env").textContent = health.environment;
        document.getElementById("kpi-uptime").textContent = `Uptime: ${health.uptime_seconds}s`;

        if (mRes.ok) {
          const info = await mRes.json();
          document.getElementById("kpi-version").textContent = info.model_version;
          document.getElementById("kpi-type").textContent = info.model_type;
          document.getElementById("kpi-auc").textContent = info.metrics?.roc_auc?.toFixed(4) ?? "--";
          document.getElementById("kpi-f1").textContent = `F1: ${info.metrics?.f1?.toFixed(4) ?? "--"}`;
          document.getElementById("kpi-thresh").textContent = Number(info.churn_threshold).toFixed(2);
        }
      } catch (e) {
        document.getElementById("status-dot").className = "dot err";
        document.getElementById("status-text").textContent = "Offline";
      }
    }

    function updateResult(payload, data) {
      const pct = Math.round(data.churn_probability * 1000) / 10;
      const circumference = 2 * Math.PI * 70;
      const offset = circumference * (1 - data.churn_probability);
      const fg = document.getElementById("gauge-fg");
      fg.style.strokeDasharray = circumference;
      fg.style.strokeDashoffset = offset;
      fg.style.stroke = data.risk_tier === "high" ? "var(--red)" :
                        data.risk_tier === "medium" ? "var(--amber)" : "var(--green)";

      document.getElementById("res-pct").textContent = `${pct.toFixed(1)}%`;
      const badge = document.getElementById("res-badge");
      badge.className = `badge ${data.risk_tier}`;
      badge.textContent = `${data.risk_tier.toUpperCase()} RISK · ${data.churn_prediction ? "LIKELY CHURN" : "RETAIN"}`;
      document.getElementById("res-ver").textContent = `Model: ${data.model_version}`;
      document.getElementById("res-lat").textContent = `Latency: ${data.latency_ms} ms`;

      const factorsEl = document.getElementById("res-factors");
      factorsEl.innerHTML = "";
      data.risk_factors.forEach((f) => {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = f;
        factorsEl.appendChild(chip);
      });

      // Prepend to history table
      document.getElementById("history-empty").style.display = "none";
      document.getElementById("history-table").style.display = "table";
      const row = document.createElement("tr");
      row.innerHTML = `
        <td>${new Date().toLocaleTimeString()}</td>
        <td>${payload.contract_type}</td>
        <td>$${payload.monthly_charges}</td>
        <td>${payload.support_calls}</td>
        <td><strong>${pct.toFixed(1)}%</strong></td>
        <td><span class="badge ${data.risk_tier}">${data.risk_tier}</span></td>
        <td>${data.latency_ms} ms</td>
      `;
      const tbody = document.getElementById("history-body");
      tbody.prepend(row);
      while (tbody.children.length > 6) tbody.removeChild(tbody.lastChild);
    }

    document.getElementById("predict-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = document.getElementById("submit-btn");
      const errBox = document.getElementById("error-msg");
      errBox.style.display = "none";
      btn.disabled = true;
      btn.textContent = "Predicting...";

      const payload = {
        tenure_months: parseInt(document.getElementById("tenure_months").value, 10),
        monthly_charges: parseFloat(document.getElementById("monthly_charges").value),
        total_charges: parseFloat(document.getElementById("total_charges").value),
        support_calls: parseInt(document.getElementById("support_calls").value, 10),
        monthly_data_gb: parseFloat(document.getElementById("monthly_data_gb").value),
        has_tech_support: document.getElementById("has_tech_support").checked,
        has_roaming_bundle: document.getElementById("has_roaming_bundle").checked,
        contract_type: document.getElementById("contract_type").value,
        internet_service: document.getElementById("internet_service").value,
        payment_method: document.getElementById("payment_method").value,
      };

      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail ? JSON.stringify(data.detail) : "Prediction failed");
        updateResult(payload, data);
      } catch (err) {
        errBox.textContent = `Error: ${err.message}`;
        errBox.style.display = "block";
      } finally {
        btn.disabled = false;
        btn.textContent = "Predict Churn Risk";
      }
    });

    loadStatus();
    setInterval(loadStatus, 15000);
  </script>
</body>
</html>
"""
