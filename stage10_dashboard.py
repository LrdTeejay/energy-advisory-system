#STAGE 10: Full Dashboard + Backend
#Intelligent Energy Advisory System


from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import pandas as pd
import json
import os
import tempfile
import uvicorn
from datetime import datetime
from typing import Optional

# ============================================
# CONFIGURATION
# ============================================
BASE_DIR = r'C:\Users\Owner\Desktop\energy advisory project'
DATA_PATHS = {
    'hourly': os.path.join(BASE_DIR, 'processed_data', 'house_1_hourly_features.csv'),
    'daily': os.path.join(BASE_DIR, 'processed_data', 'house_1_daily_features.csv'),
    'anomalies': os.path.join(BASE_DIR, 'anomalies', 'anomaly_flags.csv'),
    'patterns_freq': os.path.join(BASE_DIR, 'patterns', 'frequent_itemsets.csv'),
    'patterns_seq': os.path.join(BASE_DIR, 'patterns', 'sequential_patterns.csv'),
    'recommendations': os.path.join(BASE_DIR, 'recommendations', 'recommendations_detail.csv'),
    'rec_database': os.path.join(BASE_DIR, 'recommendations', 'recommendation_database.csv'),
    'savings': os.path.join(BASE_DIR, 'savings', 'savings_summary_ngn.json'),
}

# Data holder
data = {}

def load_csv(path: str, parse_dates: Optional[list] = None) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=parse_dates, encoding='utf-8')
    return pd.DataFrame()

# ============================================
# LIFESPAN EVENTS (modern FastAPI)
# ============================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global data
    print("Loading data...")
    data['hourly'] = load_csv(DATA_PATHS['hourly'], parse_dates=['datetime'])
    data['daily'] = load_csv(DATA_PATHS['daily'], parse_dates=['datetime'])
    data['anomalies'] = load_csv(DATA_PATHS['anomalies'], parse_dates=['datetime'])
    data['patterns_freq'] = load_csv(DATA_PATHS['patterns_freq'])
    data['patterns_seq'] = load_csv(DATA_PATHS['patterns_seq'])
    data['recommendations'] = load_csv(DATA_PATHS['recommendations'], parse_dates=['datetime'])
    data['rec_database'] = load_csv(DATA_PATHS['rec_database'])
    if os.path.exists(DATA_PATHS['savings']):
        with open(DATA_PATHS['savings'], 'r', encoding='utf-8') as f:
            data['savings'] = json.load(f)
    else:
        data['savings'] = {}
    print("Data loaded.")
    yield

app = FastAPI(lifespan=lifespan, title="Energy Advisory System", version="2.0")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ============================================
# API ENDPOINTS (same as Stage 9, kept for reference)
# ============================================
@app.get("/")
def root():
    return {"message": "Energy Advisory API", "dashboard": "/dashboard"}

@app.get("/api/dashboard")
def get_dashboard():
    if data['hourly'].empty:
        raise HTTPException(status_code=404, detail="No data loaded.")
    total_energy = data['hourly']['energy_kwh'].sum()
    num_appliances = data['hourly']['appliance'].nunique()
    peak = int(data['hourly'].groupby('hour')['energy_kwh'].mean().idxmax()) if not data['hourly'].empty else 0
    peak_energy = round(data['hourly'].groupby('hour')['energy_kwh'].mean().max(), 4) if not data['hourly'].empty else 0
    anomaly_count = len(data['anomalies'][data['anomalies']['anomaly'] == -1]) if not data['anomalies'].empty else 0
    top_consumer = data['hourly'].groupby('appliance')['energy_kwh'].sum().idxmax() if not data['hourly'].empty else "N/A"
    return {
        "total_energy_kwh": round(total_energy, 2),
        "num_appliances": num_appliances,
        "peak_hour": peak,
        "peak_hour_energy_kwh": peak_energy,
        "anomaly_count": anomaly_count,
        "top_consumer": top_consumer,
        "monthly_savings_ngn": data.get('savings', {}).get('projected_monthly_saving_ngn', 0)
    }

@app.get("/api/patterns")
def get_patterns(limit: int = 20, type: str = "sequential"):
    if type == "sequential":
        df = data.get('patterns_seq', pd.DataFrame())
        if df.empty: raise HTTPException(status_code=404, detail="Not found")
        top = df.nlargest(limit, 'absolute_support') if 'absolute_support' in df else df.head(limit)
        return top.to_dict(orient='records')
    else:
        df = data.get('patterns_freq', pd.DataFrame())
        if df.empty: raise HTTPException(status_code=404, detail="Not found")
        top = df.nlargest(limit, 'support') if 'support' in df else df.head(limit)
        return top.to_dict(orient='records')

@app.get("/api/recommendations")
def get_recommendations(limit: int = 50, severity: str = None, category: str = None):
    df = data.get('recommendations', pd.DataFrame())
    if df.empty: raise HTTPException(status_code=404, detail="Not found")
    if severity: df = df[df['severity'].str.lower() == severity.lower()]
    if category: df = df[df['category'].str.lower() == category.lower()]
    return df.head(limit).where(pd.notnull(df), None).to_dict(orient='records')

@app.get("/api/anomalies")
def get_anomalies(limit: int = 100, appliance: str = None):
    df = data.get('anomalies', pd.DataFrame())
    if df.empty: raise HTTPException(status_code=404, detail="Not found")
    anomalies = df[df['anomaly'] == -1]
    if appliance: anomalies = anomalies[anomalies['appliance'].str.lower() == appliance.lower()]
    return anomalies.head(limit).where(pd.notnull(anomalies), None).to_dict(orient='records')

@app.get("/api/reports")
def get_reports():
    savings = data.get('savings', {})
    rec_db = data.get('rec_database', pd.DataFrame()).to_dict(orient='records')
    return {"savings": savings, "recommendation_summary": rec_db}

# ============================================
# CSV EXPORT ENDPOINTS
# ============================================
@app.get("/api/export/csv")
def export_csv(type: str):
    """Download CSV of any dataset."""
    file_map = {
        'hourly': DATA_PATHS['hourly'],
        'daily': DATA_PATHS['daily'],
        'anomalies': DATA_PATHS['anomalies'],
        'recommendations': DATA_PATHS['recommendations'],
        'patterns_seq': DATA_PATHS['patterns_seq'],
        'patterns_freq': DATA_PATHS['patterns_freq']
    }
    if type not in file_map:
        raise HTTPException(status_code=400, detail="Invalid type")
    path = file_map[type]
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type='text/csv', filename=f"{type}.csv")

# ============================================
# DASHBOARD HTML PAGE
# ============================================
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Energy Advisory Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin:0; background:#f4f7fc; }
  nav { background:#1e2a3a; color:white; padding:1rem; display:flex; gap:2rem; flex-wrap:wrap; align-items:center; }
  nav a { color:white; text-decoration:none; cursor:pointer; font-weight:500; }
  .container { max-width:1400px; margin:auto; padding:1rem; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(280px,1fr)); gap:1rem; margin-bottom:2rem; }
  .card { background:white; border-radius:12px; padding:1.5rem; box-shadow:0 2px 8px rgba(0,0,0,0.05); }
  .card h3 { margin:0 0 0.5rem 0; font-size:1.1rem; color:#555; }
  .card .value { font-size:2rem; font-weight:bold; color:#1e2a3a; }
  .tabs { display:flex; gap:1rem; margin:1.5rem 0; }
  .tab-btn { padding:0.5rem 1.5rem; background:#e0e7ff; border:none; border-radius:8px; cursor:pointer; font-weight:600; }
  .tab-btn.active { background:#1e2a3a; color:white; }
  .tab-content { display:none; }
  .tab-content.active { display:block; }
  table { width:100%; border-collapse:collapse; margin-top:1rem; }
  th, td { padding:0.75rem; text-align:left; border-bottom:1px solid #eee; }
  th { background:#f9f9fb; }
  .badge { padding:0.25rem 0.75rem; border-radius:20px; font-size:0.8rem; font-weight:bold; }
  .high { background:#fee2e2; color:#b91c1c; }
  .medium { background:#fef3c7; color:#92400e; }
  .low { background:#dbeafe; color:#1e40af; }
  button { background:#1e2a3a; color:white; border:none; padding:0.5rem 1rem; border-radius:6px; cursor:pointer; }
  button:hover { background:#2c3e4e; }
</style>
</head>
<body>
<nav>
  <h2>⚡ Energy Advisory System</h2>
  <a onclick="switchTab('home')">Home</a>
  <a onclick="switchTab('appliances')">Appliances</a>
  <a onclick="switchTab('patterns')">Patterns</a>
  <a onclick="switchTab('recommendations')">Recommendations</a>
  <a onclick="switchTab('anomalies')">Anomalies</a>
  <a onclick="switchTab('reports')">Reports</a>
</nav>

<div class="container">
  <!-- Home Tab -->
  <div id="home" class="tab-content active">
    <div class="grid" id="home-cards"></div>
    <div class="card">
      <h3>Daily Energy Trend</h3>
      <canvas id="dailyChart" height="80"></canvas>
    </div>
  </div>

  <!-- Appliances Tab -->
  <div id="appliances" class="tab-content">
    <div class="grid">
      <div class="card">
        <h3>Top Energy Consumers</h3>
        <canvas id="appRankChart"></canvas>
      </div>
      <div class="card">
        <h3>Hourly Usage Pattern</h3>
        <canvas id="hourlyPatternChart"></canvas>
      </div>
    </div>
    <div class="card">
      <h3>Appliance Breakdown (Total kWh)</h3>
      <table id="app-table"><thead><tr><th>Appliance</th><th>Energy (kWh)</th><th>%</th></tr></thead><tbody></tbody></table>
    </div>
  </div>

  <!-- Patterns Tab -->
  <div id="patterns" class="tab-content">
    <div class="grid">
      <div class="card">
        <h3>Frequent Itemsets</h3>
        <table id="freq-table"><thead><tr><th>Itemset</th><th>Support</th></tr></thead><tbody></tbody></table>
      </div>
      <div class="card">
        <h3>Sequential Patterns</h3>
        <table id="seq-table"><thead><tr><th>Sequence</th><th>Support</th></tr></thead><tbody></tbody></table>
      </div>
    </div>
  </div>

  <!-- Recommendations Tab -->
  <div id="recommendations" class="tab-content">
    <div class="card">
      <h3>Energy-Saving Recommendations</h3>
      <table id="rec-table"><thead><tr><th>Pattern</th><th>Category</th><th>Severity</th><th>Potential Saving</th></tr></thead><tbody></tbody></table>
    </div>
  </div>

  <!-- Anomalies Tab -->
  <div id="anomalies" class="tab-content">
    <div class="card">
      <h3>Anomalous Usage Events</h3>
      <table id="anom-table"><thead><tr><th>Time</th><th>Appliance</th><th>Energy (kWh)</th><th>Score</th></tr></thead><tbody></tbody></table>
    </div>
  </div>

  <!-- Reports Tab -->
  <div id="reports" class="tab-content">
    <div class="card">
      <h3>Monthly Savings Report</h3>
      <div id="report-content">Loading...</div>
    </div>
    <div class="card" style="margin-top:1rem">
      <h3>Download Data</h3>
      <button onclick="window.open('/api/export/csv?type=hourly')">⬇ Hourly CSV</button>
      <button onclick="window.open('/api/export/csv?type=daily')">⬇ Daily CSV</button>
      <button onclick="window.open('/api/export/csv?type=anomalies')">⬇ Anomalies CSV</button>
      <button onclick="window.open('/api/export/csv?type=recommendations')">⬇ Recommendations CSV</button>
    </div>
  </div>
</div>

<script>
// Navigation
function switchTab(tabId) {
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
  if(tabId==='home') loadHome();
  else if(tabId==='appliances') loadAppliances();
  else if(tabId==='patterns') loadPatterns();
  else if(tabId==='recommendations') loadRecs();
  else if(tabId==='anomalies') loadAnomalies();
  else if(tabId==='reports') loadReports();
}

// Home
async function loadHome() {
  const res = await fetch('/api/dashboard');
  const d = await res.json();
  document.getElementById('home-cards').innerHTML = `
    <div class="card"><h3>Total Energy</h3><div class="value">${d.total_energy_kwh.toLocaleString()} kWh</div></div>
    <div class="card"><h3>Appliances</h3><div class="value">${d.num_appliances}</div></div>
    <div class="card"><h3>Peak Hour</h3><div class="value">${d.peak_hour}:00</div><small>${d.peak_hour_energy_kwh} kWh avg</small></div>
    <div class="card"><h3>Top Consumer</h3><div class="value">${d.top_consumer}</div></div>
    <div class="card"><h3>Anomalies</h3><div class="value">${d.anomaly_count}</div></div>
    <div class="card"><h3>Potential Monthly Saving</h3><div class="value">₦${d.monthly_savings_ngn.toLocaleString()}</div></div>
  `;
  // Daily trend chart
  const dailyRes = await fetch('/api/export/csv?type=daily');
  const csvText = await dailyRes.text();
  const rows = csvText.split('\\n').slice(1).filter(r => r.trim());
  const dates = [], energies = [];
  rows.forEach(row => {
    const cols = row.split(',');
    dates.push(cols[0]?.substring(0,10) || '');
    energies.push(parseFloat(cols[2]) || 0);
  });
  new Chart(document.getElementById('dailyChart'), {
    type: 'line',
    data: { labels: dates.slice(-90), datasets: [{ label: 'Daily kWh', data: energies.slice(-90), borderColor: '#1e2a3a', tension: 0.1 }] },
    options: { responsive: true }
  });
}

// Appliances
async function loadAppliances() {
  const [dashRes, hourlyRes] = await Promise.all([fetch('/api/dashboard'), fetch('/api/export/csv?type=hourly')]);
  const dash = await dashRes.json();
  const hourlyCsv = await hourlyRes.text();
  // Parse hourly CSV for ranking and hourly pattern
  const lines = hourlyCsv.split('\\n').slice(1).filter(l => l.trim());
  const appMap = new Map();
  lines.forEach(line => {
    const [dt, power_mean, power_max, power_min, power_std, on_seconds, energy_kwh, appliance, hour] = line.split(',');
    if(!appliance) return;
    if(!appMap.has(appliance)) appMap.set(appliance, {total:0, hours:Array(24).fill(0)});
    const obj = appMap.get(appliance);
    obj.total += parseFloat(energy_kwh)||0;
    obj.hours[parseInt(hour)] += parseFloat(energy_kwh)||0;
  });
  const sorted = [...appMap.entries()].sort((a,b) => b[1].total - a[1].total);
  // Ranking chart
  new Chart(document.getElementById('appRankChart'), {
    type: 'bar',
    data: { labels: sorted.slice(0,10).map(a=>a[0]), datasets: [{ label:'Total kWh', data:sorted.slice(0,10).map(a=>a[1].total), backgroundColor:'#1e2a3a' }] },
    options: { responsive: true }
  });
  // Hourly pattern (average across top appliances)
  const topApps = sorted.slice(0,5).map(a=>a[0]);
  const hourlyAvg = Array(24).fill(0);
  topApps.forEach(app => {
    const hrs = appMap.get(app).hours;
    hrs.forEach((v,i) => hourlyAvg[i] += v);
  });
  new Chart(document.getElementById('hourlyPatternChart'), {
    type: 'line',
    data: { labels: Array.from({length:24},(_,i)=>i+':00'), datasets: [{ label:'Avg kWh (top 5)', data:hourlyAvg, borderColor:'#e67e22', tension:0.2 }] },
    options: { responsive: true }
  });
  // Table
  const totalAll = sorted.reduce((s,a)=>s+a[1].total,0);
  const tbody = document.querySelector('#app-table tbody');
  tbody.innerHTML = sorted.map(([app, obj]) => `<tr><td>${app}</td><td>${obj.total.toFixed(2)}</td><td>${((obj.total/totalAll)*100).toFixed(1)}%</td></tr>`).join('');
}

// Patterns
async function loadPatterns() {
  const [freq, seq] = await Promise.all([
    fetch('/api/patterns?type=frequent&limit=20').then(r=>r.json()),
    fetch('/api/patterns?type=sequential&limit=20').then(r=>r.json())
  ]);
  document.querySelector('#freq-table tbody').innerHTML = freq.map(p => `<tr><td>${p.support!=null?p.itemsets:p.pattern}</td><td>${(p.support||p.relative_support).toFixed(3)}</td></tr>`).join('');
  document.querySelector('#seq-table tbody').innerHTML = seq.map(p => `<tr><td>${p.pattern}</td><td>${(p.relative_support).toFixed(3)}</td></tr>`).join('');
}

// Recommendations
async function loadRecs() {
  const recDb = await fetch('/api/reports').then(r=>r.json());
  const rows = recDb.recommendation_summary;
  document.querySelector('#rec-table tbody').innerHTML = rows.map(r => `<tr>
    <td>${r.Pattern}</td><td>${r.Category}</td>
    <td><span class="badge ${r.Severity.toLowerCase()}">${r.Severity}</span></td>
    <td>₦${r['Potential Saving (GBP)']?.(typeof r['Potential Saving (GBP)']==='number'?r['Potential Saving (GBP)'].toLocaleString():r['Potential Saving (GBP)'])}</td>
  </tr>`).join('');
}

// Anomalies
async function loadAnomalies() {
  const anomalies = await fetch('/api/anomalies?limit=200').then(r=>r.json());
  document.querySelector('#anom-table tbody').innerHTML = anomalies.map(a => `<tr>
    <td>${a.datetime?.substring(0,16)}</td><td>${a.appliance}</td>
    <td>${a.energy_kwh?.toFixed(3)}</td><td>${a.anomaly_score?.toFixed(4)}</td>
  </tr>`).join('');
}

// Reports
async function loadReports() {
  const reports = await fetch('/api/reports').then(r=>r.json());
  const s = reports.savings;
  document.getElementById('report-content').innerHTML = `
    <p><strong>Projected Monthly Saving:</strong> ₦${s.projected_monthly_saving_ngn?.toLocaleString()}</p>
    <p><strong>Energy Saved per Month:</strong> ${s.monthly_energy_saved_kwh?.toFixed(2)} kWh</p>
    <p><strong>Carbon Reduction:</strong> ${s.monthly_carbon_reduction_kg_co2?.toFixed(2)} kg CO₂</p>
    <p><strong>Data Period:</strong> ${s.data_period_days} days</p>
    <h4>By Category</h4>
    <ul>${s.categories?.map(c => `<li>${c.category}: ₦${c.monthly_naira?.toLocaleString()} (${c.monthly_kwh?.toFixed(2)} kWh, ${c.monthly_carbon_kg?.toFixed(2)} kg CO₂)</li>`).join('')}</ul>
  `;
}

// Initial load
loadHome();
</script>
</body>
</html>
"""

@app.get("/dashboard", response_class=HTMLResponse)
async def serve_dashboard():
    return DASHBOARD_HTML

# ============================================
# RUN
# ============================================
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
