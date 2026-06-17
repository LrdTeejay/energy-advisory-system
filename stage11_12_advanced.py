#STAGE 11 + 12: Advanced Dashboard with Energy Score, Forecasting,
#Gamification, Tracking, and Evaluation


import os, json, time, uuid, tempfile
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn
import xgboost as xgb
from sklearn.metrics import mean_absolute_error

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

# Feedback storage files
FEEDBACK_FILE = os.path.join(BASE_DIR, 'recommendations', 'feedback.csv')
QUESTIONNAIRE_FILE = os.path.join(BASE_DIR, 'evaluation', 'questionnaire_responses.csv')
os.makedirs(os.path.dirname(QUESTIONNAIRE_FILE), exist_ok=True)

data = {}
forecast_model = None
forecast_features = None

def load_csv(path, parse_dates=None):
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=parse_dates, encoding='utf-8')
    return pd.DataFrame()

@asynccontextmanager
async def lifespan(app: FastAPI):
    global data, forecast_model, forecast_features
    print("Loading datasets...")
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

    # Prepare forecasting model
    if not data['daily'].empty:
        df = data['daily'].copy()
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'])
            df.set_index('datetime', inplace=True)
        daily_total = df.groupby(df.index.date)['energy_kwh'].sum().reset_index()
        daily_total.columns = ['date', 'energy']
        daily_total['date'] = pd.to_datetime(daily_total['date'])
        daily_total['dayofweek'] = daily_total['date'].dt.dayofweek
        daily_total['month'] = daily_total['date'].dt.month
        daily_total['day'] = daily_total['date'].dt.day
        # Lag features
        for lag in [1,2,3,7]:
            daily_total[f'lag_{lag}'] = daily_total['energy'].shift(lag)
        daily_total.dropna(inplace=True)
        forecast_features = daily_total[['dayofweek','month','day','lag_1','lag_2','lag_3','lag_7']]
        target = daily_total['energy']
        if len(daily_total) > 7:
            model = xgb.XGBRegressor(n_estimators=100, random_state=42)
            model.fit(forecast_features, target)
            forecast_model = model
            print("Forecast model trained.")
    print("Startup complete.")
    yield

app = FastAPI(lifespan=lifespan, title="Advanced Energy Advisory", version="3.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ============================================
# Helper to ensure feedback file
# ============================================
def load_feedback():
    if os.path.exists(FEEDBACK_FILE):
        return pd.read_csv(FEEDBACK_FILE)
    return pd.DataFrame(columns=['recommendation_id','accepted','timestamp'])

def save_feedback(rec_id, accepted):
    feedback = load_feedback()
    new_row = pd.DataFrame([{'recommendation_id': rec_id, 'accepted': accepted, 'timestamp': datetime.now().isoformat()}])
    feedback = pd.concat([feedback, new_row], ignore_index=True)
    feedback.to_csv(FEEDBACK_FILE, index=False)

# ============================================
# Energy Score & Grade
# ============================================
@app.get("/api/energy_score")
def get_energy_score():
    """Calculate a dynamic energy efficiency score (0-100) and grade."""
    if data['daily'].empty:
        raise HTTPException(status_code=404, detail="No daily data.")
    df = data['daily'].copy()
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'])
        df.set_index('datetime', inplace=True)
    daily_total = df.groupby(df.index.date)['energy_kwh'].sum()
    avg_daily = daily_total.mean()
    # Benchmark: typical average daily consumption of similar households (or use overall mean)
    benchmark = avg_daily * 1.2  # 20% above average considered "normal"
    score = max(0, min(100, 100 - ((avg_daily / benchmark) * 50)))  # scale
    grade = 'A' if score >= 80 else 'B' if score >= 60 else 'C' if score >= 40 else 'D'
    return {
        "energy_score": round(score, 1),
        "grade": grade,
        "average_daily_kwh": round(avg_daily, 2),
        "benchmark_kwh": round(benchmark, 2)
    }

# ============================================
# Forecasting (next 7 days)
# ============================================
@app.get("/api/forecast")
def get_forecast():
    """Return predicted total energy for the next 7 days."""
    if forecast_model is None:
        raise HTTPException(status_code=503, detail="Forecast model not ready.")
    last_date = pd.to_datetime(forecast_features.index[-1])
    preds = []
    future_features = forecast_features.iloc[-1:].copy()
    for i in range(1,8):
        next_date = last_date + timedelta(days=i)
        feats = {
            'dayofweek': next_date.dayofweek,
            'month': next_date.month,
            'day': next_date.day,
            'lag_1': preds[-1] if preds else future_features['lag_1'].values[0],
            'lag_2': preds[-2] if len(preds)>=2 else future_features['lag_2'].values[0],
            'lag_3': preds[-3] if len(preds)>=3 else future_features['lag_3'].values[0],
            'lag_7': preds[-7] if len(preds)>=7 else future_features['lag_7'].values[0],
        }
        X = pd.DataFrame([feats])
        pred = forecast_model.predict(X)[0]
        preds.append(round(pred,2))
    dates = [(last_date + timedelta(days=i)).strftime('%Y-%m-%d') for i in range(1,8)]
    return {"dates": dates, "forecast_kwh": preds}

# ============================================
# Gamification: percentage saved vs previous month
# ============================================
@app.get("/api/gamification")
def get_gamification():
    """Compare this month's total to last month."""
    if data['daily'].empty:
        raise HTTPException(status_code=404, detail="No daily data.")
    df = data['daily'].copy()
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'])
        df['month'] = df['datetime'].dt.to_period('M')
    else:
        df['month'] = pd.to_datetime(df.index).to_period('M')
    monthly = df.groupby('month')['energy_kwh'].sum().sort_index()
    if len(monthly) < 2:
        return {"saved_percent": 0, "message": "Not enough data to compare months."}
    current_month = monthly.iloc[-1]
    previous_month = monthly.iloc[-2]
    if previous_month == 0:
        return {"saved_percent": 0, "message": "No previous consumption data."}
    saved_percent = ((previous_month - current_month) / previous_month) * 100
    return {
        "current_month": str(monthly.index[-1]),
        "previous_month": str(monthly.index[-2]),
        "saved_percent": round(saved_percent, 1),
        "message": f"You saved {saved_percent:.1f}% this month!" if saved_percent > 0 else "Consumption increased compared to last month."
    }

# ============================================
# Recommendation Acceptance Tracking
# ============================================
@app.post("/api/recommendation/feedback")
def submit_feedback(rec_id: str = Query(...), accepted: bool = Query(...)):
    save_feedback(rec_id, accepted)
    return {"status": "recorded"}

@app.get("/api/recommendation/feedback_stats")
def feedback_stats():
    fb = load_feedback()
    if fb.empty:
        return {"total": 0, "accepted": 0, "rejected": 0}
    total = len(fb)
    accepted = fb['accepted'].sum()
    return {"total": total, "accepted": int(accepted), "rejected": total - int(accepted)}

# ============================================
# Technical Evaluation
# ============================================
@app.get("/api/evaluation/technical")
def technical_evaluation():
    """Return technical metrics: pattern accuracy (support, confidence, lift) + system response."""
    start = time.time()
    # Get association rules from frequent itemsets if available
    if not data['patterns_freq'].empty:
        from mlxtend.frequent_patterns import association_rules
        df_freq = data['patterns_freq']
        # Try to parse itemsets (they may be frozenset strings) – skip if not
        try:
            df_freq['itemsets'] = df_freq['itemsets'].apply(lambda x: frozenset(eval(x)) if isinstance(x,str) else x)
            rules = association_rules(df_freq, metric="confidence", min_threshold=0.1)
            avg_support = rules['support'].mean() if not rules.empty else 0
            avg_confidence = rules['confidence'].mean() if not rules.empty else 0
            avg_lift = rules['lift'].mean() if not rules.empty else 0
        except:
            avg_support = avg_confidence = avg_lift = None
    else:
        avg_support = avg_confidence = avg_lift = None

    # Simulate API response time
    api_latency = (time.time() - start) * 1000  # ms
    return {
        "pattern_accuracy": {
            "avg_support": round(avg_support,4) if avg_support else "N/A",
            "avg_confidence": round(avg_confidence,4) if avg_confidence else "N/A",
            "avg_lift": round(avg_lift,4) if avg_lift else "N/A"
        },
        "response_time_ms": round(api_latency, 2),
        "api_latency_ms": round(api_latency, 2)  # using same for simplicity
    }

# ============================================
# User Evaluation Questionnaire
# ============================================
QUESTIONNAIRE = [
    {"id":1, "question":"The energy-saving recommendation was clear.", "type":"likert5"},
    {"id":2, "question":"The recommendation was useful.", "type":"likert5"},
    {"id":3, "question":"The dashboard is easy to use.", "type":"likert5"},
]

@app.get("/api/evaluation/questionnaire")
def get_questionnaire():
    return QUESTIONNAIRE

@app.post("/api/evaluation/submit")
async def submit_questionnaire(request: Request):
    answers = await request.json()  # expect list of {question_id: int, answer: int}
    if not isinstance(answers, list):
        raise HTTPException(400, "Expected list of answers.")
    # Append to file
    df_existing = pd.DataFrame()
    if os.path.exists(QUESTIONNAIRE_FILE):
        df_existing = pd.read_csv(QUESTIONNAIRE_FILE)
    new_rows = []
    for ans in answers:
        new_rows.append({"question_id": ans['question_id'], "answer": ans['answer'], "timestamp": datetime.now().isoformat()})
    df_new = pd.DataFrame(new_rows)
    df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    df_combined.to_csv(QUESTIONNAIRE_FILE, index=False)
    return {"status": "submitted"}

# ============================================
# ADVANCED DASHBOARD HTML
# ============================================
ADVANCED_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Advanced Energy Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  body { font-family: 'Segoe UI', sans-serif; margin:0; background:#f4f7fc; }
  nav { background:#1e2a3a; color:white; padding:1rem; display:flex; gap:1.5rem; align-items:center; }
  nav a { color:white; text-decoration:none; cursor:pointer; font-weight:500; }
  .container { max-width:1400px; margin:auto; padding:1rem; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(250px,1fr)); gap:1rem; margin:1.5rem 0; }
  .card { background:white; border-radius:12px; padding:1.5rem; box-shadow:0 2px 8px rgba(0,0,0,0.05); }
  .value { font-size:2rem; font-weight:bold; color:#1e2a3a; }
  .badge { padding:0.25rem 0.75rem; border-radius:20px; font-size:0.8rem; }
  .high { background:#fee2e2; color:#b91c1c; } .medium { background:#fef3c7; color:#92400e; }
  button, .btn { background:#1e2a3a; color:white; border:none; padding:0.5rem 1rem; border-radius:6px; cursor:pointer; margin:0.2rem; }
  .tab { display:none; } .tab.active { display:block; }
  .likert { display:flex; gap:1rem; align-items:center; }
</style>
</head>
<body>
<nav>
  <h2>⚡ Advanced Energy Advisor</h2>
  <a onclick="showTab('home')">Home</a>
  <a onclick="showTab('forecast')">Forecast</a>
  <a onclick="showTab('tracking')">Tracking</a>
  <a onclick="showTab('evaluation')">Evaluation</a>
</nav>
<div class="container">
  <div id="home" class="tab active">
    <div class="grid" id="scorecards"></div>
    <div class="card"><h3>Daily Trend</h3><canvas id="dailyChart"></canvas></div>
  </div>
  <div id="forecast" class="tab">
    <div class="card"><h3>7-Day Forecast</h3><canvas id="forecastChart"></canvas></div>
    <div class="card"><h3>Gamification</h3><p id="gamificationMsg"></p></div>
  </div>
  <div id="tracking" class="tab">
    <div class="card"><h3>Recommendation Feedback</h3>
      <p>Did you follow this recommendation? <span id="recText"></span></p>
      <button onclick="submitFeedback(true)">✅ Yes</button>
      <button onclick="submitFeedback(false)">❌ No</button>
      <p id="feedbackStatus"></p>
    </div>
    <div class="card"><h3>Feedback Stats</h3><div id="stats"></div></div>
  </div>
  <div id="evaluation" class="tab">
    <div class="card"><h3>Technical Metrics</h3><div id="techEval"></div></div>
    <div class="card"><h3>User Questionnaire</h3>
      <div id="questionnaire"></div>
      <button onclick="submitQuestionnaire()">Submit Answers</button>
      <p id="questionnaireStatus"></p>
    </div>
  </div>
</div>
<script>
// Navigation
function showTab(id) {
  document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  if(id==='home') loadHome();
  if(id==='forecast') loadForecast();
  if(id==='tracking') loadTracking();
  if(id==='evaluation') loadEvaluation();
}

// HOME
async function loadHome() {
  const [score, dash] = await Promise.all([
    fetch('/api/energy_score').then(r=>r.json()),
    fetch('/api/dashboard').then(r=>r.json())
  ]);
  document.getElementById('scorecards').innerHTML = `
    <div class="card"><h3>Energy Score</h3><div class="value">${score.energy_score}/100</div>Grade: ${score.grade}</div>
    <div class="card"><h3>Total Energy</h3><div class="value">${dash.total_energy_kwh.toLocaleString()} kWh</div></div>
    <div class="card"><h3>Top Consumer</h3><div class="value">${dash.top_consumer}</div></div>
    <div class="card"><h3>Potential Saving</h3><div class="value">₦${dash.monthly_savings_ngn.toLocaleString()}</div></div>
  `;
  const dailyRes = await fetch('/api/export/csv?type=daily');
  const csvText = await dailyRes.text();
  const rows = csvText.split('\\n').slice(1).filter(r=>r.trim());
  const dates=[], energies=[];
  rows.forEach(r=>{ const c=r.split(','); dates.push(c[0]?.substring(0,10)); energies.push(parseFloat(c[2])||0); });
  new Chart(document.getElementById('dailyChart'), {
    type:'line', data:{labels:dates.slice(-90), datasets:[{label:'kWh',data:energies.slice(-90),borderColor:'#1e2a3a'}]}
  });
}

// FORECAST + GAMIFICATION
async function loadForecast() {
  const [forecast, gami] = await Promise.all([
    fetch('/api/forecast').then(r=>r.json()),
    fetch('/api/gamification').then(r=>r.json())
  ]);
  new Chart(document.getElementById('forecastChart'), {
    type:'bar', data:{labels:forecast.dates, datasets:[{label:'Predicted kWh',data:forecast.forecast_kwh,backgroundColor:'#e67e22'}]}
  });
  document.getElementById('gamificationMsg').innerText = gami.message + ` (${gami.saved_percent}%)`;
}

// TRACKING
let currentRecId = null;
async function loadTracking() {
  const recs = await fetch('/api/recommendations?limit=1').then(r=>r.json());
  if(recs.length>0) {
    currentRecId = recs[0].rule_name; // using rule_name as ID for simplicity
    document.getElementById('recText').innerText = recs[0].recommendation;
  }
  const stats = await fetch('/api/recommendation/feedback_stats').then(r=>r.json());
  document.getElementById('stats').innerHTML = `Accepted: ${stats.accepted}, Rejected: ${stats.rejected}`;
}
async function submitFeedback(accepted) {
  if(!currentRecId) return;
  await fetch(`/api/recommendation/feedback?rec_id=${encodeURIComponent(currentRecId)}&accepted=${accepted}`, {method:'POST'});
  document.getElementById('feedbackStatus').innerText = 'Thank you!';
}

EVALUATION
async function loadEvaluation() {
  const tech = await fetch('/api/evaluation/technical').then(r=>r.json());
  document.getElementById('techEval').innerHTML = `
    <p>Avg Support: ${tech.pattern_accuracy.avg_support}</p>
    <p>Avg Confidence: ${tech.pattern_accuracy.avg_confidence}</p>
    <p>Avg Lift: ${tech.pattern_accuracy.avg_lift}</p>
    <p>Response Time: ${tech.response_time_ms} ms</p>`;
  const q = await fetch('/api/evaluation/questionnaire').then(r=>r.json());
  let html = '';
  q.forEach(qu => {
    html += `<p>${qu.question}</p><div class="likert">`;
    for(let i=1;i<=5;i++) html += `<label><input type="radio" name="q${qu.id}" value="${i}"> ${i}</label>`;
    html += '</div>';
  });
  document.getElementById('questionnaire').innerHTML = html;
}
async function submitQuestionnaire() {
  const answers = [];
  document.querySelectorAll('[name^="q"]:checked').forEach(el => {
    answers.push({question_id: parseInt(el.name.substring(1)), answer: parseInt(el.value)});
  });
  await fetch('/api/evaluation/submit', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(answers)});
  document.getElementById('questionnaireStatus').innerText = 'Submitted!';
}

// Initial load
loadHome();
</script>
</body>
</html>
"""

@app.get("/dashboard", response_class=HTMLResponse)
async def advanced_dashboard():
    return ADVANCED_HTML

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
