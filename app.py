"""
╔══════════════════════════════════════════════════════════════╗
║         AI CASH FLOW PREDICTION — app.py                    ║
║  Crash-safe version — lazy imports, no segfault on macOS   ║
║  Run:  python app.py                                        ║
║  Open: http://localhost:5001                                ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'    # prevent OpenMP crash on Mac
os.environ['OMP_NUM_THREADS']       = '1'       # single-thread = no conflict
os.environ['TOKENIZERS_PARALLELISM']= 'false'

from flask import Flask, render_template_string, request, jsonify
import numpy as np
import pandas as pd
import joblib, json, traceback
from datetime import date, timedelta

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  LAZY IMPORT — torch loads only when first prediction is made
# ─────────────────────────────────────────────────────────────────────────────

_torch = None
_nn    = None

def get_torch():
    global _torch, _nn
    if _torch is None:
        import torch
        import torch.nn as nn
        _torch = torch
        _nn    = nn
    return _torch, _nn


def build_lstm_class():
    torch, nn = get_torch()

    class CashFlowLSTM(nn.Module):
        def __init__(self, input_size, hidden=48, layers=2, drop=0.2):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden, layers,
                                batch_first=True, dropout=drop)
            self.fc   = nn.Sequential(
                nn.Linear(hidden, 24), nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(24, 1)
            )
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :]).squeeze(-1)

    return CashFlowLSTM

# ─────────────────────────────────────────────────────────────────────────────
# 2.  GLOBAL STATE
# ─────────────────────────────────────────────────────────────────────────────

ARTIFACTS_LOADED   = False
LOAD_ERROR         = ''
model_base         = None
model_opt          = None
model_pess         = None
lstm_model         = None
scalers            = {}
last_known_balance = 0.0
lstm_config        = {}

REQUIRED_FILES = [
    'model_base.pkl', 'model_opt.pkl', 'model_pess.pkl',
    'cashflow_scalers.pkl', 'last_known_balance.pkl',
    'lstm_best.pt', 'lstm_config.pkl'
]

FLOAT_FEATS = [
    'opening_balance', 'daily_inflow', 'daily_outflow', 'invoices_due',
    'salary_paid', 'net_cash_movement', 'rolling_avg_30d',
    'lag_7', 'lag_30', 'days_to_next_salary', 'avg_payment_delay',
    'receivable_next_30d'
]

# ─────────────────────────────────────────────────────────────────────────────
# 3.  ARTIFACT LOADER (lazy — called on first /predict request)
# ─────────────────────────────────────────────────────────────────────────────

def try_load_artifacts():
    global ARTIFACTS_LOADED, LOAD_ERROR
    global model_base, model_opt, model_pess, lstm_model
    global scalers, last_known_balance, lstm_config

    if ARTIFACTS_LOADED:
        return True

    missing = [f for f in REQUIRED_FILES if not os.path.exists(f)]
    if missing:
        LOAD_ERROR = f'Missing files: {", ".join(missing)}'
        return False

    try:
        model_base = joblib.load('model_base.pkl')
        model_opt  = joblib.load('model_opt.pkl')
        model_pess = joblib.load('model_pess.pkl')

        scalers            = joblib.load('cashflow_scalers.pkl')
        last_known_balance = float(joblib.load('last_known_balance.pkl'))
        lstm_config        = joblib.load('lstm_config.pkl')

        torch, _     = get_torch()
        CashFlowLSTM = build_lstm_class()
        input_size   = lstm_config.get('input_size', 16)
        lstm_model   = CashFlowLSTM(input_size)
        lstm_model.load_state_dict(
            torch.load('lstm_best.pt', map_location='cpu',
                       weights_only=True))
        lstm_model.eval()

        ARTIFACTS_LOADED = True
        LOAD_ERROR       = ''
        print('✅ All model artifacts loaded.')
        return True

    except Exception as e:
        LOAD_ERROR = str(e)
        traceback.print_exc()
        return False

# ─────────────────────────────────────────────────────────────────────────────
# 4.  PREDICTION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def signed_log(x):
    return float(np.sign(x) * np.log1p(np.abs(x)))

def inverse_transform(sv, sc):
    """Returns the delta (movement) by reversing the signed-log and scaler."""
    u = sc.inverse_transform([[sv]])[0][0]
    return float(np.sign(u) * np.expm1(np.abs(u)))

def build_feature_vector(data, bp):
    net   = data['daily_inflow'] - data['daily_outflow']
    today = date.today()
    raw = {
        'opening_balance'    : data['opening_balance'],
        'daily_inflow'       : data['daily_inflow'],
        'daily_outflow'      : data['daily_outflow'],
        'invoices_due'       : data.get('invoices_due', 0),
        'salary_paid'        : data.get('salary_paid', 0),
        'net_cash_movement'  : net,
        'rolling_avg_30d'    : data.get('rolling_avg_30d', net),
        'lag_7'              : data.get('lag_7', net),
        'lag_30'             : data.get('lag_30', net),
        'days_to_next_salary': (bp['salary_day'] - today.day) % 31,
        'avg_payment_delay'  : bp['avg_payment_delay'],
        'receivable_next_30d': data.get('receivable_next_30d', 0)
    }
    binary = {
        'month'        : today.month,
        'is_anomaly'   : 0,
        'is_month_end' : 1 if today.day >= 28 else 0,
        'is_salary_day': 1 if data.get('salary_paid', 0) > 0 else 0
    }
    row = []
    for col in FLOAT_FEATS:
        diff   = signed_log(raw[col])
        sc     = scalers.get(col)
        try:    scaled = float(sc.transform([[diff]])[0][0]) if sc else diff
        except: scaled = diff
        row.append(scaled)
    for col in ['month', 'is_anomaly', 'is_month_end', 'is_salary_day']:
        row.append(binary[col])
    return np.array(row, dtype=np.float32)


def run_forecast(fv, start_bal, horizon=90):
    torch, _ = get_torch()
    seq_len  = lstm_config.get('seq_len', 30)
    window   = np.tile(fv, (seq_len, 1))
    run_bal  = start_bal
    base_p, opt_p, pess_p = [], [], []

    for _ in range(horizon):
        row    = window[-1:].reshape(1, -1)
        lgbm_b = float(model_base.predict(row)[0])
        lgbm_o = float(model_opt.predict(row)[0])
        lgbm_p = float(model_pess.predict(row)[0])
        lstm_model.eval()
        with torch.no_grad():
            seq_t  = torch.FloatTensor(window).unsqueeze(0)
            lstm_v = float(lstm_model(seq_t).item())
        
        # Ensemble predictions (scaled space)
        ens_b = lgbm_b * 0.60 + lstm_v * 0.40
        ens_o = lgbm_o * 0.60 + lstm_v * 0.40 * 1.08
        ens_p = lgbm_p * 0.60 + lstm_v * 0.40 * 0.92
        
        sc_t  = scalers.get('net_cash_movement')
        
        # Calculate daily movement (delta)
        ab = inverse_transform(ens_b, sc_t) if sc_t else ens_b
        ao = inverse_transform(ens_o, sc_t) if sc_t else ens_o
        ap = inverse_transform(ens_p, sc_t) if sc_t else ens_p
        
        base_p.append(round(ab, 2))
        opt_p.append(round(ao, 2))
        pess_p.append(round(ap, 2))
        
        # Autoregressive update: apply predicted movement to the rolling balance
        run_bal += ab
        
        # Prepare next feature vector (shifted window)
        next_fv = window[-1].copy()
        
        # Update opening balance and net movement features for the next step
        try:
            # opening_balance at index 0
            sc_ob = scalers.get('opening_balance')
            if sc_ob:
                l_ob = signed_log(run_bal)
                next_fv[0] = float(sc_ob.transform([[l_ob]])[0][0])
            
            # net_cash_movement at index 5
            sc_net = scalers.get('net_cash_movement')
            if sc_net:
                l_net = signed_log(ab)
                next_fv[5] = float(sc_net.transform([[l_net]])[0][0])
        except:
            pass 

        window = np.vstack([window[1:], next_fv])

    return base_p, opt_p, pess_p


def calc_pl(bp_l, bp, horizon):
    """Calculates monthly and quarterly profit/loss by combining AI predictions with Business Profile."""
    # Fixed monthly financial commitments
    mf  = (bp.get('monthly_payroll', 0) + bp.get('monthly_rent', 0) +
           bp.get('monthly_emi', 0)     + bp.get('monthly_other', 0))
    
    # Baseline expected revenue/expenses from profile (user input)
    base_rev = bp.get('monthly_revenue', 0.0)
    base_exp = bp.get('monthly_expenses', 0.0)

    res = {}
    nm  = horizon // 30
    all_inflows = []
    all_nets    = []
    
    for i in range(1, nm + 1):
        s, e   = (i-1)*30, i*30
        sl     = bp_l[s:min(e, len(bp_l))]
        
        # Inflows: AI predicted daily net movement (if positive) + Baseline revenue
        inf_   = sum(max(0, v) for v in sl) + base_rev
        # Outflows: AI predicted daily net movement (if negative) + Baseline expenses + Fixed costs
        out_   = sum(abs(min(0, v)) for v in sl) + base_exp + mf
        
        net_   = inf_ - out_
        pct_   = (net_ / inf_ * 100) if inf_ > 0 else -100.0
        status = ('profit' if net_ > inf_*0.01 else
                  'loss'   if net_ < -inf_*0.01 else 'breakeven')
        
        res[f'month_{i}'] = {
            'net_amount': round(net_, 2),
            'percentage': round(pct_, 2),
            'status': status
        }
        all_inflows.append(inf_)
        all_nets.append(net_)

    qt = sum(all_nets)
    qi = sum(all_inflows)
    qp = (qt / qi * 100) if qi > 0 else -100.0
    
    # Trend calculation
    pcts = [res[f'month_{i}']['percentage'] for i in range(1, nm+1)]
    if len(pcts) >= 2:
        diffs = [pcts[j+1]-pcts[j] for j in range(len(pcts)-1)]
        trend = ('improving' if all(d >  0.5 for d in diffs) else
                  'declining' if all(d < -0.5 for d in diffs) else
                  'stable'    if all(abs(d)<=0.5 for d in diffs) else 'volatile')
    else:
        trend = 'stable'
        
    res['quarterly_total']      = round(qt, 2)
    res['quarterly_percentage'] = round(qp, 2)
    res['profit_trend']         = trend
    return res
def calc_alerts(base_p, pess_p, pl_res, bp, horizon):
    thr   = (bp['monthly_payroll'] + bp['monthly_rent'] +
             bp['monthly_emi']     + bp['monthly_other']) * 0.5
    run_b = last_known_balance
    bal   = []
    for v in pess_p:
        run_b += v; bal.append(run_b)
    start  = date.today()
    fdates = [start + timedelta(days=i) for i in range(horizon)]
    short  = [d.strftime('%Y-%m-%d') for d, b in zip(fdates, bal) if b < thr]
    worst  = min(bal) if bal else 0
    sf     = min(0, worst - thr)
    sev    = ('none'   if sf == 0 else
              'low'    if sf > -thr*0.25 else
              'medium' if sf > -thr*0.50 else
              'high'   if sf > -thr*0.75 else 'critical')
    du     = next((i+1 for i, b in enumerate(bal) if b < thr), None)
    nm     = horizon // 30
    lm     = [i for i in range(1, nm+1)
               if pl_res.get(f'month_{i}', {}).get('status') == 'loss']
    if sev in ['high','critical'] and du and du < 14:
        act = f'URGENT: Shortage in {du} days. Follow up on invoices or draw on credit line.'
    elif sev == 'medium' and short:
        act = f'Cash drops below threshold on {short[0]}. Review discretionary outflows.'
    elif lm:
        amt = abs(pl_res[f'month_{lm[0]}']['net_amount'])
        act = f'Month {lm[0]} projected loss ₹{amt:,.0f}. Review expense categories.'
    elif pl_res.get('profit_trend') == 'declining':
        act = 'Profit declining month-over-month. Investigate rising costs.'
    else:
        act = 'Cash position healthy. No action required.'
    return {
        'shortage_risk': 1 if short else 0,
        'shortage_dates': short[:5],
        'shortage_severity': sev,
        'shortage_worst_amount': round(sf, 2),
        'days_until_shortage': du,
        'loss_alert': 1 if lm else 0,
        'loss_months': lm,
        'recommended_action': act
    }


def get_shap_drivers(fv):
    try:
        import shap
        explainer = shap.TreeExplainer(model_base)
        sv        = explainer.shap_values(fv.reshape(1, -1))
        names     = ([f'{c}_diff' for c in FLOAT_FEATS] +
                     ['month','is_anomaly','is_month_end','is_salary_day'])
        pairs     = sorted(zip(names, sv[0]),
                           key=lambda x: abs(x[1]), reverse=True)[:8]
        return [{'feature': f, 'shap_value': round(float(v), 4),
                 'direction': 'positive' if v >= 0 else 'negative'}
                for f, v in pairs]
    except Exception:
        try:
            imp   = model_base.feature_importances_
            names = ([f'{c}_diff' for c in FLOAT_FEATS] +
                     ['month','is_anomaly','is_month_end','is_salary_day'])
            pairs = sorted(zip(names[:len(imp)], imp),
                           key=lambda x: x[1], reverse=True)[:8]
            return [{'feature': f, 'shap_value': round(float(v), 4),
                     'direction': 'positive'} for f, v in pairs]
        except Exception:
            return []

# ─────────────────────────────────────────────────────────────────────────────
# 5.  HTML TEMPLATE
# ─────────────────────────────────────────────────────────────────────────────

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Cash Flow Predictor</title>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',system-ui,sans-serif;background:#0f172a;color:#e2e8f0;min-height:100vh}
.header{background:linear-gradient(135deg,#1e3a5f,#0f4c75);padding:24px 40px;border-bottom:1px solid #1e40af}
.header h1{font-size:1.7rem;font-weight:700;color:#fff}
.header p{color:#93c5fd;margin-top:4px;font-size:.88rem}
.container{max-width:1080px;margin:28px auto;padding:0 20px}
.banner{padding:11px 18px;border-radius:9px;margin-bottom:20px;font-size:.88rem}
.ok{background:#14532d;border:1px solid #166534;color:#86efac}
.err{background:#450a0a;border:1px solid #991b1b;color:#fca5a5}
.warn{background:#451a03;border:1px solid #92400e;color:#fcd34d}
.card{background:#1e293b;border-radius:12px;padding:24px;margin-bottom:20px;border:1px solid #334155}
.card h2{font-size:1rem;font-weight:600;color:#93c5fd;margin-bottom:18px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}
@media(max-width:640px){.grid,.grid3{grid-template-columns:1fr}}
.fg{display:flex;flex-direction:column;gap:5px}
.fg label{font-size:.8rem;color:#94a3b8;font-weight:500}
.fg input,.fg select{padding:9px 13px;border-radius:7px;border:1px solid #334155;
  background:#0f172a;color:#e2e8f0;font-size:.93rem;transition:border-color .2s}
.fg input:focus,.fg select:focus{outline:none;border-color:#3b82f6}
.net{background:#0f172a;border:1px solid #334155;border-radius:7px;
     padding:11px 14px;text-align:center;font-size:.95rem;font-weight:600}
.btn{padding:12px 26px;border-radius:9px;border:none;cursor:pointer;
     font-size:.93rem;font-weight:600;transition:all .2s}
.btn-p{background:#2563eb;color:#fff;width:100%;margin-top:6px}
.btn-p:hover{background:#1d4ed8}
.btn-p:disabled{background:#475569;cursor:not-allowed}
.sw{display:none;text-align:center;padding:36px;color:#94a3b8}
.spin{width:34px;height:34px;border:3px solid #334155;border-top-color:#3b82f6;
      border-radius:50%;animation:sp .8s linear infinite;margin:0 auto 10px}
@keyframes sp{to{transform:rotate(360deg)}}
#results{display:none;margin-top:4px}
.mrow{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:18px}
@media(max-width:580px){.mrow{grid-template-columns:1fr}}
.metric{background:#0f172a;border-radius:9px;padding:16px;border:1px solid #334155;text-align:center}
.metric .v{font-size:1.4rem;font-weight:700;margin-bottom:3px}
.metric .l{font-size:.76rem;color:#64748b}
.profit{color:#4ade80}.loss{color:#f87171}.neutral{color:#facc15}
.mgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
@media(max-width:560px){.mgrid{grid-template-columns:1fr}}
.mc{background:#0f172a;border-radius:9px;padding:16px;text-align:center;border:1px solid #334155}
.mc h4{font-size:.78rem;color:#64748b;margin-bottom:7px}
.mc .amt{font-size:1.2rem;font-weight:700}
.mc .pct{font-size:.8rem;margin-top:3px}
.al{border-radius:9px;padding:14px 18px;margin-bottom:14px;font-size:.86rem;line-height:1.6}
.al-none{background:#14532d22;border:1px solid #166534}
.al-low{background:#713f1222;border:1px solid #92400e}
.al-medium{background:#92400e22;border:1px solid #b45309}
.al-high{background:#7f1d1d22;border:1px solid #991b1b}
.al-critical{background:#450a0a;border:2px solid #dc2626}
.dl{list-style:none;display:flex;flex-direction:column;gap:7px}
.di{display:flex;justify-content:space-between;align-items:center;
    padding:9px 13px;background:#0f172a;border-radius:7px;border:1px solid #334155;font-size:.83rem}
.bar{height:5px;border-radius:3px;min-width:16px}
.errmsg{color:#f87171;background:#450a0a;border:1px solid #991b1b;
        border-radius:7px;padding:13px;font-size:.86rem;margin-top:16px}
pre{font-size:.72rem;color:#94a3b8;overflow-x:auto;white-space:pre-wrap}
</style>
</head>
<body>
<div class="header">
  <h1>💰 AI Cash Flow Predictor</h1>
  <p>3-Month Forecast · Profit/Loss % · Shortage Alerts · SHAP Drivers</p>
</div>
<div class="container">

{% if not artifacts_ok %}
  {% if missing_files %}
  <div class="banner warn">
    ⚠ Model files not found: <b>{{ missing_files }}</b><br>
    Run Colab notebook (Cells 1→15), download the 7 .pkl/.pt files, paste them in this folder, then refresh.<br>
    The form is available — predictions will work once files are present.
  </div>
  {% else %}
  <div class="banner err">❌ {{ load_error }}</div>
  {% endif %}
{% else %}
<div class="banner ok">✅ Model loaded — LightGBM + LSTM ensemble ready</div>
{% endif %}

<form id="f">
  <div class="card">
    <h2>📋 Business Profile</h2>
    <div class="grid">
      <div class="fg"><label>Business type</label>
        <select name="business_type">
          <option>Manufacturing</option><option>Retail</option>
          <option selected>Services / Consulting</option><option>E-commerce</option>
          <option>Healthcare</option><option>Construction</option>
          <option>Restaurant / Food</option><option>Trading</option><option>Other</option>
        </select></div>
      <div class="fg"><label>Forecast horizon</label>
        <select name="forecast_horizon">
          <option value="30">30 days (1 month)</option>
          <option value="60">60 days (2 months)</option>
          <option value="90" selected>90 days (3 months)</option>
        </select></div>
      <div class="fg"><label>Monthly revenue (₹)</label>
        <input type="number" name="monthly_revenue" value="500000" min="1" required></div>
      <div class="fg"><label>Monthly expenses (₹)</label>
        <input type="number" name="monthly_expenses" value="350000" min="1" required></div>
      <div class="fg"><label>Monthly payroll (₹)</label>
        <input type="number" name="monthly_payroll" value="120000" min="0"></div>
      <div class="fg"><label>Monthly rent / lease (₹)</label>
        <input type="number" name="monthly_rent" value="30000" min="0"></div>
      <div class="fg"><label>Monthly loan EMI (₹)</label>
        <input type="number" name="monthly_emi" value="15000" min="0"></div>
      <div class="fg"><label>Other fixed monthly costs (₹)</label>
        <input type="number" name="monthly_other" value="10000" min="0"></div>
      <div class="fg"><label>Salary day (day of month)</label>
        <select name="salary_day">
          {% for d in range(1,32) %}<option value="{{d}}" {% if d==25 %}selected{% endif %}>{{d}}</option>{% endfor %}
        </select></div>
      <div class="fg"><label>Avg customer payment delay (days)</label>
        <input type="number" name="avg_payment_delay" value="15" min="0" max="365"></div>
      <div class="fg"><label>Credit facility limit (₹, 0 if none)</label>
        <input type="number" name="credit_limit" value="0" min="0"></div>
      <div class="fg"><label>Number of active customers</label>
        <input type="number" name="num_customers" value="5" min="1"></div>
    </div>
  </div>

  <div class="card">
    <h2>📅 Today's Transactions</h2>
    <div class="grid">
      <div class="fg"><label>Opening bank balance (₹)</label>
        <input type="number" id="ob" name="opening_balance" value="500000" min="1" required oninput="upd()"></div>
      <div style="display:flex;align-items:flex-end">
        <div class="net" id="nd" style="width:100%">Net: ₹0</div></div>
      <div class="fg"><label>Total inflow today (₹)</label>
        <input type="number" id="inf" name="daily_inflow" value="25000" min="0" required oninput="upd()"></div>
      <div class="fg"><label>Total outflow today (₹)</label>
        <input type="number" id="out" name="daily_outflow" value="18000" min="0" required oninput="upd()"></div>
      <div class="fg"><label>Invoices due today (₹)</label>
        <input type="number" name="invoices_due" value="0" min="0"></div>
      <div class="fg"><label>Invoices received today (₹)</label>
        <input type="number" name="invoices_paid" value="0" min="0"></div>
      <div class="fg"><label>Salary paid today (₹, 0 if not salary day)</label>
        <input type="number" name="salary_paid" value="0" min="0"></div>
      <div class="fg"><label>Fixed costs paid today (₹)</label>
        <input type="number" name="fixed_costs_today" value="0" min="0"></div>
    </div>
  </div>

  <div class="card">
    <h2>📊 Recent History <span style="color:#64748b;font-weight:400;font-size:.8rem">(optional)</span></h2>
    <div class="grid3">
      <div class="fg"><label>Rolling 30-day avg net cash (₹)</label>
        <input type="number" name="rolling_avg_30d" value="0"></div>
      <div class="fg"><label>Net cash 7 days ago (₹)</label>
        <input type="number" name="lag_7" value="0"></div>
      <div class="fg"><label>Net cash 30 days ago (₹)</label>
        <input type="number" name="lag_30" value="0"></div>
      <div class="fg"><label>Invoices due in next 30 days (₹)</label>
        <input type="number" name="receivable_next_30d" value="0" min="0"></div>
    </div>
  </div>

  <button type="submit" class="btn btn-p" id="sb">🚀 Generate Cash Flow Forecast</button>
</form>

<div class="sw" id="sw"><div class="spin"></div>Running ensemble model…</div>

<div id="results">
  <div class="card" style="margin-top:24px">
    <h2>📈 Forecast Summary</h2>
    <div class="mrow" id="sm"></div>
  </div>
  <div class="card">
    <h2>💵 Monthly Profit / Loss</h2>
    <div class="mgrid" id="mg"></div>
  </div>
  <div class="card">
    <h2>🚨 Alerts &amp; Recommendations</h2>
    <div id="ab"></div>
  </div>
  <div class="card">
    <h2>🔍 Top Forecast Drivers</h2>
    <ul class="dl" id="dl"></ul>
  </div>
</div>

<div class="errmsg" id="eb" style="display:none"></div>
</div>

<script>
function fmt(v){
  const a=Math.abs(v);
  if(a>=1e7)return(v/1e7).toFixed(2)+' Cr';
  if(a>=1e5)return(v/1e5).toFixed(2)+' L';
  return new Intl.NumberFormat('en-IN').format(Math.round(v));
}
function upd(){
  const o=+document.getElementById('ob').value||0;
  const i=+document.getElementById('inf').value||0;
  const u=+document.getElementById('out').value||0;
  const n=i-u,c=o+n,el=document.getElementById('nd');
  const col=n>=0?'#4ade80':'#f87171',s=n>=0?'+':'';
  el.innerHTML=`<span style="color:${col}">${s}₹${fmt(n)}</span> &nbsp; Closing: ₹${fmt(c)}`;
}
upd();

document.getElementById('f').addEventListener('submit',async e=>{
  e.preventDefault();
  const data=Object.fromEntries(new FormData(e.target).entries());
  document.getElementById('sb').disabled=true;
  document.getElementById('sw').style.display='block';
  document.getElementById('results').style.display='none';
  document.getElementById('eb').style.display='none';
  try{
    const r=await fetch('/predict',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const j=await r.json();
    if(!r.ok||j.error)throw new Error(j.error||'Prediction failed');
    render(j);
  }catch(err){
    document.getElementById('eb').textContent='❌ '+err.message;
    document.getElementById('eb').style.display='block';
  }finally{
    document.getElementById('sb').disabled=false;
    document.getElementById('sw').style.display='none';
  }
});

function render(res){
  const pl=res.profit_loss,al=res.alerts,acc=res.model_accuracy||{};
  document.getElementById('sm').innerHTML=[
    {v:'₹'+fmt(pl.quarterly_total),l:'Quarter Net '+((pl.profit_trend||'').toUpperCase()),
     c:pl.quarterly_total>=0?'profit':'loss'},
    {v:(pl.quarterly_percentage>=0?'+':'')+pl.quarterly_percentage.toFixed(1)+'%',
     l:'Quarterly P&L %',c:pl.quarterly_percentage>=0?'profit':'loss'},
    {v:acc.mape!==undefined&&acc.mape>0?acc.mape+'%':'N/A',
     l:'Model MAPE ['+(acc.rating||'N/A')+']',
     c:acc.mape<10?'profit':acc.mape<15?'neutral':'loss'}
  ].map(m=>`<div class="metric"><div class="v ${m.c}">${m.v}</div><div class="l">${m.l}</div></div>`).join('');

  let mh='';
  for(let i=1;i<=3;i++){
    const m=pl[`month_${i}`];if(!m)continue;
    const c=m.status==='profit'?'profit':m.status==='loss'?'loss':'neutral';
    const s=m.net_amount>=0?'+':'';
    mh+=`<div class="mc"><h4>Month ${i}</h4>
      <div class="amt ${c}">${s}₹${fmt(m.net_amount)}</div>
      <div class="pct ${c}">${s}${m.percentage.toFixed(1)}%</div>
      <div style="font-size:.72rem;color:#64748b;margin-top:3px">${m.status.toUpperCase()}</div></div>`;
  }
  document.getElementById('mg').innerHTML=mh;

  const sev=al.shortage_severity||'none';
  const sl_map={none:'✅ No shortage risk',low:'🟡 LOW',medium:'🟠 MEDIUM',high:'🔴 HIGH',critical:'🆘 CRITICAL'};
  document.getElementById('ab').innerHTML=
    `<div class="al al-${sev}"><strong>${sl_map[sev]||sev}</strong><br>
    ${al.days_until_shortage?`Days until shortage: <b>${al.days_until_shortage}</b><br>`:''}
    ${al.shortage_dates&&al.shortage_dates.length?`At-risk dates: ${al.shortage_dates.slice(0,3).join(', ')}<br>`:''}
    ${al.loss_months&&al.loss_months.length?`Loss months: <b>${al.loss_months.join(', ')}</b><br>`:''}
    <br><strong>Action:</strong> ${al.recommended_action}</div>`;

  const dr=res.shap_drivers||[];
  const mx=Math.max(...dr.map(d=>Math.abs(d.shap_value)),0.0001);
  document.getElementById('dl').innerHTML=dr.map(d=>{
    const w=Math.round(Math.abs(d.shap_value)/mx*110);
    const col=d.direction==='positive'?'#4ade80':'#f87171';
    return`<li class="di"><span>${d.feature}</span>
      <div style="display:flex;align-items:center;gap:8px">
        <div class="bar" style="width:${w}px;background:${col}"></div>
        <span style="color:${col};min-width:56px;text-align:right">${d.shap_value>0?'+':''}${d.shap_value.toFixed(4)}</span>
      </div></li>`;
  }).join('');

  document.getElementById('results').style.display='block';
  document.getElementById('results').scrollIntoView({behavior:'smooth'});
}
</script>
</body>
</html>"""

# ─────────────────────────────────────────────────────────────────────────────
# 6.  ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    missing = [f for f in REQUIRED_FILES if not os.path.exists(f)]
    return render_template_string(
        HTML,
        artifacts_ok  = ARTIFACTS_LOADED,
        missing_files = ', '.join(missing) if missing else '',
        load_error    = LOAD_ERROR,
        range         = range
    )


@app.route('/predict', methods=['POST'])
def predict():
    if not ARTIFACTS_LOADED:
        ok = try_load_artifacts()
        if not ok:
            return jsonify({'error': LOAD_ERROR or
                'Model files not found. Run Colab notebook and copy .pkl/.pt files here.'}), 503
    try:
        payload = request.get_json(force=True)
        def fv(k, d=0.0): return float(payload.get(k, d) or d)
        def iv(k, d=0):   return int(float(payload.get(k, d) or d))

        if fv('opening_balance') <= 0:
            return jsonify({'error': 'Opening balance must be > 0'}), 400
        if fv('daily_inflow') < 0 or fv('daily_outflow') < 0:
            return jsonify({'error': 'Inflow and outflow cannot be negative'}), 400

        bp = {
            'salary_day'       : iv('salary_day', 25),
            'avg_payment_delay': fv('avg_payment_delay', 15),
            'monthly_payroll'  : fv('monthly_payroll'),
            'monthly_rent'     : fv('monthly_rent'),
            'monthly_emi'      : fv('monthly_emi'),
            'monthly_other'    : fv('monthly_other'),
            'monthly_revenue'  : fv('monthly_revenue', 500000),
            'monthly_expenses' : fv('monthly_expenses', 350000),
            'credit_limit'     : fv('credit_limit')
        }
        data = {
            'opening_balance'    : fv('opening_balance'),
            'daily_inflow'       : fv('daily_inflow'),
            'daily_outflow'      : fv('daily_outflow'),
            'invoices_due'       : fv('invoices_due'),
            'salary_paid'        : fv('salary_paid'),
            'rolling_avg_30d'    : fv('rolling_avg_30d'),
            'lag_7'              : fv('lag_7'),
            'lag_30'             : fv('lag_30'),
            'receivable_next_30d': fv('receivable_next_30d')
        }
        horizon = iv('forecast_horizon', 90)

        fvec                  = build_feature_vector(data, bp)
        base_p, opt_p, pess_p = run_forecast(fvec, data['opening_balance'], horizon)
        pl_res                = calc_pl(base_p, bp, horizon)
        alerts                = calc_alerts(base_p, pess_p, pl_res, bp, horizon)
        shap_drivers          = get_shap_drivers(fvec)

        return jsonify({
            'prediction_date' : str(date.today()),
            'model_version'   : 'v1.0-lgbm-lstm-ensemble',
            'forecast_horizon': horizon,
            'cash_forecast'   : {
                'month_1_net': round(sum(base_p[:30]), 2),
                'month_2_net': round(sum(base_p[30:60]), 2) if horizon>=60 else None,
                'month_3_net': round(sum(base_p[60:90]), 2) if horizon>=90 else None,
                'daily_base' : [round(v,2) for v in base_p],
                'daily_opt'  : [round(v,2) for v in opt_p],
                'daily_pess' : [round(v,2) for v in pess_p]
            },
            'profit_loss'     : pl_res,
            'alerts'          : alerts,
            'model_accuracy'  : {
                'mape'           : 0.0,
                'rating'         : 'Run Colab Cell 14 for test accuracy',
                'directional_acc': 0.0
            },
            'shap_drivers'    : shap_drivers
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    missing = [f for f in REQUIRED_FILES if not os.path.exists(f)]
    return jsonify({
        'status'          : 'ok' if ARTIFACTS_LOADED else 'waiting_for_models',
        'artifacts_loaded': ARTIFACTS_LOADED,
        'missing_files'   : missing,
        'load_error'      : LOAD_ERROR
    })


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('\n╔══════════════════════════════════════════════════╗')
    print('║   AI Cash Flow Predictor                        ║')
    print('╚══════════════════════════════════════════════════╝')
    missing = [f for f in REQUIRED_FILES if not os.path.exists(f)]
    if missing:
        print(f'\n⚠  Model files missing: {missing}')
        print('   App will start. Add .pkl/.pt files then click Predict.')
    else:
        print('\n   Model files found — will load on first prediction.')
    print('   Open  : http://localhost:5001')
    print('   Health: http://localhost:5001/health\n')
    app.run(debug=False, host='0.0.0.0', port=5001)
