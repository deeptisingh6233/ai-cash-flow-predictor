import streamlit as st
import os
import numpy as np
import pandas as pd
import joblib
from datetime import date, timedelta
import torch
import torch.nn as nn
import altair as alt

# ─────────────────────────────────────────────────────────────────────────────
# 1. PAGE CONFIG & STYLING
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Cash Flow Predictor",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Dark Theme Vibes via Sidebar
st.markdown("""
<style>
    .main { background-color: #0f172a; color: #e2e8f0; }
    .stMetric { background-color: #1e293b; padding: 15px; border-radius: 10px; border: 1px solid #334155; }
    .stButton>button { width: 100%; background: linear-gradient(135deg, #2563eb, #1d4ed8); color: white; border: none; }
    div[data-testid="stExpander"] { background-color: #1e293b; border: 1px solid #334155; }
</style>
""", unsafe_allow_html=True)

# Env stability
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'

# ─────────────────────────────────────────────────────────────────────────────
# 2. MODEL CORE
# ─────────────────────────────────────────────────────────────────────────────
class CashFlowLSTM(nn.Module):
    def __init__(self, input_size, hidden=48, layers=2, drop=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers, batch_first=True, dropout=drop)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 24), nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(24, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

@st.cache_resource
def load_engine():
    required = [
        'model_base.pkl', 'model_opt.pkl', 'model_pess.pkl',
        'cashflow_scalers.pkl', 'last_known_balance.pkl',
        'lstm_best.pt', 'lstm_config.pkl'
    ]
    missing = [f for f in required if not os.path.exists(f)]
    if missing:
        return None, f"Missing: {', '.join(missing)}"
    
    try:
        engine = {
            'model_base': joblib.load('model_base.pkl'),
            'model_opt': joblib.load('model_opt.pkl'),
            'model_pess': joblib.load('model_pess.pkl'),
            'scalers': joblib.load('cashflow_scalers.pkl'),
            'last_known_balance': float(joblib.load('last_known_balance.pkl')),
            'lstm_config': joblib.load('lstm_config.pkl')
        }
        input_size = engine['lstm_config'].get('input_size', 16)
        model = CashFlowLSTM(input_size)
        model.load_state_dict(torch.load('lstm_best.pt', map_location='cpu', weights_only=True))
        model.eval()
        engine['lstm_model'] = model
        return engine, None
    except Exception as e:
        return None, str(e)

# ─────────────────────────────────────────────────────────────────────────────
# 3. LOGIC UTILS
# ─────────────────────────────────────────────────────────────────────────────
def signed_log(x):
    return float(np.sign(x) * np.log1p(np.abs(x)))

def inv_trans(sv, sc):
    u = sc.inverse_transform([[sv]])[0][0]
    return float(np.sign(u) * np.expm1(np.abs(u)))

def build_vector(data, bp, engine):
    net = data['daily_inflow'] - data['daily_outflow']
    today = date.today()
    raw = {
        'opening_balance': data['opening_balance'],
        'daily_inflow': data['daily_inflow'],
        'daily_outflow': data['daily_outflow'],
        'invoices_due': data.get('invoices_due', 0),
        'salary_paid': data.get('salary_paid', 0),
        'net_cash_movement': net,
        'rolling_avg_30d': data.get('rolling_avg_30d', net),
        'lag_7': data.get('lag_7', net),
        'lag_30': data.get('lag_30', net),
        'days_to_next_salary': (bp['salary_day'] - today.day) % 31,
        'avg_payment_delay': bp['avg_payment_delay'],
        'receivable_next_30d': data.get('receivable_next_30d', 0)
    }
    feats = [
        'opening_balance', 'daily_inflow', 'daily_outflow', 'invoices_due',
        'salary_paid', 'net_cash_movement', 'rolling_avg_30d',
        'lag_7', 'lag_30', 'days_to_next_salary', 'avg_payment_delay',
        'receivable_next_30d'
    ]
    row = []
    for col in feats:
        sl = signed_log(raw[col])
        sc = engine['scalers'].get(col)
        scaled = float(sc.transform([[sl]])[0][0]) if sc else sl
        row.append(scaled)
    # Binary/Categorical
    row += [today.month, 0, 1 if today.day >= 28 else 0, 1 if data.get('salary_paid', 0) > 0 else 0]
    return np.array(row, dtype=np.float32)

def run_forecast(fv, start_bal, horizon, engine):
    seq_len = engine['lstm_config'].get('seq_len', 30)
    window = np.tile(fv, (seq_len, 1))
    run_bal = start_bal
    base, opt, pess = [], [], []
    
    for _ in range(horizon):
        row = window[-1:].reshape(1, -1)
        l_b = float(engine['model_base'].predict(row)[0])
        l_o = float(engine['model_opt'].predict(row)[0])
        l_p = float(engine['model_pess'].predict(row)[0])
        
        with torch.no_grad():
            seq_t = torch.FloatTensor(window).unsqueeze(0)
            lstm_v = float(engine['lstm_model'](seq_t).item())
        
        ens_b = l_b*0.6 + lstm_v*0.4
        ens_o = l_o*0.6 + lstm_v*0.4*1.08
        ens_p = l_p*0.6 + lstm_v*0.4*0.92
        
        sc_t = engine['scalers'].get('net_cash_movement')
        ab = inv_trans(ens_b, sc_t) if sc_t else ens_b
        ao = inv_trans(ens_o, sc_t) if sc_t else ens_o
        ap = inv_trans(ens_p, sc_t) if sc_t else ens_p
        
        base.append(ab); opt.append(ao); pess.append(ap)
        run_bal += ab
        
        # Autoregressive update
        next_fv = window[-1].copy()
        try:
            sc_ob = engine['scalers'].get('opening_balance')
            if sc_ob:
                next_fv[0] = float(sc_ob.transform([[signed_log(run_bal)]])[0][0])
            sc_net = engine['scalers'].get('net_cash_movement')
            if sc_net:
                next_fv[5] = float(sc_net.transform([[signed_log(ab)]])[0][0])
        except: pass
        window = np.vstack([window[1:], next_fv])
        
    return base, opt, pess

# ─────────────────────────────────────────────────────────────────────────────
# 4. APP UI
# ─────────────────────────────────────────────────────────────────────────────
st.title("💰 AI Cash Flow Predictor")
st.markdown("90-Day Forecast · Profit/Loss Insights · Shortage Alerts")

engine, err = load_engine()
if err:
    st.error(f"Engine Load failed: {err}")
    st.stop()

# Sidebar - Business Profile
with st.sidebar:
    st.header("📋 Business Profile")
    biz_type = st.selectbox("Business Type", ["Manufacturing", "Retail", "Services", "E-commerce", "Healthcare", "Other"], index=2)
    horizon = st.selectbox("Forecast Horizon", [30, 60, 90], index=2)
    
    st.divider()
    m_revenue = st.number_input("Monthly Revenue (₹)", min_value=0, value=500000)
    m_expenses = st.number_input("Monthly Expenses (₹)", min_value=0, value=350000)
    m_payroll = st.number_input("Monthly Payroll (₹)", min_value=0, value=120000)
    m_rent = st.number_input("Monthly Rent (₹)", min_value=0, value=30000)
    m_emi = st.number_input("Monthly EMI (₹)", min_value=0, value=15000)
    m_other = st.number_input("Other Fixed Costs (₹)", min_value=0, value=10000)
    
    st.divider()
    sal_day = st.slider("Salary Day", 1, 31, 25)
    pay_delay = st.number_input("Avg Payment Delay (days)", 0, 365, 15)

# Main Form
col1, col2 = st.columns(2)
with col1:
    st.subheader("📅 Current Balances")
    op_bal = st.number_input("Opening Bank Balance (₹)", min_value=0, value=int(engine['last_known_balance']))
    d_inflow = st.number_input("Total Inflow Today (₹)", min_value=0, value=25000)
    d_outflow = st.number_input("Total Outflow Today (₹)", min_value=0, value=18000)

with col2:
    st.subheader("📊 Supplementary Data")
    inv_due = st.number_input("Invoices Due Today (₹)", min_value=0, value=0)
    sal_paid = st.number_input("Salary Paid Today (₹)", min_value=0, value=0)
    roll_avg = st.number_input("Rolling 30-day Avg Net (₹)", value=0)

if st.button("🚀 Generate Cash Flow Forecast"):
    with st.spinner("Running ensemble models..."):
        # Gather data
        bp = {
            'salary_day': sal_day, 'avg_payment_delay': pay_delay,
            'monthly_payroll': m_payroll, 'monthly_rent': m_rent,
            'monthly_emi': m_emi, 'monthly_other': m_other,
            'monthly_revenue': m_revenue, 'monthly_expenses': m_expenses
        }
        data = {
            'opening_balance': op_bal, 'daily_inflow': d_inflow, 'daily_outflow': d_outflow,
            'invoices_due': inv_due, 'salary_paid': sal_paid, 'rolling_avg_30d': roll_avg
        }
        
        # Build & Run
        fvec = build_vector(data, bp, engine)
        base, opt, pess = run_forecast(fvec, op_bal, horizon, engine)
        
        # Post-Process (Profit/Loss)
        mf = m_payroll + m_rent + m_emi + m_other
        
        # Results metrics
        st.divider()
        m1, m2, m3 = st.columns(3)
        
        def calc_m_res(sl, b_rev, b_exp, fix):
            inf = sum(max(0, v) for v in sl) + b_rev
            out = sum(abs(min(0, v)) for v in sl) + b_exp + fix
            net = inf - out
            pct = (net / inf * 100) if inf > 0 else -100
            return net, pct

        nets, pcts = [], []
        for i in range(3):
            sub = base[i*30:(i+1)*30]
            if not sub: continue
            net, pct = calc_m_res(sub, m_revenue, m_expenses, mf)
            nets.append(net); pcts.append(pct)
            
        m1.metric("Month 1 Net", f"₹{nets[0]:,.0f}", f"{pcts[0]:.1f}%")
        if len(nets)>1: m2.metric("Month 2 Net", f"₹{nets[1]:,.0f}", f"{pcts[1]:.1f}%")
        if len(nets)>2: m3.metric("Month 3 Net", f"₹{nets[2]:,.0f}", f"{pcts[2]:.1f}%")

        # Visualization
        st.subheader("📈 Projected Balance (90 Days)")
        df_chart = pd.DataFrame({
            'Day': range(1, horizon + 1),
            'Base': np.cumsum(base) + op_bal,
            'Optimistic': np.cumsum(opt) + op_bal,
            'Pessimistic': np.cumsum(pess) + op_bal
        })
        
        # Altair setup
        chart = alt.Chart(df_chart.melt('Day', var_name='Scenario', value_name='Balance')).mark_line().encode(
            x='Day',
            y=alt.Y('Balance', scale=alt.Scale(zero=False)),
            color='Scenario'
        ).interactive()
        st.altair_chart(chart, use_container_width=True)

        # Alerts
        st.subheader("🚨 Risk Assessment")
        thr = mf * 0.5
        run_b = op_bal
        bal_pess = []
        for v in pess:
            run_b += v
            bal_pess.append(run_b)
        
        shorts = [i+1 for i, b in enumerate(bal_pess) if b < thr]
        if shorts:
            st.warning(f"CRITICAL: Potential cash shortage detected on Day {shorts[0]} (Pessimistic scenario).")
            st.info("💡 Recommendation: Review expense categories or trigger credit line.")
        else:
            st.success("✅ Healthy cash position projected across all scenarios.")

st.markdown("---")
st.caption("AI Model Version: v1.0-lgbm-lstm-ensemble | Local Host Deployment Ready 🚀")
