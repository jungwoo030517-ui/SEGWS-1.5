import time
import numpy as np
import pandas as pd
import streamlit as st
from SURROGATE import SEWGSSurrogate

# ==========================================
# 1. Page Configuration
# ==========================================
st.set_page_config(
    page_title="SEWGS Purity Prediction & Control",
    page_icon="⚡",
    layout="wide"
)

# ==========================================
# 2. Load Surrogate Model (SURROGATE.py)
# ==========================================
@st.cache_resource
def load_model_assets():
    return SEWGSSurrogate(backend='numpy')

try:
    surrogate = load_model_assets()
    ranges = surrogate.input_ranges()
except Exception as e:
    st.error(f"⚠️ Failed to load SURROGATE model assets: {e}")
    st.stop()

# ==========================================
# 3. Session State Initialization (Isolated p1 & p2)
# ==========================================
PRESETS = {
    "Disturbance Demo (Both Off-Spec)": {
        "p1": {"y_H2": 0.3405, "y_CO": 0.0378, "y_CO2": 0.1514, "y_CH4": 0.0108, "u_rinse": 0.1600, "t_feed": 310.0},
        "p2": {"y_H2": 0.3550, "y_CO": 0.0320, "y_CO2": 0.1300, "y_CH4": 0.0120, "u_rinse": 0.1150, "t_feed": 310.0}
    },
    "Normal Base Condition": {
        "p1": {"y_H2": 0.3405, "y_CO": 0.0378, "y_CO2": 0.1514, "y_CH4": 0.0108, "u_rinse": 0.1600, "t_feed": 310.0},
        "p2": {"y_H2": 0.3405, "y_CO": 0.0378, "y_CO2": 0.1514, "y_CH4": 0.0108, "u_rinse": 0.1600, "t_feed": 310.0}
    },
    "High-CO₂ & Low-Rinse Shift": {
        "p1": {"y_H2": 0.3500, "y_CO": 0.0350, "y_CO2": 0.1400, "y_CH4": 0.0110, "u_rinse": 0.1600, "t_feed": 300.0},
        "p2": {"y_H2": 0.3450, "y_CO": 0.0450, "y_CO2": 0.1550, "y_CH4": 0.0120, "u_rinse": 0.1050, "t_feed": 340.0}
    }
}

def apply_preset(preset_name):
    data = PRESETS[preset_name]
    for phase in ("p1", "p2"):
        for k, v in data[phase].items():
            lo, hi = ranges[f"{phase}_{k}"]
            st.session_state[f"{phase}_{k}"] = float(np.clip(v, lo, hi))

if "p1_y_H2" not in st.session_state or "p2_y_H2" not in st.session_state:
    apply_preset("Disturbance Demo (Both Off-Spec)")

# ==========================================
# 4. Optimal Operating Condition Search Engine
# ==========================================
def optimize_for_phase(active_phase, p1_dict, p2_dict, h2_spec=95.0, co2_spec=90.0, w_u=0.2, margin=0.0):
    t_min, t_max = ranges[f"{active_phase}_t_feed"]
    u_min, u_max = ranges[f"{active_phase}_u_rinse"]

    t_grid = np.linspace(t_min, t_max, 201)
    u_grid = np.linspace(u_min, u_max, 51)
    tt, uu = np.meshgrid(t_grid, u_grid, indexing='ij')
    cand_t, cand_u = tt.ravel(), uu.ravel()
    n_cand = len(cand_t)

    t_n = (cand_t - cand_t.min()) / (cand_t.max() - cand_t.min() + 1e-12)
    u_n = (cand_u - cand_u.min()) / (cand_u.max() - cand_u.min() + 1e-12)

    Xc = np.empty((n_cand, 12), dtype=float)

    if active_phase == "p1":
        # Phase 1 dashboard: steady-state optimization for Phase 1
        for offset in (0, 6):
            Xc[:, offset + 0] = p1_dict['y_H2']
            Xc[:, offset + 1] = p1_dict['y_CO']
            Xc[:, offset + 2] = p1_dict['y_CO2']
            Xc[:, offset + 3] = p1_dict['y_CH4']
            Xc[:, offset + 4] = cand_t
            Xc[:, offset + 5] = cand_u
    else:
        # Phase 2 dashboard: optimize Phase 2 given Phase 1 history
        Xc[:, 0] = p1_dict['y_H2']
        Xc[:, 1] = p1_dict['y_CO']
        Xc[:, 2] = p1_dict['y_CO2']
        Xc[:, 3] = p1_dict['y_CH4']
        Xc[:, 4] = p1_dict['t_feed']
        Xc[:, 5] = p1_dict['u_rinse']

        Xc[:, 6] = p2_dict['y_H2']
        Xc[:, 7] = p2_dict['y_CO']
        Xc[:, 8] = p2_dict['y_CO2']
        Xc[:, 9] = p2_dict['y_CH4']
        Xc[:, 10] = cand_t
        Xc[:, 11] = cand_u

    Y = surrogate.predict_array(Xc, check=False)
    feas = (Y[:, 0] >= (h2_spec + margin)) & (Y[:, 1] >= co2_spec)

    if feas.any():
        score = np.where(feas, t_n - w_u * u_n, -np.inf)
        k2 = int(np.argmax(score))
        return {
            't_feed': float(cand_t[k2]),
            'u_rinse': float(cand_u[k2]),
            'h2_pred': float(Y[k2, 0]),
            'co2_pred': float(Y[k2, 1])
        }
    else:
        k2 = int(np.argmax(Y[:, 0] + Y[:, 1]))
        return {
            't_feed': float(cand_t[k2]),
            'u_rinse': float(cand_u[k2]),
            'h2_pred': float(Y[k2, 0]),
            'co2_pred': float(Y[k2, 1]),
            'infeasible': True
        }

# ==========================================
# 5. Sidebar - Phase Switcher & Inputs
# ==========================================
st.sidebar.header("🎛️ Dashboard View Mode")
view_choice = st.sidebar.radio(
    "Select Active Phase Dashboard",
    options=["Phase 1 (Baseline / Previous)", "Phase 2 (Current / Disturbed)"],
    index=1
)
active_phase = "p1" if view_choice.startswith("Phase 1") else "p2"
phase_label = "Phase 1" if active_phase == "p1" else "Phase 2"

st.sidebar.markdown("---")
st.sidebar.caption("📌 **Load Scenario Preset (Sets Both Phases)**")
for name in PRESETS.keys():
    if st.sidebar.button(f"🔹 {name}", key=f"btn_{name}", use_container_width=True):
        apply_preset(name)
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.header(f"⚙️ {phase_label} Parameters")

st.sidebar.subheader("1. Feed Gas Composition (Mole Fraction)")
st.sidebar.number_input("y_H₂", min_value=float(ranges[f'{active_phase}_y_H2'][0]), max_value=float(ranges[f'{active_phase}_y_H2'][1]), step=0.005, format="%.4f", key=f"{active_phase}_y_H2")
st.sidebar.number_input("y_CO", min_value=float(ranges[f'{active_phase}_y_CO'][0]), max_value=float(ranges[f'{active_phase}_y_CO'][1]), step=0.002, format="%.4f", key=f"{active_phase}_y_CO")
st.sidebar.number_input("y_CO₂", min_value=float(ranges[f'{active_phase}_y_CO2'][0]), max_value=float(ranges[f'{active_phase}_y_CO2'][1]), step=0.005, format="%.4f", key=f"{active_phase}_y_CO2")
st.sidebar.number_input("y_CH₄", min_value=float(ranges[f'{active_phase}_y_CH4'][0]), max_value=float(ranges[f'{active_phase}_y_CH4'][1]), step=0.001, format="%.4f", key=f"{active_phase}_y_CH4")

cur_y_H2 = st.session_state[f"{active_phase}_y_H2"]
cur_y_CO = st.session_state[f"{active_phase}_y_CO"]
cur_y_CO2 = st.session_state[f"{active_phase}_y_CO2"]
cur_y_CH4 = st.session_state[f"{active_phase}_y_CH4"]
cur_y_H2O = 1.0 - (cur_y_H2 + cur_y_CO + cur_y_CO2 + cur_y_CH4)

if cur_y_H2O < 0:
    st.sidebar.error(f"⚠️ Sum > 1.0 (y_H₂O = {cur_y_H2O:.4f})")
else:
    st.sidebar.info(f"Auto-calculated y_H₂O = **{cur_y_H2O:.4f}**")

st.sidebar.subheader("2. Operating Conditions")
st.sidebar.number_input(
    "Rinse Velocity (m/s)",
    min_value=float(ranges[f'{active_phase}_u_rinse'][0]),
    max_value=float(ranges[f'{active_phase}_u_rinse'][1]),
    step=0.0050,
    format="%.4f",
    key=f"{active_phase}_u_rinse"
)
st.sidebar.number_input(
    "Feed Step Time (s)",
    min_value=float(ranges[f'{active_phase}_t_feed'][0]),
    max_value=float(ranges[f'{active_phase}_t_feed'][1]),
    step=1.0,
    format="%.2f",
    key=f"{active_phase}_t_feed"
)

def get_phase_dict(prefix):
    yh2 = st.session_state[f"{prefix}_y_H2"]
    yco = st.session_state[f"{prefix}_y_CO"]
    yco2 = st.session_state[f"{prefix}_y_CO2"]
    ych4 = st.session_state[f"{prefix}_y_CH4"]
    return {
        "y_H2": yh2,
        "y_CO": yco,
        "y_CO2": yco2,
        "y_CH4": ych4,
        "y_H2O": 1.0 - (yh2 + yco + yco2 + ych4),
        "u_rinse": st.session_state[f"{prefix}_u_rinse"],
        "t_feed": st.session_state[f"{prefix}_t_feed"]
    }

p1_state = get_phase_dict("p1")
p2_state = get_phase_dict("p2")
active_state = p1_state if active_phase == "p1" else p2_state

# ==========================================
# 6. Real-time Inference & Main Dashboard UI
# ==========================================
t_inf0 = time.perf_counter()
if active_phase == "p1":
    preds = surrogate.predict_steady(p1_state, check=False)
    x_check = [p1_state[k] for k in ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']] * 2
else:
    preds = surrogate.predict(p1_state, p2_state, check=False)
    x_check = [p1_state[k] for k in ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']] + \
              [p2_state[k] for k in ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']]
inf_ms = (time.perf_counter() - t_inf0) * 1000.0

pred_h2_purity = float(preds[surrogate.targets[0]])
pred_co2_purity = float(preds[surrogate.targets[1]])

st.title(f"⚡ SEWGS Purity Prediction & Control — [{phase_label}]")
if active_phase == "p1":
    st.caption("Phase 1 Dashboard: Baseline / Previous Steady-State Purity Prediction & Optimization")
else:
    st.caption("Phase 2 Dashboard: Current Operating Purity Prediction & Optimization (Conditioned on Phase 1 State)")
st.divider()

warn_msgs = surrogate._check(np.atleast_2d(x_check))
if warn_msgs:
    st.warning("⚠️ Out-of-Range Input Warning (Extrapolation): " + " | ".join(warn_msgs))

# Layout Ratio: Left Summary Table (1.1) / Right H2 Purity (1.0) / Right CO2 Purity (1.0)
col_table, col_h2, col_co2 = st.columns([1.1, 1.0, 1.0], gap="medium")

with col_table:
    st.subheader(f"📋 {phase_label} Operating Conditions")

    comp_str = (
        f"H₂: {active_state['y_H2']:.3f}, CO: {active_state['y_CO']:.3f}, "
        f"H₂O: {active_state['y_H2O']:.3f}, CO₂: {active_state['y_CO2']:.3f}, CH₄: {active_state['y_CH4']:.3f}"
    )

    rows_data = [
        ("Active Dashboard", f"{phase_label} ({'Steady-State' if active_phase == 'p1' else 'Transition from P1'})"),
        ("Feed Composition", comp_str),
        ("Feed Step Time", f"{active_state['t_feed']:.2f} s"),
        ("Rinse Velocity", f"{active_state['u_rinse']:.4f} m/s"),
        ("Inference Time", f"{inf_ms:.3f} ms")
    ]
    if active_phase == "p2":
        p1_str = f"H₂: {p1_state['y_H2']:.3f}, CO: {p1_state['y_CO']:.3f}, CO₂: {p1_state['y_CO2']:.3f}, CH₄: {p1_state['y_CH4']:.3f}"
        rows_data.insert(1, ("Phase 1 Reference", p1_str))

    df_summary = pd.DataFrame(rows_data, columns=["Parameter", "Value"])
    st.dataframe(df_summary, use_container_width=True, hide_index=True)

# Custom CSS for bold wide metric numbers
st.markdown("""
    <style>
    div[data-testid="stMetricValue"] {
        font-size: 3.2rem !important;
        font-family: 'Arial', monospace !important;
        font-weight: 900 !important;
        letter-spacing: -1px !important;
        color: #ffffff !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 1.15rem !important;
        font-weight: bold !important;
    }
    </style>
""", unsafe_allow_html=True)

# 1) H2 Purity Card
with col_h2:
    st.subheader(f"🎯 Predicted H₂ Purity ({phase_label})")

    delta_h2 = pred_h2_purity - 95.0
    st.metric(
        label="H₂ Dry Purity",
        value=f"{pred_h2_purity:.2f} %",
        delta=f"{delta_h2:+.2f} % (vs 95.0% Target)"
    )

    if pred_h2_purity >= 95.0:
        st.markdown(
            """
            <div style="background-color: rgba(40, 167, 69, 0.2); border: 1px solid #28a745; border-radius: 8px; padding: 15px; text-align: center; color: #28a745; font-weight: bold; font-size: 1.35rem;">
                ✅ Normal Operation
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div style="background-color: rgba(220, 53, 69, 0.2); border: 1px solid #dc3545; border-radius: 8px; padding: 15px; text-align: center; color: #dc3545; font-weight: bold; font-size: 1.35rem;">
                🚨 Off-Spec Detected
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption("ℹ️ High-Purity Hydrogen Spec: ≥ 95.0%")

# 2) CO2 Purity Card
with col_co2:
    st.subheader(f"🌱 Predicted CO₂ Purity ({phase_label})")

    CO2_SPEC = 90.0
    delta_co2 = pred_co2_purity - CO2_SPEC
    st.metric(
        label="CO₂ Dry Purity",
        value=f"{pred_co2_purity:.2f} %",
        delta=f"{delta_co2:+.2f} % (vs {CO2_SPEC:.1f}% Target)"
    )

    if pred_co2_purity >= CO2_SPEC:
        st.markdown(
            """
            <div style="background-color: rgba(40, 167, 69, 0.2); border: 1px solid #28a745; border-radius: 8px; padding: 15px; text-align: center; color: #28a745; font-weight: bold; font-size: 1.35rem;">
                🍃 Capture Spec Met
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div style="background-color: rgba(255, 193, 7, 0.2); border: 1px solid #ffc107; border-radius: 8px; padding: 15px; text-align: center; color: #ffc107; font-weight: bold; font-size: 1.35rem;">
                ⚠️ Monitor Capture Purity
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption(f"ℹ️ CO₂ Capture/Storage Guideline: ≥ {CO2_SPEC:.1f}%")

st.divider()

# ==========================================
# 7. Optimal Feed Time & Rinse Velocity Recommendation
# ==========================================
st.subheader(f"🛠️ {phase_label} Optimal Operating Conditions (t_feed & u_rinse)")
st.caption(f"Searches optimal feed step time and rinse velocity for {phase_label} to maximize productivity while maintaining ≥ 95.0% H₂ and ≥ 90.0% CO₂ purity.")

st.markdown("""
    <style>
    [data-testid="stMainBlockContainer"] div.stButton > button {
        height: 5rem !important;
        border-radius: 12px !important;
        background-color: #1F77B4 !important;
        border: 1px solid #1D4ED8 !important;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.3) !important;
        transition: all 0.2s ease-in-out !important;
    }
    [data-testid="stMainBlockContainer"] div.stButton > button:hover {
        background-color: #155E75 !important;
        border-color: #38BDF8 !important;
        transform: translateY(-2px) !important;
    }
    [data-testid="stMainBlockContainer"] div.stButton > button p,
    [data-testid="stMainBlockContainer"] div.stButton > button div[data-testid="stMarkdownContainer"] p {
        font-size: 1.5rem !important;
        font-weight: 600 !important;
        color: #FFFFFF !important;
        letter-spacing: -0.5px !important;
    }
    </style>
""", unsafe_allow_html=True)

col_b1, col_b2, col_b3 = st.columns([1.5, 2, 1.5])

with col_b2:
    btn_click = st.button(f"🚀 Auto-Search Optimal ({phase_label})", type="primary", use_container_width=True)

if btn_click:
    with st.spinner("Evaluating 10,251 candidate operating points..."):
        t_start = time.perf_counter()
        tier2 = optimize_for_phase(active_phase, p1_state, p2_state, h2_spec=95.0, co2_spec=90.0)
        t_elapsed = (time.perf_counter() - t_start) * 1000.0

    st.success(f"⚡ Search Completed! (Elapsed Time: **{t_elapsed:.1f} ms**)")

    with st.expander(f"📌 **Recommended {phase_label} Operating Conditions (Click to Expand/Collapse)**", expanded=True):
        cur_t = active_state['t_feed']
        cur_u = active_state['u_rinse']

        if tier2 and 'infeasible' not in tier2:
            dt_from_current = tier2['t_feed'] - cur_t
            gain_pct_current = (dt_from_current / cur_t * 100.0) if cur_t > 0 else 0.0
            du_from_current = tier2['u_rinse'] - cur_u

            st.markdown(f"##### 🔸 **Productivity-Maximized Optimal Control Mode ({phase_label})**")

            res_m1, res_m2 = st.columns(2)

            with res_m1:
                st.metric(
                    label="Recommended Feed Time (t_feed)",
                    value=f"{tier2['t_feed']:.0f} s",
                    delta=f"{dt_from_current:+.0f} s ({gain_pct_current:+.1f}% vs Current)"
                )
            with res_m2:
                st.metric(
                    label="Recommended Rinse Velocity (u_rinse)",
                    value=f"{tier2['u_rinse']:.4f} m/s",
                    delta=f"{du_from_current:+.4f} m/s (vs Current)"
                )

            st.write(f"- **Expected H₂ Purity**: `{tier2['h2_pred']:.2f} %`")
            st.write(f"- **Expected CO₂ Purity**: `{tier2['co2_pred']:.2f} %`")

            st.info(
                f"🎯 **Control Summary ({phase_label})**: Adjusting feed time from **{cur_t:.0f} s $\\rightarrow$ {tier2['t_feed']:.0f} s** "
                f"and rinse velocity from **{cur_u:.4f} m/s $\\rightarrow$ {tier2['u_rinse']:.4f} m/s** "
                f"achieves **{tier2['h2_pred']:.2f}%** H₂ purity and **{tier2['co2_pred']:.2f}%** CO₂ purity."
            )
        else:
            st.warning(
                f"⚠️ Strict targets (≥95% H₂ & ≥90% CO₂) cannot be simultaneously met under this feed composition. "
                f"Best achievable point: **t_feed = {tier2['t_feed']:.0f} s**, **u_rinse = {tier2['u_rinse']:.4f} m/s** "
                f"(H₂: **{tier2['h2_pred']:.2f}%**, CO₂: **{tier2['co2_pred']:.2f}%**)."
            )

st.divider()
st.caption("Created by Daeri-Unjeon Team, University of Ulsan | Model Version: v2 | Web Dashboard built by W.J. JEONG")
