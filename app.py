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
# 3. Optimal Feed Time & Rinse Velocity Search Engine
# ==========================================
T_MIN, T_MAX = ranges['p2_t_feed']
U_MIN, U_MAX = ranges['p2_u_rinse']

T_GRID = np.linspace(T_MIN, T_MAX, 201)
U_GRID = np.linspace(U_MIN, U_MAX, 51)
_TT, _UU = np.meshgrid(T_GRID, U_GRID, indexing='ij')
CAND_T, CAND_U = _TT.ravel(), _UU.ravel()
N_CAND = len(CAND_T)

T_N = (CAND_T - CAND_T.min()) / (CAND_T.max() - CAND_T.min() + 1e-12)
U_N = (CAND_U - CAND_U.min()) / (CAND_U.max() - CAND_U.min() + 1e-12)

def optimize_operation(state_dict, h2_spec=95.0, co2_spec=90.0, w_u=0.2, margin=0.0):
    Xc = np.empty((N_CAND, 12), dtype=float)
    # Steady-state mapping (Phase 1 = Phase 2)
    for offset in (0, 6):
        Xc[:, offset + 0] = state_dict['y_H2']
        Xc[:, offset + 1] = state_dict['y_CO']
        Xc[:, offset + 2] = state_dict['y_CO2']
        Xc[:, offset + 3] = state_dict['y_CH4']
        Xc[:, offset + 4] = CAND_T
        Xc[:, offset + 5] = CAND_U

    Y = surrogate.predict_array(Xc, check=False)

    # Check both H2 (>= 95%) and CO2 (>= 90%) purity targets
    feas = (Y[:, 0] >= (h2_spec + margin)) & (Y[:, 1] >= co2_spec)

    if feas.any():
        score = np.where(feas, T_N - w_u * U_N, -np.inf)
        k2 = int(np.argmax(score))
        return {
            't_feed': float(CAND_T[k2]),
            'u_rinse': float(CAND_U[k2]),
            'h2_pred': float(Y[k2, 0]),
            'co2_pred': float(Y[k2, 1])
        }
    else:
        # Fallback: maximize combined purity if strict targets are unreachable
        k2 = int(np.argmax(Y[:, 0] + Y[:, 1]))
        return {
            't_feed': float(CAND_T[k2]),
            'u_rinse': float(CAND_U[k2]),
            'h2_pred': float(Y[k2, 0]),
            'co2_pred': float(Y[k2, 1]),
            'infeasible': True
        }

# ==========================================
# 4. Sidebar - Operating Parameters (Single State)
# ==========================================
st.sidebar.header("⚙️ Operating Parameters")

PRESETS = {
    "Disturbance Demo (Both Off-Spec)": {
        "y_H2": 0.3550, "y_CO": 0.0320, "y_CO2": 0.1300, "y_CH4": 0.0120,
        "u_rinse": 0.1150, "t_feed": 310.0
    },
    "Normal Base Condition": {
        "y_H2": 0.3405, "y_CO": 0.0378, "y_CO2": 0.1514, "y_CH4": 0.0108,
        "u_rinse": 0.1600, "t_feed": 310.0
    },
    "High-CO₂ & Low-Rinse Shift": {
        "y_H2": 0.3450, "y_CO": 0.0450, "y_CO2": 0.1550, "y_CH4": 0.0120,
        "u_rinse": 0.1050, "t_feed": 340.0
    }
}

def apply_preset(preset_name):
    for k, v in PRESETS[preset_name].items():
        lo, hi = ranges[f"p2_{k}"]
        st.session_state[k] = float(np.clip(v, lo, hi))

if "y_H2" not in st.session_state:
    apply_preset("Disturbance Demo (Both Off-Spec)")

st.sidebar.caption("📌 **Select Feed Composition Preset**")
for name in PRESETS.keys():
    if st.sidebar.button(f"🔹 {name}", key=f"btn_{name}", use_container_width=True):
        apply_preset(name)
        st.rerun()

st.sidebar.markdown("---")

st.sidebar.subheader("1. Feed Gas Composition (Mole Fraction)")
y_H2 = st.sidebar.number_input("y_H₂", min_value=float(ranges['p2_y_H2'][0]), max_value=float(ranges['p2_y_H2'][1]), step=0.005, format="%.4f", key="y_H2")
y_CO = st.sidebar.number_input("y_CO", min_value=float(ranges['p2_y_CO'][0]), max_value=float(ranges['p2_y_CO'][1]), step=0.002, format="%.4f", key="y_CO")
y_CO2 = st.sidebar.number_input("y_CO₂", min_value=float(ranges['p2_y_CO2'][0]), max_value=float(ranges['p2_y_CO2'][1]), step=0.005, format="%.4f", key="y_CO2")
y_CH4 = st.sidebar.number_input("y_CH₄", min_value=float(ranges['p2_y_CH4'][0]), max_value=float(ranges['p2_y_CH4'][1]), step=0.001, format="%.4f", key="y_CH4")

y_H2O = 1.0 - (y_H2 + y_CO + y_CO2 + y_CH4)
if y_H2O < 0:
    st.sidebar.error(f"⚠️ Sum > 1.0 (y_H₂O = {y_H2O:.4f})")
else:
    st.sidebar.info(f"Auto-calculated y_H₂O = **{y_H2O:.4f}**")

st.sidebar.subheader("2. Operating Conditions")
u_rinse = st.sidebar.number_input(
    "Rinse Velocity (m/s)",
    min_value=float(ranges['p2_u_rinse'][0]),
    max_value=float(ranges['p2_u_rinse'][1]),
    step=0.0050,
    format="%.4f",
    key="u_rinse"
)
t_feed = st.sidebar.number_input(
    "Feed Step Time (s)",
    min_value=float(ranges['p2_t_feed'][0]),
    max_value=float(ranges['p2_t_feed'][1]),
    step=1.0,
    format="%.2f",
    key="t_feed"
)

current_state = {
    "y_H2": y_H2, "y_CO": y_CO, "y_CO2": y_CO2, "y_CH4": y_CH4,
    "y_H2O": y_H2O, "u_rinse": u_rinse, "t_feed": t_feed
}

# ==========================================
# 5. Real-time Inference & Main Dashboard UI
# ==========================================
t_inf0 = time.perf_counter()
preds = surrogate.predict_steady(current_state, check=False)
inf_ms = (time.perf_counter() - t_inf0) * 1000.0

pred_h2_purity = float(preds[surrogate.targets[0]])
pred_co2_purity = float(preds[surrogate.targets[1]])

st.title("⚡ SEWGS Purity Prediction & Control System")
st.caption("AI Surrogate Model for Real-Time H₂ & CO₂ Purity Prediction and Disturbance-Responsive Optimal Control")
st.divider()

# Extrapolation warning check
x_check = [current_state[k] for k in ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']] * 2
warn_msgs = surrogate._check(np.atleast_2d(x_check))
if warn_msgs:
    st.warning("⚠️ Out-of-Range Input Warning (Extrapolation): " + " | ".join(warn_msgs))

# Layout Ratio: Left Summary Table (1.1) / Right H2 Purity (1.0) / Right CO2 Purity (1.0)
col_table, col_h2, col_co2 = st.columns([1.1, 1.0, 1.0], gap="medium")

with col_table:
    st.subheader("📋 Operating Conditions")

    comp_str = f"H₂: {y_H2:.3f}, CO: {y_CO:.3f}, H₂O: {y_H2O:.3f}, CO₂: {y_CO2:.3f}, CH₄: {y_CH4:.3f}"

    df_summary = pd.DataFrame({
        "Parameter": [
            "Feed Composition",
            "Feed Step Time",
            "Rinse Velocity",
            "Inference Time"
        ],
        "Value": [
            comp_str,
            f"{t_feed:.2f} s",
            f"{u_rinse:.4f} m/s",
            f"{inf_ms:.3f} ms"
        ]
    })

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
    st.subheader("🎯 Predicted H₂ Purity")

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
    st.subheader("🌱 Predicted CO₂ Purity")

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
# 6. Optimal Feed Time & Rinse Velocity Recommendation
# ==========================================
st.subheader("🛠️ Disturbance-Responsive Optimal Operating Conditions (t_feed & u_rinse)")
st.caption("Searches optimal feed step time and rinse velocity to maximize productivity while maintaining ≥ 95.0% H₂ and ≥ 90.0% CO₂ purity.")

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
    btn_click = st.button("🚀 Auto-Search Optimal Conditions", type="primary", use_container_width=True)

if btn_click:
    with st.spinner(f"Evaluating {N_CAND:,} candidate operating points..."):
        t_start = time.perf_counter()
        tier2 = optimize_operation(current_state, h2_spec=95.0, co2_spec=90.0)
        t_elapsed = (time.perf_counter() - t_start) * 1000.0

    st.success(f"⚡ Search Completed! (Elapsed Time: **{t_elapsed:.1f} ms**)")

    with st.expander("📌 **Recommended Operating Conditions (Click to Expand/Collapse)**", expanded=True):
        if tier2 and 'infeasible' not in tier2:
            dt_from_current = tier2['t_feed'] - t_feed
            gain_pct_current = (dt_from_current / t_feed * 100.0) if t_feed > 0 else 0.0
            du_from_current = tier2['u_rinse'] - u_rinse

            st.markdown("##### 🔸 **Productivity-Maximized Optimal Control Mode**")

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
                f"🎯 **Control Summary**: Adjusting feed time from **{t_feed:.0f} s $\\rightarrow$ {tier2['t_feed']:.0f} s** "
                f"and rinse velocity from **{u_rinse:.4f} m/s $\\rightarrow$ {tier2['u_rinse']:.4f} m/s** "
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
