import os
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
# 2. Load Latest Surrogate Model (SURROGATE.py)
# ==========================================
@st.cache_resource
def load_model_assets():
    return SEWGSSurrogate(backend='numpy')

try:
    surrogate = load_model_assets()
    ranges = surrogate.input_ranges()
except Exception as e:
    st.error(f"⚠️ Failed to load SURROGATE model assets (surrogate_meta.json, weights.npz): {e}")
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

def optimize_operation(p1_dict, p2_dict, h2_spec=95.0, co2_spec=90.0, w_u=0.2, margin=0.65):
    Xc = np.empty((N_CAND, 12), dtype=float)
    # Phase 1 (Previous state)
    Xc[:, 0] = p1_dict['y_H2']
    Xc[:, 1] = p1_dict['y_CO']
    Xc[:, 2] = p1_dict['y_CO2']
    Xc[:, 3] = p1_dict['y_CH4']
    Xc[:, 4] = p1_dict['t_feed']
    Xc[:, 5] = p1_dict['u_rinse']
    # Phase 2 (Current feed composition + candidate t_feed, u_rinse)
    Xc[:, 6] = p2_dict['y_H2']
    Xc[:, 7] = p2_dict['y_CO']
    Xc[:, 8] = p2_dict['y_CO2']
    Xc[:, 9] = p2_dict['y_CH4']
    Xc[:, 10] = CAND_T
    Xc[:, 11] = CAND_U

    Y = surrogate.predict_array(Xc, check=False)

    # Feasibility check with safety margin
    feas = Y[:, 0] >= (h2_spec + margin)

    if feas.any():
        # Trade-off scoring: maximize feed time (T_N) while minimizing rinse velocity (U_N)
        score = np.where(feas, T_N - w_u * U_N, -np.inf)
        k2 = int(np.argmax(score))
        tier2 = {
            't_feed': float(CAND_T[k2]),
            'u_rinse': float(CAND_U[k2]),
            'h2_pred': float(Y[k2, 0]),
            'co2_pred': float(Y[k2, 1])
        }
    else:
        k2 = int(np.argmax(Y[:, 0]))
        tier2 = {
            't_feed': float(CAND_T[k2]),
            'u_rinse': float(CAND_U[k2]),
            'h2_pred': float(Y[k2, 0]),
            'co2_pred': float(Y[k2, 1]),
            'infeasible': True
        }

    return tier2

# ==========================================
# 4. Sidebar - Real-time Input Parameters (Phase 1 & Phase 2)
# ==========================================
st.sidebar.header("⚙️ Operating Parameters")

PRESETS = {
    "Base Disturbance Scenario": {
        "p1": {"y_H2": 0.3405, "y_CO": 0.0378, "y_CO2": 0.1514, "y_CH4": 0.0108, "t_feed": 310.0, "u_rinse": 0.1600},
        "p2": {"y_H2": 0.3600, "y_CO": 0.0300, "y_CO2": 0.1200, "y_CH4": 0.0150, "t_feed": 300.0, "u_rinse": 0.1200}
    },
    "High-H₂ Feed Shift": {
        "p1": {"y_H2": 0.3405, "y_CO": 0.0378, "y_CO2": 0.1514, "y_CH4": 0.0108, "t_feed": 310.0, "u_rinse": 0.1600},
        "p2": {"y_H2": 0.4200, "y_CO": 0.0250, "y_CO2": 0.1000, "y_CH4": 0.0100, "t_feed": 300.0, "u_rinse": 0.1500}
    },
    "High-CO₂ Disturbance": {
        "p1": {"y_H2": 0.3500, "y_CO": 0.0400, "y_CO2": 0.1200, "y_CH4": 0.0120, "t_feed": 300.0, "u_rinse": 0.1500},
        "p2": {"y_H2": 0.3200, "y_CO": 0.0600, "y_CO2": 0.1800, "y_CH4": 0.0150, "t_feed": 300.0, "u_rinse": 0.1400}
    }
}

def apply_preset(preset_name):
    data = PRESETS[preset_name]
    for phase in ("p1", "p2"):
        for k, v in data[phase].items():
            lo, hi = ranges[f"{phase}_{k}"]
            st.session_state[f"{phase}_{k}"] = float(np.clip(v, lo, hi))

if "p2_y_H2" not in st.session_state:
    apply_preset("Base Disturbance Scenario")

st.sidebar.caption("📌 **Select Feed Disturbance Preset**")
for name in PRESETS.keys():
    if st.sidebar.button(f"🔹 {name}", key=f"btn_{name}", use_container_width=True):
        apply_preset(name)
        st.rerun()

st.sidebar.markdown("---")

steady_state = st.sidebar.checkbox("Steady-State Mode (Phase 1 = Phase 2)", value=False)

tab_p2, tab_p1 = st.sidebar.tabs(["Phase 2 (Current)", "Phase 1 (Previous)"])

def render_phase_controls(prefix, disabled=False):
    st.caption("1. Feed Gas Composition (Mole Fraction)")
    y_H2 = st.number_input("y_H₂", min_value=0.0, max_value=1.0, step=0.005, format="%.4f", key=f"{prefix}_y_H2", disabled=disabled)
    y_CO = st.number_input("y_CO", min_value=0.0, max_value=1.0, step=0.005, format="%.4f", key=f"{prefix}_y_CO", disabled=disabled)
    y_CO2 = st.number_input("y_CO₂", min_value=0.0, max_value=1.0, step=0.005, format="%.4f", key=f"{prefix}_y_CO2", disabled=disabled)
    y_CH4 = st.number_input("y_CH₄", min_value=0.0, max_value=1.0, step=0.001, format="%.4f", key=f"{prefix}_y_CH4", disabled=disabled)

    y_H2O = 1.0 - (y_H2 + y_CO + y_CO2 + y_CH4)
    if y_H2O < 0:
        st.error(f"⚠️ Sum > 1.0 (y_H₂O = {y_H2O:.4f})")
    else:
        st.info(f"Auto-calculated y_H₂O = **{y_H2O:.4f}**")

    st.caption("2. Operating Conditions")
    u_rinse = st.number_input(
        "Rinse Velocity (m/s)",
        min_value=float(ranges[f"{prefix}_u_rinse"][0]),
        max_value=float(ranges[f"{prefix}_u_rinse"][1]),
        step=0.0050,
        format="%.4f",
        key=f"{prefix}_u_rinse",
        disabled=disabled
    )
    t_feed = st.number_input(
        "Feed Step Time (s)",
        min_value=float(ranges[f"{prefix}_t_feed"][0]),
        max_value=float(ranges[f"{prefix}_t_feed"][1]),
        step=1.0,
        format="%.2f",
        key=f"{prefix}_t_feed",
        disabled=disabled
    )
    return {
        "y_H2": y_H2, "y_CO": y_CO, "y_CO2": y_CO2, "y_CH4": y_CH4,
        "y_H2O": y_H2O, "u_rinse": u_rinse, "t_feed": t_feed
    }

with tab_p2:
    p2_state = render_phase_controls("p2", disabled=False)

with tab_p1:
    if steady_state:
        st.caption("Mirrors Phase 2 conditions in Steady-State Mode.")
    p1_raw = render_phase_controls("p1", disabled=steady_state)

p1_state = p2_state.copy() if steady_state else p1_raw

# ==========================================
# 5. Real-time Inference & Main Dashboard UI
# ==========================================
t_inf0 = time.perf_counter()
preds = surrogate.predict(p1_state, p2_state, check=False)
inf_ms = (time.perf_counter() - t_inf0) * 1000.0

pred_h2_purity = float(preds[surrogate.targets[0]])
pred_co2_purity = float(preds[surrogate.targets[1]])

st.title("⚡ SEWGS Purity Prediction & Control System")
st.caption("AI Surrogate Model for Real-Time H₂ & CO₂ Purity Prediction and Disturbance-Responsive Optimal Control")
st.divider()

# Extrapolation warning check
x_check = [p1_state[k] for k in ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']] + \
          [p2_state[k] for k in ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']]
warn_msgs = surrogate._check(np.atleast_2d(x_check))
if warn_msgs:
    st.warning("⚠️ Out-of-Range Input Warning (Extrapolation): " + " | ".join(warn_msgs))

# Layout Ratio: Left Summary Table (1.1) / Right H2 Purity (1.0) / Right CO2 Purity (1.0)
col_table, col_h2, col_co2 = st.columns([1.1, 1.0, 1.0], gap="medium")

with col_table:
    st.subheader("📋 Operating Conditions")

    p1_comp_str = f"H₂:{p1_state['y_H2']:.3f}, CO:{p1_state['y_CO']:.3f}, H₂O:{p1_state['y_H2O']:.3f}, CO₂:{p1_state['y_CO2']:.3f}, CH₄:{p1_state['y_CH4']:.3f}"
    p2_comp_str = f"H₂:{p2_state['y_H2']:.3f}, CO:{p2_state['y_CO']:.3f}, H₂O:{p2_state['y_H2O']:.3f}, CO₂:{p2_state['y_CO2']:.3f}, CH₄:{p2_state['y_CH4']:.3f}"

    df_summary = pd.DataFrame({
        "Parameter": [
            "Phase 1 Composition",
            "Phase 2 Composition",
            "Current Feed Time",
            "Current Rinse Velocity",
            "Inference Time"
        ],
        "Value": [
            p1_comp_str,
            p2_comp_str,
            f"{p2_state['t_feed']:.2f} s",
            f"{p2_state['u_rinse']:.4f} m/s",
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
st.caption("Searches optimal feed step time and rinse velocity to maximize productivity while maintaining ≥ 95.0% H₂ purity under feed disturbances.")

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
        tier2 = optimize_operation(p1_state, p2_state, h2_spec=95.0)
        t_elapsed = (time.perf_counter() - t_start) * 1000.0

    st.success(f"⚡ Search Completed! (Elapsed Time: **{t_elapsed:.1f} ms**)")

    with st.expander("📌 **Recommended Operating Conditions (Click to Expand/Collapse)**", expanded=True):
        if tier2 and 'infeasible' not in tier2:
            cur_t = p2_state['t_feed']
            cur_u = p2_state['u_rinse']
            dt_from_current = tier2['t_feed'] - cur_t
            gain_pct_current = (dt_from_current / cur_t * 100.0) if cur_t > 0 else 0.0
            du_from_current = tier2['u_rinse'] - cur_u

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
                f"🎯 **Control Summary**: Adjusting feed time from **{cur_t:.0f} s $\\rightarrow$ {tier2['t_feed']:.0f} s** "
                f"and rinse velocity from **{cur_u:.4f} m/s $\\rightarrow$ {tier2['u_rinse']:.4f} m/s** "
                f"maintains **{tier2['h2_pred']:.2f}%** H₂ purity while optimizing process productivity."
            )
        else:
            st.error("🚨 No feasible operating region found meeting the 95.0% H₂ purity constraint.")

st.divider()
st.caption("Created by Daeri-Unjeon Team, University of Ulsan | Model Version: v2 (Phase-Transition Surrogate) | Web Dashboard built by W.J. JEONG")