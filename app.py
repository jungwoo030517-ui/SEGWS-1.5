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
# 3. Session State Initialization (Isolated Normal & Disturbance States)
# ==========================================
DEFAULT_STATES = {
    "p1": {"y_H2": 0.3405, "y_CO": 0.0378, "y_CO2": 0.1514, "y_CH4": 0.0108, "u_rinse": 0.1600, "t_feed": 310.0},
    "p2": {"y_H2": 0.3600, "y_CO": 0.0300, "y_CO2": 0.1200, "y_CH4": 0.0150, "u_rinse": 0.1100, "t_feed": 300.0}
}

if "p1_y_H2" not in st.session_state or "p2_y_H2" not in st.session_state:
    for phase in ("p1", "p2"):
        for k, v in DEFAULT_STATES[phase].items():
            lo, hi = ranges[f"{phase}_{k}"]
            st.session_state[f"{phase}_{k}"] = float(np.clip(v, lo, hi))

# ==========================================
# 4. Optimal Operating Condition Search Engine (Phase-Aware)
# ==========================================
def optimize_for_mode(active_mode, p1_dict, p2_dict, h2_spec=95.0, co2_spec=90.0, w_u=0.6, margin=0.0):
    t_min, t_max = ranges[f"{active_mode}_t_feed"]
    u_min, u_max = ranges[f"{active_mode}_u_rinse"]

    t_grid = np.linspace(t_min, t_max, 201)
    u_grid = np.linspace(u_min, u_max, 61)
    tt, uu = np.meshgrid(t_grid, u_grid, indexing='ij')
    cand_t, cand_u = tt.ravel(), uu.ravel()
    n_cand = len(cand_t)

    t_n = (cand_t - cand_t.min()) / (cand_t.max() - cand_t.min() + 1e-12)
    u_n = (cand_u - cand_u.min()) / (cand_u.max() - cand_u.min() + 1e-12)

    Xc = np.empty((n_cand, 12), dtype=float)

    if active_mode == "p1":
        # Normal Operation: Steady-State optimization (Phase 1 = Phase 2)
        for offset in (0, 6):
            Xc[:, offset + 0] = p1_dict['y_H2']
            Xc[:, offset + 1] = p1_dict['y_CO']
            Xc[:, offset + 2] = p1_dict['y_CO2']
            Xc[:, offset + 3] = p1_dict['y_CH4']
            Xc[:, offset + 4] = cand_t
            Xc[:, offset + 5] = cand_u
    else:
        # Disturbance: Transition optimization conditioned on Normal Operation (Phase 1)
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
    h2_arr, co2_arr = Y[:, 0], Y[:, 1]

    # Priority 1: Simultaneously satisfy H2 >= 95.0% and CO2 >= 90.0%
    feas_both = (h2_arr >= (h2_spec + margin)) & (co2_arr >= (co2_spec + margin))

    if feas_both.any():
        # Balance productivity (maximize t_feed) and steam cost reduction (minimize u_rinse)
        score = np.where(feas_both, t_n - w_u * u_n, -np.inf)
        k = int(np.argmax(score))
        return {
            'status': 'optimal',
            't_feed': float(cand_t[k]),
            'u_rinse': float(cand_u[k]),
            'h2_pred': float(h2_arr[k]),
            'co2_pred': float(co2_arr[k])
        }

    # Priority 2: If both cannot be met simultaneously, maintain H2 >= 95.0% and maximize CO2 purity
    feas_h2 = h2_arr >= h2_spec
    if feas_h2.any():
        score_h2 = np.where(feas_h2, co2_arr + 0.5 * t_n - 0.3 * u_n, -np.inf)
        k = int(np.argmax(score_h2))
        return {
            'status': 'partial_h2_only',
            't_feed': float(cand_t[k]),
            'u_rinse': float(cand_u[k]),
            'h2_pred': float(h2_arr[k]),
            'co2_pred': float(co2_arr[k])
        }

    # Priority 3: Extreme disturbance fallback minimizing weighted purity deficit
    penalty = np.maximum(0.0, h2_spec - h2_arr) * 2.0 + np.maximum(0.0, co2_spec - co2_arr)
    k = int(np.argmin(penalty))
    return {
        'status': 'infeasible',
        't_feed': float(cand_t[k]),
        'u_rinse': float(cand_u[k]),
        'h2_pred': float(h2_arr[k]),
        'co2_pred': float(co2_arr[k])
    }

# ==========================================
# 5. Sidebar - Operation Mode Switcher & Inputs
# ==========================================
st.sidebar.header("🎛️ Operating Mode")
view_choice = st.sidebar.radio(
    "Select Operating Scenario",
    options=["Normal Operation", "Disturbance"],
    index=1
)
active_mode = "p1" if view_choice == "Normal Operation" else "p2"
mode_label = "Normal Operation" if active_mode == "p1" else "Disturbance"

st.sidebar.markdown("---")
st.sidebar.header(f"⚙️ {mode_label} Parameters")

st.sidebar.subheader("1. Feed Gas Composition (Mole Fraction)")
st.sidebar.number_input("y_H₂", min_value=float(ranges[f'{active_mode}_y_H2'][0]), max_value=float(ranges[f'{active_mode}_y_H2'][1]), step=0.005, format="%.4f", key=f"{active_mode}_y_H2")
st.sidebar.number_input("y_CO", min_value=float(ranges[f'{active_mode}_y_CO'][0]), max_value=float(ranges[f'{active_mode}_y_CO'][1]), step=0.002, format="%.4f", key=f"{active_mode}_y_CO")
st.sidebar.number_input("y_CO₂", min_value=float(ranges[f'{active_mode}_y_CO2'][0]), max_value=float(ranges[f'{active_mode}_y_CO2'][1]), step=0.005, format="%.4f", key=f"{active_mode}_y_CO2")
st.sidebar.number_input("y_CH₄", min_value=float(ranges[f'{active_mode}_y_CH4'][0]), max_value=float(ranges[f'{active_mode}_y_CH4'][1]), step=0.001, format="%.4f", key=f"{active_mode}_y_CH4")

cur_y_H2 = st.session_state[f"{active_mode}_y_H2"]
cur_y_CO = st.session_state[f"{active_mode}_y_CO"]
cur_y_CO2 = st.session_state[f"{active_mode}_y_CO2"]
cur_y_CH4 = st.session_state[f"{active_mode}_y_CH4"]
cur_y_H2O = 1.0 - (cur_y_H2 + cur_y_CO + cur_y_CO2 + cur_y_CH4)

if cur_y_H2O < 0:
    st.sidebar.error(f"⚠️ Sum > 1.0 (y_H₂O = {cur_y_H2O:.4f})")
else:
    st.sidebar.info(f"Auto-calculated y_H₂O = **{cur_y_H2O:.4f}**")

st.sidebar.subheader("2. Operating Conditions")
st.sidebar.number_input(
    "Rinse Velocity (m/s)",
    min_value=float(ranges[f'{active_mode}_u_rinse'][0]),
    max_value=float(ranges[f'{active_mode}_u_rinse'][1]),
    step=0.0050,
    format="%.4f",
    key=f"{active_mode}_u_rinse"
)
st.sidebar.number_input(
    "Feed Step Time (s)",
    min_value=float(ranges[f'{active_mode}_t_feed'][0]),
    max_value=float(ranges[f'{active_mode}_t_feed'][1]),
    step=1.0,
    format="%.2f",
    key=f"{active_mode}_t_feed"
)

def get_state_dict(prefix):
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

normal_state = get_state_dict("p1")
disturb_state = get_state_dict("p2")
active_state = normal_state if active_mode == "p1" else disturb_state

# ==========================================
# 6. Real-time Inference & Main Dashboard UI
# ==========================================
t_inf0 = time.perf_counter()
if active_mode == "p1":
    preds = surrogate.predict_steady(normal_state, check=False)
    x_check = [normal_state[k] for k in ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']] * 2
else:
    preds = surrogate.predict(normal_state, disturb_state, check=False)
    x_check = [normal_state[k] for k in ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']] + \
              [disturb_state[k] for k in ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']]
inf_ms = (time.perf_counter() - t_inf0) * 1000.0

pred_h2_purity = float(preds[surrogate.targets[0]])
pred_co2_purity = float(preds[surrogate.targets[1]])

st.title(f"⚡ SEWGS Purity Prediction & Control — [{mode_label}]")
if active_mode == "p1":
    st.caption("Normal Operation Mode: Baseline Steady-State Purity Prediction & Optimization")
else:
    st.caption("Disturbance Mode: Post-Disturbance Purity Prediction & Optimization (Conditioned on Normal Operation)")
st.divider()

warn_msgs = surrogate._check(np.atleast_2d(x_check))
if warn_msgs:
    st.warning("⚠️ Out-of-Range Input Warning (Extrapolation): " + " | ".join(warn_msgs))

# Layout Ratio: Left Summary Table (1.1) / Right H2 Purity (1.0) / Right CO2 Purity (1.0)
col_table, col_h2, col_co2 = st.columns([1.1, 1.0, 1.0], gap="medium")

with col_table:
    st.subheader(f"📋 {mode_label} Conditions")

    comp_str = (
        f"H₂: {active_state['y_H2']:.3f}, CO: {active_state['y_CO']:.3f}, "
        f"H₂O: {active_state['y_H2O']:.3f}, CO₂: {active_state['y_CO2']:.3f}, CH₄: {active_state['y_CH4']:.3f}"
    )

    rows_data = [
        ("Operating Mode", f"{mode_label} ({'Steady-State' if active_mode == 'p1' else 'Feed Disturbance'})"),
        ("Feed Composition", comp_str),
        ("Feed Step Time", f"{active_state['t_feed']:.2f} s"),
        ("Rinse Velocity", f"{active_state['u_rinse']:.4f} m/s"),
        ("Inference Time", f"{inf_ms:.3f} ms")
    ]
    if active_mode == "p2":
        norm_str = f"H₂: {normal_state['y_H2']:.3f}, CO: {normal_state['y_CO']:.3f}, CO₂: {normal_state['y_CO2']:.3f}, CH₄: {normal_state['y_CH4']:.3f}"
        rows_data.insert(1, ("Normal Baseline", norm_str))

    df_summary = pd.DataFrame(rows_data, columns=["Parameter", "Value"])
    st.dataframe(df_summary, use_container_width=True, hide_index=True)

# Custom CSS for bold wide metric numbers (adaptive color for Light/Dark themes)
st.markdown("""
    <style>
    div[data-testid="stMetricValue"] {
        font-size: 3.2rem !important;
        font-family: 'Arial', monospace !important;
        font-weight: 900 !important;
        letter-spacing: -1px !important;
        color: var(--text-color) !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 1.15rem !important;
        font-weight: bold !important;
    }
    </style>
""", unsafe_allow_html=True)

# 1) H2 Purity Card
with col_h2:
    st.subheader(f"🎯 Predicted H₂ Purity ({mode_label})")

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
    st.subheader(f"🌱 Predicted CO₂ Purity ({mode_label})")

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
st.subheader(f"🛠️ {mode_label} Optimal Operating Conditions (t_feed & u_rinse)")
st.caption(f"Searches optimal feed step time and rinse velocity under {mode_label} to maximize productivity while maintaining ≥ 95.0% H₂ and ≥ 90.0% CO₂ purity.")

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
    btn_click = st.button(f"🚀 Auto-Search Optimal ({mode_label})", type="primary", use_container_width=True)

if btn_click:
    with st.spinner("Evaluating 12,261 candidate operating points..."):
        t_start = time.perf_counter()
        res_opt = optimize_for_mode(active_mode, normal_state, disturb_state, h2_spec=95.0, co2_spec=90.0)
        t_elapsed = (time.perf_counter() - t_start) * 1000.0

    st.success(f"⚡ Search Completed! (Elapsed Time: **{t_elapsed:.1f} ms**)")

    with st.expander(f"📌 **Recommended {mode_label} Operating Conditions (Click to Expand/Collapse)**", expanded=True):
        cur_t = active_state['t_feed']
        cur_u = active_state['u_rinse']
        dt_from_current = res_opt['t_feed'] - cur_t
        gain_pct_current = (dt_from_current / cur_t * 100.0) if cur_t > 0 else 0.0
        du_from_current = res_opt['u_rinse'] - cur_u

        if res_opt['status'] == 'optimal':
            st.markdown(f"##### 🔸 **Optimal Control Mode ({mode_label} — Both Specs Met)**")
        elif res_opt['status'] == 'partial_h2_only':
            st.markdown(f"##### 🔸 **H₂-Priority Control Mode ({mode_label} — Transition CO₂ Limit)**")
        else:
            st.markdown(f"##### 🔸 **Best Compromised Control Mode ({mode_label})**")

        res_m1, res_m2 = st.columns(2)
        with res_m1:
            st.metric(
                label="Recommended Feed Time (t_feed)",
                value=f"{res_opt['t_feed']:.0f} s",
                delta=f"{dt_from_current:+.0f} s ({gain_pct_current:+.1f}% vs Current)"
            )
        with res_m2:
            st.metric(
                label="Recommended Rinse Velocity (u_rinse)",
                value=f"{res_opt['u_rinse']:.4f} m/s",
                delta=f"{du_from_current:+.4f} m/s (vs Current)"
            )

        st.write(f"- **Expected H₂ Purity**: `{res_opt['h2_pred']:.2f} %` (Target ≥ 95.0%)")
        st.write(f"- **Expected CO₂ Purity**: `{res_opt['co2_pred']:.2f} %` (Target ≥ 90.0%)")

        if res_opt['status'] == 'optimal':
            st.info(
                f"🎯 **Control Summary ({mode_label})**: Adjusting feed time from **{cur_t:.0f} s $\\rightarrow$ {res_opt['t_feed']:.0f} s** "
                f"and rinse velocity from **{cur_u:.4f} m/s $\\rightarrow$ {res_opt['u_rinse']:.4f} m/s** "
                f"recovers both targets (**H₂: {res_opt['h2_pred']:.2f}%**, **CO₂: {res_opt['co2_pred']:.2f}%**)."
            )
        elif res_opt['status'] == 'partial_h2_only':
            st.warning(
                f"⚠️ **Transition Effect**: Due to residual bed loading from Normal Operation, CO₂ purity reaches up to **{res_opt['co2_pred']:.2f}%** "
                f"in the immediate cycle while maintaining **H₂ ≥ 95.0% ({res_opt['h2_pred']:.2f}%)**."
            )
        else:
            st.error(
                f"🚨 **Extreme Disturbance**: Strict targets cannot be met within a single transition cycle. "
                f"Recommended operating point minimizes purity loss (**H₂: {res_opt['h2_pred']:.2f}%**, **CO₂: {res_opt['co2_pred']:.2f}%**)."
            )

st.divider()
st.caption("Created by Daeri-Unjeon Team, University of Ulsan | Model Version: v2 | Web Dashboard built by W.J. JEONG")
