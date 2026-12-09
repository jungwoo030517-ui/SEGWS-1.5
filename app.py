import time
import numpy as np
import pandas as pd
import streamlit as st
from SURROGATE import SEWGSSurrogate

# ==========================================
# 1. Page Configuration
# ==========================================
st.set_page_config(
    page_title="SEWGS Purity Prediction",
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
# 3. Session State Initialization (Base = p1, Disturbance = p2)
# ==========================================
DEFAULT_STATES = {
    "p1": {"y_H2": 0.3405, "y_CO": 0.0378, "y_CO2": 0.1514, "y_CH4": 0.0108, "u_rinse": 0.1600, "t_feed": 310.0},
    "p2": {"y_H2": 0.3600, "y_CO": 0.0300, "y_CO2": 0.1200, "y_CH4": 0.0150, "u_rinse": 0.1100, "t_feed": 300.0}
}

for prefix in ("p1", "p2"):
    for k, v in DEFAULT_STATES[prefix].items():
        key = f"{prefix}_{k}"
        if key not in st.session_state:
            lo, hi = ranges[key]
            st.session_state[key] = float(np.clip(v, lo, hi))

if "opt_result" not in st.session_state:
    st.session_state["opt_result"] = None
if "opt_elapsed_ms" not in st.session_state:
    st.session_state["opt_elapsed_ms"] = 0.0

# ==========================================
# 4. Purity Card HTML Renderer (with Vertical Bar Gauge)
# ==========================================
def draw_purity_card_html(purity_val, target_val, delta_val, is_h2=True):
    is_pass = purity_val >= target_val

    if is_h2:
        bar_color = "#28a745" if is_pass else "#dc3545"
        status_text = "✅ Normal Operation" if is_pass else "🚨 Off-Spec Detected"
        status_bg = "rgba(40, 167, 69, 0.2)" if is_pass else "rgba(220, 53, 69, 0.2)"
        status_border = "#28a745" if is_pass else "#dc3545"
        caption_text = f"ℹ️ High-Purity Hydrogen Spec: ≥ {target_val:.1f}%"
        delta_color = "#28a745" if delta_val >= 0 else "#dc3545"
        label_text = "H₂ Dry Purity"
    else:
        bar_color = "#28a745" if is_pass else "#ffc107"
        status_text = "🍃 Capture Spec Met" if is_pass else "⚠️ Monitor Capture Purity"
        status_bg = "rgba(40, 167, 69, 0.2)" if is_pass else "rgba(255, 193, 7, 0.2)"
        status_border = "#28a745" if is_pass else "#ffc107"
        caption_text = f"ℹ️ CO₂ Capture/Storage Guideline: ≥ {target_val:.1f}%"
        delta_color = "#28a745" if delta_val >= 0 else "#ffc107"
        label_text = "CO₂ Dry Purity"

    # Y-axis fixed from 70% to 100%
    y_min = 70.0
    fill_percent = max(0.0, min(100.0, (purity_val - y_min) / (100.0 - y_min) * 100.0))
    target_percent = max(0.0, min(100.0, (target_val - y_min) / (100.0 - y_min) * 100.0))

    html_code = f"""<div style="display: flex; align-items: center; justify-content: space-between; padding: 5px 0 15px 0;">
<div>
<div style="font-size: 0.95rem; font-weight: 600; opacity: 0.7; margin-bottom: 2px; font-family: 'Arial', sans-serif;">{label_text}</div>
<div style="font-family: 'Arial', sans-serif; font-size: 2.8rem; font-weight: 800; line-height: 1.1; letter-spacing: -1px;">{purity_val:.2f} %</div>
<div style="font-size: 0.85rem; font-weight: bold; color: {delta_color}; margin-top: 6px; font-family: 'Arial', sans-serif;">{delta_val:+.2f} % (vs {target_val:.1f}% Target)</div>
</div>
<div style="position: relative; width: 75px; height: 85px;">
<div style="position: absolute; top: 0%; left: 0; right: 0; display: flex; align-items: center; transform: translateY(-50%);">
<span style="width: 24px; font-family: 'Arial', sans-serif; font-size: 11px; font-weight: bold; color: #64748B; text-align: right; padding-right: 4px;">100</span>
<div style="width: 5px; height: 1.5px; background-color: #64748B;"></div>
</div>
<div style="position: absolute; bottom: {target_percent}%; left: 0; right: 0; display: flex; align-items: center; transform: translateY(50%);">
<span style="width: 24px; font-family: 'Arial', sans-serif; font-size: 11px; font-weight: bold; color: #64748B; text-align: right; padding-right: 4px;">{int(target_val)}</span>
<div style="width: 5px; height: 1.5px; background-color: #64748B;"></div>
</div>
<div style="position: absolute; top: 0; bottom: 0; left: 29px; width: 1.5px; background-color: #64748B;"></div>
<div style="position: absolute; bottom: 0; left: 34px; width: 40px; height: {fill_percent}%; background-color: {bar_color}; border-radius: 3px 3px 0 0; transition: height 0.4s ease-in-out;"></div>
</div>
</div>
<div style="background-color: {status_bg}; border: 1px solid {status_border}; border-radius: 8px; padding: 12px; text-align: center; color: {status_border}; font-weight: bold; font-size: 1.35rem;">{status_text}</div>
<div style="font-size: 0.8rem; opacity: 0.6; margin-top: 6px;">{caption_text}</div>"""

    return html_code

# ==========================================
# 5. Optimal Operating Condition Search Engine (Base -> Disturbance)
# ==========================================
T_MIN, T_MAX = ranges["p2_t_feed"]
U_MIN, U_MAX = ranges["p2_u_rinse"]

T_GRID = np.linspace(T_MIN, T_MAX, 201)
U_GRID = np.linspace(U_MIN, U_MAX, 61)
_TT, _UU = np.meshgrid(T_GRID, U_GRID, indexing='ij')
CAND_T, CAND_U = _TT.ravel(), _UU.ravel()
N_CAND = len(CAND_T)

T_N = (CAND_T - CAND_T.min()) / (CAND_T.max() - CAND_T.min() + 1e-12)
U_N = (CAND_U - CAND_U.min()) / (CAND_U.max() - CAND_U.min() + 1e-12)

def optimize_disturbance_control(base_dict, dist_dict, h2_spec=95.0, co2_spec=95.0, w_u=0.6, margin=0.0):
    Xc = np.empty((N_CAND, 12), dtype=float)

    # Phase 1: Fixed Base condition
    Xc[:, 0] = base_dict['y_H2']
    Xc[:, 1] = base_dict['y_CO']
    Xc[:, 2] = base_dict['y_CO2']
    Xc[:, 3] = base_dict['y_CH4']
    Xc[:, 4] = base_dict['t_feed']
    Xc[:, 5] = base_dict['u_rinse']

    # Phase 2: Fixed Disturbance feed composition + Candidate (t_feed, u_rinse)
    Xc[:, 6] = dist_dict['y_H2']
    Xc[:, 7] = dist_dict['y_CO']
    Xc[:, 8] = dist_dict['y_CO2']
    Xc[:, 9] = dist_dict['y_CH4']
    Xc[:, 10] = CAND_T
    Xc[:, 11] = CAND_U

    Y = surrogate.predict_array(Xc, check=False)
    h2_arr, co2_arr = Y[:, 0], Y[:, 1]

    # Priority 1: Simultaneously satisfy H2 >= 95.0% and CO2 >= 95.0%
    feas_both = (h2_arr >= (h2_spec + margin)) & (co2_arr >= (co2_spec + margin))
    if feas_both.any():
        score = np.where(feas_both, T_N - w_u * U_N, -np.inf)
        k = int(np.argmax(score))
        return {
            'status': 'optimal',
            't_feed': float(CAND_T[k]),
            'u_rinse': float(CAND_U[k]),
            'h2_pred': float(h2_arr[k]),
            'co2_pred': float(co2_arr[k])
        }

    # Priority 2: Maintain H2 >= 95.0% and maximize CO2 purity
    feas_h2 = h2_arr >= h2_spec
    if feas_h2.any():
        score_h2 = np.where(feas_h2, co2_arr + 0.5 * T_N - 0.3 * U_N, -np.inf)
        k = int(np.argmax(score_h2))
        return {
            'status': 'partial_h2_only',
            't_feed': float(CAND_T[k]),
            'u_rinse': float(CAND_U[k]),
            'h2_pred': float(h2_arr[k]),
            'co2_pred': float(co2_arr[k])
        }

    # Priority 3: Fallback minimizing weighted purity deficit
    penalty = np.maximum(0.0, h2_spec - h2_arr) * 2.0 + np.maximum(0.0, co2_spec - co2_arr)
    k = int(np.argmin(penalty))
    return {
        'status': 'infeasible',
        't_feed': float(CAND_T[k]),
        'u_rinse': float(CAND_U[k]),
        'h2_pred': float(h2_arr[k]),
        'co2_pred': float(co2_arr[k])
    }

# ==========================================
# 6. Sidebar - Both Base (Phase 1) & Disturbance (Phase 2) Inputs
# ==========================================
st.sidebar.header("⚙️ Operating Parameters")

def render_input_section(container, prefix):
    container.caption("Feed Gas Composition (Mole Fraction)")

    h2_lo, h2_hi = float(ranges[f'{prefix}_y_H2'][0]), float(ranges[f'{prefix}_y_H2'][1])
    co_lo, co_hi = float(ranges[f'{prefix}_y_CO'][0]), float(ranges[f'{prefix}_y_CO'][1])
    co2_lo, co2_hi = float(ranges[f'{prefix}_y_CO2'][0]), float(ranges[f'{prefix}_y_CO2'][1])
    ch4_lo, ch4_hi = float(ranges[f'{prefix}_y_CH4'][0]), float(ranges[f'{prefix}_y_CH4'][1])

    container.number_input(f"y_H₂ :gray[{h2_lo:.4g}~{h2_hi:.4g}]", min_value=h2_lo, max_value=h2_hi, step=0.005, format="%.4f", key=f"{prefix}_y_H2")
    container.number_input(f"y_CO :gray[{co_lo:.4g}~{co_hi:.4g}]", min_value=co_lo, max_value=co_hi, step=0.002, format="%.4f", key=f"{prefix}_y_CO")
    container.number_input(f"y_CO₂ :gray[{co2_lo:.4g}~{co2_hi:.4g}]", min_value=co2_lo, max_value=co2_hi, step=0.005, format="%.4f", key=f"{prefix}_y_CO2")
    container.number_input(f"y_CH₄ :gray[{ch4_lo:.4g}~{ch4_hi:.4g}]", min_value=ch4_lo, max_value=ch4_hi, step=0.001, format="%.4f", key=f"{prefix}_y_CH4")

    yh2 = st.session_state[f"{prefix}_y_H2"]
    yco = st.session_state[f"{prefix}_y_CO"]
    yco2 = st.session_state[f"{prefix}_y_CO2"]
    ych4 = st.session_state[f"{prefix}_y_CH4"]
    yh2o = 1.0 - (yh2 + yco + yco2 + ych4)

    h2o_range_str = ""
    if f"{prefix}_y_H2O" in ranges:
        h2o_lo, h2o_hi = float(ranges[f'{prefix}_y_H2O'][0]), float(ranges[f'{prefix}_y_H2O'][1])
        h2o_range_str = f" (Range: {h2o_lo:.4g}~{h2o_hi:.4g})"

    if yh2o < 0:
        container.error(f"⚠️ Sum > 1.0 (y_H₂O = {yh2o:.4f})")
    else:
        container.info(f"Auto-calculated y_H₂O = **{yh2o:.4f}**{h2o_range_str}")

    container.caption("Operating Conditions")
    u_lo, u_hi = float(ranges[f'{prefix}_u_rinse'][0]), float(ranges[f'{prefix}_u_rinse'][1])
    t_lo, t_hi = float(ranges[f'{prefix}_t_feed'][0]), float(ranges[f'{prefix}_t_feed'][1])

    container.number_input(
        f"Rinse Velocity (m/s) :gray[{u_lo:.4g}~{u_hi:.4g}]",
        min_value=u_lo,
        max_value=u_hi,
        step=0.0050,
        format="%.4f",
        key=f"{prefix}_u_rinse"
    )
    container.number_input(
        f"Feed Step Time (s) :gray[{t_lo:.4g}~{t_hi:.4g}]",
        min_value=t_lo,
        max_value=t_hi,
        step=1.0,
        format="%.2f",
        key=f"{prefix}_t_feed"
    )

    return {
        "y_H2": yh2, "y_CO": yco, "y_CO2": yco2, "y_CH4": ych4, "y_H2O": yh2o,
        "u_rinse": st.session_state[f"{prefix}_u_rinse"],
        "t_feed": st.session_state[f"{prefix}_t_feed"]
    }

# 1) Base (Phase 1) Input Block
with st.sidebar.expander("1. Base Conditions (Previous State)", expanded=False):
    base_state = render_input_section(st, "p1")

st.sidebar.markdown("---")

# 2) Disturbance (Phase 2) Input Block
st.sidebar.subheader("2. Disturbance Conditions (Current State)")
dist_state = render_input_section(st.sidebar, "p2")

# ==========================================
# 7. Real-time Inference & Main Dashboard UI
# ==========================================
t_inf0 = time.perf_counter()
preds = surrogate.predict(base_state, dist_state, check=False)
inf_ms = (time.perf_counter() - t_inf0) * 1000.0

pred_h2_purity = float(preds[surrogate.targets[0]])
pred_co2_purity = float(preds[surrogate.targets[1]])

st.title("⚡ SEWGS Purity Prediction")
st.caption("AI Surrogate Model for Real-Time H₂ & CO₂ Purity Prediction and Disturbance-Responsive Optimal Control (Base → Disturbance)")
st.divider()

# Extrapolation warning check
x_check = [base_state[k] for k in ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']] + \
          [dist_state[k] for k in ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']]
warn_msgs = surrogate._check(np.atleast_2d(x_check))
if warn_msgs:
    st.warning("⚠️ Out-of-Range Input Warning (Extrapolation): " + " | ".join(warn_msgs))

# Layout Ratio: Left Summary Table (1.2) / Right H2 Purity (0.95) / Right CO2 Purity (0.95)
col_table, col_h2, col_co2 = st.columns([1.2, 0.95, 0.95], gap="medium")

with col_table:
    st.subheader("📋 Base & Disturbance Conditions")

    base_comp_str = (
        f"H₂:{base_state['y_H2']:.3f}, CO:{base_state['y_CO']:.3f}, "
        f"H₂O:{base_state['y_H2O']:.3f}, CO₂:{base_state['y_CO2']:.3f}, CH₄:{base_state['y_CH4']:.3f}"
    )
    dist_comp_str = (
        f"H₂:{dist_state['y_H2']:.3f}, CO:{dist_state['y_CO']:.3f}, "
        f"H₂O:{dist_state['y_H2O']:.3f}, CO₂:{dist_state['y_CO2']:.3f}, CH₄:{dist_state['y_CH4']:.3f}"
    )

    df_summary = pd.DataFrame({
        "Parameter": [
            "Feed Composition",
            "Feed Step Time",
            "Rinse Velocity"
        ],
        "Base": [
            base_comp_str,
            f"{base_state['t_feed']:.2f} s",
            f"{base_state['u_rinse']:.4f} m/s"
        ],
        "Disturbance": [
            dist_comp_str,
            f"{dist_state['t_feed']:.2f} s",
            f"{dist_state['u_rinse']:.4f} m/s"
        ]
    })

    st.dataframe(df_summary, use_container_width=True, hide_index=True)
    st.caption(f"⚡ Surrogate Inference Time: **{inf_ms:.3f} ms**")

# 1) H2 Purity Card (with Bar Gauge)
with col_h2:
    st.subheader("🎯 H₂ Purity")
    delta_h2 = pred_h2_purity - 95.0
    st.markdown(
        draw_purity_card_html(pred_h2_purity, 95.0, delta_h2, is_h2=True),
        unsafe_allow_html=True
    )

# 2) CO2 Purity Card (with Bar Gauge)
with col_co2:
    st.subheader("🌱 CO₂ Purity")
    CO2_SPEC = 95.0
    delta_co2 = pred_co2_purity - CO2_SPEC
    st.markdown(
        draw_purity_card_html(pred_co2_purity, CO2_SPEC, delta_co2, is_h2=False),
        unsafe_allow_html=True
    )

st.divider()

# ==========================================
# 8. Optimal Feed Time & Rinse Velocity Recommendation
# ==========================================
st.subheader("🛠️ Disturbance-Responsive Optimal Operating Conditions (t_feed & u_rinse)")
st.caption("Searches optimal Disturbance feed step time and rinse velocity (given Base state) to maximize productivity while maintaining ≥ 95.0% H₂ and ≥ 95.0% CO₂ purity.")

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
        font-size: 1.35rem !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
        letter-spacing: -0.5px !important;
        margin: 0 !important;
    }
    [data-testid="stMetricValue"] {
        font-family: 'Arial', 'Helvetica Neue', 'Helvetica', sans-serif !important;
        font-size: 2.8rem !important;
        font-weight: 800 !important;
        letter-spacing: -1px !important;
        color: var(--text-color) !important;
    }
    [data-testid="stMetricLabel"] {
        font-weight: 600 !important;
    }
    </style>
""", unsafe_allow_html=True)

col_b1, col_b2, col_b3 = st.columns([1.5, 2, 1.5])

with col_b2:
    btn_click = st.button("🚀 Auto-Search Optimal Conditions", type="primary", use_container_width=True)

if btn_click:
    with st.spinner(f"Evaluating {N_CAND:,} candidate operating points..."):
        t_start = time.perf_counter()
        st.session_state["opt_result"] = optimize_disturbance_control(base_state, dist_state, h2_spec=95.0, co2_spec=95.0)
        st.session_state["opt_elapsed_ms"] = (time.perf_counter() - t_start) * 1000.0

if st.session_state["opt_result"] is not None:
    res_opt = st.session_state["opt_result"]
    t_elapsed = st.session_state["opt_elapsed_ms"]

    st.success(f"⚡ Search Completed! (Elapsed Time: **{t_elapsed:.1f} ms**)")

    with st.expander("📌 **Recommended Disturbance Operating Conditions (Click to Expand/Collapse)**", expanded=True):
        cur_t = dist_state['t_feed']
        cur_u = dist_state['u_rinse']
        dt_from_current = res_opt['t_feed'] - cur_t
        gain_pct_current = (dt_from_current / cur_t * 100.0) if cur_t > 0 else 0.0
        du_from_current = res_opt['u_rinse'] - cur_u

        if res_opt['status'] == 'optimal':
            st.markdown("##### 🔸 **Productivity-Maximized Optimal Control Mode (Both Specs Met)**")
        elif res_opt['status'] == 'partial_h2_only':
            st.markdown("##### 🔸 **H₂-Priority Control Mode (Transition CO₂ Limit)**")
        else:
            st.markdown("##### 🔸 **Best Compromised Control Mode**")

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
        st.write(f"- **Expected CO₂ Purity**: `{res_opt['co2_pred']:.2f} %` (Target ≥ 95.0%)")

        if res_opt['status'] == 'optimal':
            st.info(
                f"🎯 **Control Summary**: Adjusting Disturbance feed time from **{cur_t:.0f} s $\\rightarrow$ {res_opt['t_feed']:.0f} s** "
                f"and rinse velocity from **{cur_u:.4f} m/s $\\rightarrow$ {res_opt['u_rinse']:.4f} m/s** "
                f"recovers both targets (**H₂: {res_opt['h2_pred']:.2f}%**, **CO₂: {res_opt['co2_pred']:.2f}%**)."
            )
        elif res_opt['status'] == 'partial_h2_only':
            st.warning(
                f"⚠️ **Transition Effect**: Due to residual bed loading from Base operation, CO₂ purity reaches up to **{res_opt['co2_pred']:.2f}%** "
                f"in the immediate cycle while maintaining **H₂ ≥ 95.0% ({res_opt['h2_pred']:.2f}%)**."
            )
        else:
            st.error(
                f"🚨 **Extreme Disturbance**: Strict targets cannot be met within a single transition cycle. "
                f"Recommended operating point minimizes purity loss (**H₂: {res_opt['h2_pred']:.2f}%**, **CO₂: {res_opt['co2_pred']:.2f}%**)."
            )

st.divider()
st.caption("Created by Daeri-Unjeon Team, University of Ulsan | Model Version: v2 | Web Dashboard built by W.J. JEONG")
