# SEWGS AI Surrogate (12 inputs → 2 outputs)

DNN surrogate for the SEWGS PSA cycle. Given the previous (Phase 1) and current (Phase 2) operating
conditions, it predicts the cycle-steady-state (CSS) H₂ / CO₂ purity of Phase 2.

## Files
| File | Contents |
|---|---|
| `SURROGATE.py` | Inference module (`SEWGSSurrogate`), numpy only (torch optional) |
| `weights.npz` | Layer weights for numpy inference |
| `model.pth` | PyTorch state_dict (same model) |
| `surrogate_meta.json` | Input/output names, scaler mean/std, architecture, training ranges, metrics |
| `example_cases.csv` | 5 test cases with simulated and predicted values (self-check) |
| `app_streamlit_example.py` | Minimal web dashboard starter |

## Inputs (12) / Outputs (2)
- Phase k = 1, 2 : `y_H2`, `y_CO`, `y_CO2`, `y_CH4` (feed mole fraction, H₂O = 1 − sum),
  `t_feed` [s], `u_rinse` [m/s]
- Outputs : `H2 Purity (Dry, %)`, `CO2 Purity (Dry, %)`
- Fixed : T 673 K, u_feed 0.2 m/s, rinse/dep/purge/rep 155 s, column L 12.2 m / D 3.66 m

## Model
5 × 256 SiLU, AdamW (lr 7.6e-4, weight decay 5e-3), batch 32 (Optuna trial 98), seed 0.
Test (n = 899): H₂ R² 0.99967 (RMSE 0.038 %p), CO₂ R² 0.99995 (RMSE 0.059 %p).

## Usage
```python
from SURROGATE import SEWGSSurrogate
sur = SEWGSSurrogate()                       # backend='torch' also works
sur.predict(p1=dict(y_H2=0.3405, y_CO=0.0378, y_CO2=0.1514, y_CH4=0.0108, t_feed=310, u_rinse=0.16),
            p2=dict(y_H2=0.36,   y_CO=0.03,   y_CO2=0.12,   y_CH4=0.015,  t_feed=300, u_rinse=0.12))
sur.predict_steady(p)                        # Phase 1 = Phase 2 (steady operation)
sur.predict_array(X)                         # (n, 12) -> (n, 2), vectorised
sur.input_ranges()                           # training ranges for sliders
```
Inputs outside the training range raise a warning (extrapolation).
`python3 SURROGATE.py` runs a self-check against `example_cases.csv` and times prediction.
