# %%
"""
SURROGATE.py  -  SEWGS DNN 대리모델 추론 모듈 (웹 대시보드용)

  입력 12 개 : Phase 1 (이전 운전) 6 개 + Phase 2 (현재 운전) 6 개
      p{k}_y_H2, p{k}_y_CO, p{k}_y_CO2, p{k}_y_CH4   feed 몰분율 (H2O = 1 - 합, 자동 계산)
      p{k}_t_feed                                     반응(Feed) 시간 [s]
      p{k}_u_rinse                                    린스 스팀 유속 [m/s]
  출력 2 개 : H2 Purity (Dry, %), CO2 Purity (Dry, %)   (Phase 2 CSS 기준)

  - numpy 만으로 동작 (torch 불필요) -> Streamlit / Flask / FastAPI 어디서나 사용
  - backend='torch' 로 하면 model.pth 를 torch 로 계산 (결과 동일)
  - 학습 범위 밖 입력은 경고 (외삽)

사용 예
    from SURROGATE import SEWGSSurrogate
    sur = SEWGSSurrogate()
    sur.predict(p1=dict(y_H2=0.3405, y_CO=0.0378, y_CO2=0.1514, y_CH4=0.0108, t_feed=310, u_rinse=0.16),
                p2=dict(y_H2=0.36,   y_CO=0.03,   y_CO2=0.12,   y_CH4=0.015,  t_feed=300, u_rinse=0.12))
    -> {'H2 Purity (Dry, %)': 94.9, 'CO2 Purity (Dry, %)': 88.1}
    sur.predict_array(X)            # (n, 12) 배열 -> (n, 2), 수천 개를 한 번에
"""
import os
import json
import warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ['y_H2', 'y_CO', 'y_CO2', 'y_CH4', 't_feed', 'u_rinse']


def _act(name):
    if name == 'silu':
        return lambda x: x / (1.0 + np.exp(-x))
    if name == 'relu':
        return lambda x: np.maximum(x, 0.0)
    if name == 'elu':
        return lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
    if name == 'gelu':
        from math import erf
        verf = np.vectorize(erf)
        return lambda x: 0.5 * x * (1.0 + verf(x / np.sqrt(2.0)))
    raise ValueError(name)


class SEWGSSurrogate:
    def __init__(self, folder=HERE, backend='numpy'):
        with open(os.path.join(folder, 'surrogate_meta.json'), encoding='utf-8') as f:
            self.meta = json.load(f)
        self.features = self.meta['feature_cols']
        self.targets = self.meta['target_cols']
        self.mu = np.array(self.meta['x_mean']); self.sd = np.array(self.meta['x_scale'])
        self.range = self.meta['input_range']
        self.backend = backend
        if backend == 'torch':
            import torch
            import torch.nn as nn
            acts = {'silu': nn.SiLU, 'relu': nn.ReLU, 'gelu': nn.GELU, 'elu': nn.ELU}
            layers, prev = [], len(self.features)
            for h in self.meta['hidden_dims']:
                layers += [nn.Linear(prev, h), acts[self.meta['activation']]()]; prev = h
            layers.append(nn.Linear(prev, len(self.targets)))
            self.model = nn.Sequential(*layers)
            # 학습 때는 Dropout 층이 끼어 있어 번호가 다름 -> Linear 순서대로 옮겨 담기 (추론엔 Dropout 불필요)
            sd = torch.load(os.path.join(folder, 'model.pth'), map_location='cpu')
            idx = sorted({int(k.split('.')[0]) for k in sd}, key=int)
            names = [n for n, m in self.model.named_children() if isinstance(m, nn.Linear)]
            self.model.load_state_dict({f'{n}.{p}': sd[f'{i}.{p}']
                                        for n, i in zip(names, idx) for p in ('weight', 'bias')})
            self.model.eval()
        else:
            w = np.load(os.path.join(folder, 'weights.npz'))
            n = len([k for k in w.files if k.startswith('W')])
            self.W = [w[f'W{i}'] for i in range(n)]; self.b = [w[f'b{i}'] for i in range(n)]
            self.f = _act(self.meta['activation'])

    # ---------- 핵심 ----------
    def predict_array(self, X, check=True):
        """X : (n, 12) 원래 단위, 열 순서 = self.features  ->  (n, 2) [%]"""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if check:
            self._check(X)
        Z = (X - self.mu) / self.sd
        if self.backend == 'torch':
            import torch
            with torch.no_grad():
                out = self.model(torch.tensor(Z, dtype=torch.float32)).numpy().astype(float)
        else:
            out = Z
            for i, (W, b) in enumerate(zip(self.W, self.b)):
                out = out @ W + b
                if i < len(self.W) - 1:
                    out = self.f(out)
        return np.clip(out * self.meta['y_scale'], 0.0, 100.0)

    def predict(self, p1, p2, check=True):
        """p1, p2 : dict (y_H2, y_CO, y_CO2, y_CH4, t_feed, u_rinse)  ->  dict"""
        x = [p1[k] for k in KEYS] + [p2[k] for k in KEYS]
        y = self.predict_array([x], check=check)[0]
        return {t: float(v) for t, v in zip(self.targets, y)}

    def predict_steady(self, p, check=True):
        """같은 조건으로 계속 운전 (Phase 1 = Phase 2) 일 때"""
        return self.predict(p, p, check=check)

    # ---------- 입력 점검 ----------
    def _check(self, X):
        msgs = []
        for j, c in enumerate(self.features):
            lo, hi = self.range[c]
            bad = (X[:, j] < lo - 1e-9) | (X[:, j] > hi + 1e-9)
            if bad.any():
                msgs.append(f'{c} : {X[bad, j].min():.4g}~{X[bad, j].max():.4g} (학습 범위 {lo:.4g}~{hi:.4g})')
        for k in ('p1', 'p2'):
            idx = [self.features.index(f'{k}_{s}') for s in ('y_H2', 'y_CO', 'y_CO2', 'y_CH4')]
            h2o = 1.0 - X[:, idx].sum(axis=1)
            lo, hi = self.range[f'{k}_y_H2O']
            if ((h2o < lo - 1e-6) | (h2o > hi + 1e-6)).any():
                msgs.append(f'{k}_y_H2O (=1-합) : {h2o.min():.4g}~{h2o.max():.4g} (학습 범위 {lo:.4g}~{hi:.4g})')
        if msgs:
            warnings.warn('학습 범위 밖 입력 (외삽, 정확도 보장 안 됨):\n  ' + '\n  '.join(msgs))
        return msgs

    def input_ranges(self):
        """대시보드 슬라이더용 {변수: (min, max)}"""
        return {c: tuple(self.range[c]) for c in self.features}


if __name__ == '__main__':
    import time
    import csv
    sur = SEWGSSurrogate()
    base = dict(y_H2=0.3405, y_CO=0.0378, y_CO2=0.1514, y_CH4=0.0108, t_feed=310, u_rinse=0.16)
    new = dict(y_H2=0.36, y_CO=0.03, y_CO2=0.12, y_CH4=0.015, t_feed=300, u_rinse=0.12)
    print('base 연속 운전      :', sur.predict_steady(base))
    print('base -> 새 조건     :', sur.predict(base, new))

    # 저장된 test 예시와 비교 (학습 때 torch 예측값)
    with open(os.path.join(HERE, 'example_cases.csv')) as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[c]) for c in sur.features] for r in rows])
    p = sur.predict_array(X)
    for r, pp in zip(rows, p):
        print('  sim {:.3f} / {:.3f}   pred {:.3f} / {:.3f}   (학습코드 pred {:.3f} / {:.3f})'.format(
            float(r[sur.targets[0]]), float(r[sur.targets[1]]), pp[0], pp[1],
            float(r['pred_' + sur.targets[0]]), float(r['pred_' + sur.targets[1]])))

    Xb = np.repeat(X[:1], 1000, axis=0)
    t = time.perf_counter(); sur.predict_array(Xb, check=False); dt = time.perf_counter() - t
    t = time.perf_counter(); sur.predict_array(X[:1], check=False); d1 = time.perf_counter() - t
    print(f'예측 시간 : 1 개 {d1*1e3:.3f} ms,  1000 개 {dt*1e3:.2f} ms  (numpy)')
