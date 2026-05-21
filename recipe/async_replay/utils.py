# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2025 Meituan Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from omegaconf import DictConfig

from verl.trainer.ppo.core_algos import AdvantageEstimator
import numpy as np


def need_critic(config: DictConfig) -> bool:
    """Given a config, do we need critic"""
    if config.algorithm.adv_estimator == AdvantageEstimator.GAE:
        return True
    elif config.algorithm.adv_estimator in [
        AdvantageEstimator.GRPO,
        AdvantageEstimator.GRPO_PASSK,
        AdvantageEstimator.REINFORCE_PLUS_PLUS,
        # AdvantageEstimator.REMAX, # TODO:REMAX advantage estimator is not yet supported in one_step_off_policy
        AdvantageEstimator.RLOO,
        AdvantageEstimator.OPO,
        AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
        AdvantageEstimator.GPG,
    ]:
        return False
    else:
        raise NotImplementedError


def poly_predict_least_squares(ts, rs, degree, reg=0.0):
    """
    ts: list/array of t values (integers but can be any distinct x)
    rs: list/array of r values
    degree: polynomial degree (d)
    reg: ridge regularization lambda (default 0: none)
    returns predicted value at x = max(ts)+1
    """
    x = np.asarray(ts)
    y = np.asarray(rs)
    # Build Vandermonde (columns: 0..degree)
    V = np.vander(x, N=degree+1, increasing=True)  # shape (n, d+1)
    # Solve regularized normal equations: (V^T V + λI) w = V^T y
    A = V.T @ V
    b = V.T @ y
    if reg > 0:
        A = A + reg * np.eye(A.shape[0])
    coeffs = np.linalg.solve(A, b)  # coeffs[0] + coeffs[1]*x + ...
    xpred = np.array([max(x)+1])
    Vpred = np.vander(xpred, N=degree+1, increasing=True)
    return float(Vpred @ coeffs)

class OnlinePolynomialRLS:
    """
    在线多项式拟合 (Recursive Least Squares version)
    用于动态预测 r(t)，可随时间更新。
    """

    def __init__(self, degree, l2=0.0):
        self.d = degree + 1          # 特征维数 = 阶数+1
        self.lam = l2
        # 初始化同前面多元 RLS
        self.P = np.eye(self.d) / self.lam if self.lam > 0 else np.eye(self.d) * 1e8
        self.w = np.zeros(self.d)

    # ---------- 私有：1-D -> 多项式特征 ----------
    def _poly_feat(self, x):
        """标量 x -> [1, x, x², …, x^degree]"""
        return np.array([x ** k for k in range(self.d)], dtype=float)

    # ---------- 在线更新 ----------
    def update(self, x, y):
        """
        来一条新样本 (x, y)
        x: float
        y: float
        """
        phi = self._poly_feat(x)     # 1×d 向量
        # RLS 更新
        Px = self.P @ phi
        den = 1.0 + phi @ Px
        K = Px / den
        e = y - phi @ self.w
        self.w += K * e
        self.P -= np.outer(K, Px)

    # ---------- 预测 ----------
    def predict(self, x):
        return self._poly_feat(x) @ self.w

    # ---------- 方便打印 ----------
    def __str__(self):
        return "w=" + np.array2string(self.w, precision=4)
