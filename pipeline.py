"""Pipeline 2 tầng: SWING-UP (PD positive-feedback) → STABILIZATION (LQR/...).

Cơ chế switch-mode theo Susanto 2025 (mục 3.2):
  - Khi |α_wrap| < α_switch → kích hoạt stabilization.
  - Nếu |α_wrap| > α_exit  → trở lại swing-up.

Quy ước code: α = 0 = dựng đứng (upright).  Bài báo dùng α = 0 = thõng (hanging).
Khi plot theo bài báo, cần cộng thêm π (hoặc 180°).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from controller_swingup import SwingUpParams, swingup_torque
from dynamics import FurutaParams, step_rk4


def wrap_pi(a: float) -> float:
    """Đưa góc về (-π, π]."""
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def simulate_pipeline(
    plant: FurutaParams,
    x0: np.ndarray,
    stabilizer: Callable[[np.ndarray, float], float],
    *,
    alpha_switch: float,
    alpha_exit: float = np.pi / 2.0,
    sp: SwingUpParams = SwingUpParams(),
    u_max: float,
    dt: float,
    t_final: float,
    stab_reset: Optional[Callable[[np.ndarray], None]] = None,
    meas_noise_std: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Mô phỏng trọn pipeline swing-up → stabilization.

    stabilizer(state_wrapped, prev_tau) → τ  (state có α đã wrap về [-π,π]).
    Trả dict: t, x (raw), x_wrap (α wrap), u, mode (0=swing,1=stab), switch_idx.
    """
    if meas_noise_std > 0.0 and rng is None:
        rng = np.random.default_rng(0)

    t = np.arange(0.0, t_final + dt / 2.0, dt)
    n = t.shape[0]
    X = np.empty((n, 4))
    Xw = np.empty((n, 4))
    U = np.empty(n)
    mode = np.zeros(n, int)

    s = np.asarray(x0, float).ravel().copy()
    in_stab = False
    switch_idx = -1
    prev_tau = 0.0

    for k in range(n):
        aw = wrap_pi(s[1])
        X[k] = s
        Xw[k] = [s[0], aw, s[2], s[3]]

        if not in_stab and abs(aw) < alpha_switch:
            in_stab = True
            if switch_idx < 0:
                switch_idx = k
                if stab_reset is not None:
                    stab_reset(np.array([s[0], aw, s[2], s[3]]))
        elif in_stab and abs(aw) > alpha_exit:
            in_stab = False

        mode[k] = 1 if in_stab else 0

        if in_stab:
            sm = np.array([s[0], aw, s[2], s[3]], float)
            if meas_noise_std > 0.0:
                sm = sm + meas_noise_std * rng.standard_normal(4)
            tau = float(stabilizer(sm, prev_tau))
        else:
            tau = float(swingup_torque(s, plant, sp))

        tau = float(np.clip(tau, -u_max, u_max))
        U[k] = tau
        prev_tau = tau
        s = step_rk4(s, tau, dt, plant)

    return {
        "t": t,
        "x": X,
        "x_wrap": Xw,
        "u": U,
        "mode": mode,
        "switch_idx": switch_idx,
    }
