"""LQR rời rạc cho Furuta: Jacobian RK4 quanh điểm dựng (α=0) + DARE.

Dùng cho **baseline so sánh** (``lqr_gain_for`` trong ``problem_statement``).
Quy ước ``u = -K @ s`` với state ``s = [θ, α, θ̇, α̇]`` — **không** gán K vào ``par[24:28]`` HAC.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are

from dynamics import FurutaParams, step_rk4

_EPS = 1e-6


def discrete_jacobian_rk4(dt: float, p: FurutaParams) -> tuple[np.ndarray, np.ndarray]:
    """(Ad, Bd) — Jacobian rời rạc của một bước RK4 quanh gốc (α=0, mọi vận tốc = 0)."""
    x_eq = np.zeros(4, dtype=float)
    f0 = step_rk4(x_eq, 0.0, dt, p)
    Ad = np.zeros((4, 4), dtype=float)
    for j in range(4):
        dx = np.zeros(4)
        dx[j] = _EPS
        Ad[:, j] = (step_rk4(x_eq + dx, 0.0, dt, p) - f0) / _EPS
    Bd = ((step_rk4(x_eq, _EPS, dt, p) - f0) / _EPS).reshape(4, 1)
    return Ad, Bd


def discrete_jacobian_rk4_at_eq(
    dt: float, p: FurutaParams, x_eq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(Ad, Bd) — Jacobian RK4 quanh điểm cân bằng x_eq (thường [0, α_frozen, 0, 0])."""
    x_eq = np.asarray(x_eq, dtype=float).ravel()
    f0 = step_rk4(x_eq, 0.0, dt, p)
    Ad = np.zeros((4, 4), dtype=float)
    for j in range(4):
        dx = np.zeros(4)
        dx[j] = _EPS
        Ad[:, j] = (step_rk4(x_eq + dx, 0.0, dt, p) - f0) / _EPS
    Bd = ((step_rk4(x_eq, _EPS, dt, p) - f0) / _EPS).reshape(4, 1)
    return Ad, Bd


def compute_lqr_gain_at_eq(
    dt: float,
    p: FurutaParams,
    x_eq: np.ndarray,
    q_diag: tuple[float, float, float, float],
    r: float,
) -> np.ndarray:
    """K LQR rời rạc tuyến tính hoá quanh x_eq."""
    Ad, Bd = discrete_jacobian_rk4_at_eq(dt, p, x_eq)
    Q = np.diag(np.array(list(q_diag), dtype=float))
    R = np.array([[float(r)]], dtype=float)
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(Bd.T @ P @ Bd + R, Bd.T @ P @ Ad)
    return K


def compute_lqr_gain(
    dt: float,
    p: FurutaParams,
    q_diag: tuple[float, float, float, float],
    r: float,
) -> np.ndarray:
    """K (shape (1,4)) bằng DARE trên (Ad, Bd) tuyến tính hoá quanh điểm dựng."""
    Ad, Bd = discrete_jacobian_rk4(dt, p)
    Q = np.diag(np.array(list(q_diag), dtype=float))
    R = np.array([[float(r)]], dtype=float)
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(Bd.T @ P @ Bd + R, Bd.T @ P @ Ad)
    return K


def lqr_u_command(state: np.ndarray, K: np.ndarray) -> float:
    return float(-(np.asarray(K, dtype=float).reshape(1, 4) @ np.asarray(state, dtype=float).reshape(4, 1)).ravel()[0])

