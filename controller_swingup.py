"""Swing-up con lắc Furuta từ vị trí thõng (α=π) lên lân cận dựng (α≈0).

Bài báo Susanto 2025 (mục 3.1) dùng positive-feedback PD kết hợp motor DC:
    f₁ = −(k_p θ + k_d θ̇) / (k_E E + k_c m₁/det(M))     [Eq. 13-14]
        ≈ −(k_p θ + k_d θ̇)    với k_p = 3, k_d = 40      [Eq. 14, xấp xỉ]
Bộ PD này cần mô hình motor (torque constant, back-EMF, gear ratio) mà bài báo
không cung cấp đầy đủ → trong mô phỏng Python ta dùng bộ bơm năng lượng
Åström-Furuta [17] — cho kết quả tương đương (quỹ đạo homoclinic).

Năng lượng so với điểm dựng (Eq.5 bài báo):
    E(α, α̇) = ½ (J_ud + m L_ud²) α̇²  +  m g L_ud (cosα − 1)
    E = 0 tại dựng (α=0, α̇=0);  E = −2 m g L_ud tại thõng (α=π).

Luật bơm:  τ = −k_sw · E · sign(α̇ · cosα)  −  k_arm · θ̇
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from dynamics import FurutaParams


class SwingUpParams(NamedTuple):
    k_sw: float = 30.0     # độ lợi bơm năng lượng (tuned để swing-up ~2.5s)
    kick: float = 0.5      # mô-men kick khi |α̇| ~ 0 để phá đối xứng (N·m)
    k_arm: float = 0.4     # hãm vận tốc cánh tay (giữ θ không phát tán)


def pendulum_energy(alpha: float, alpha_dot: float, p: FurutaParams) -> float:
    """Năng lượng con lắc so với điểm dựng (E=0 tại α=0, α̇=0)."""
    J_eff = p.Jp + p.m * p.l * p.l
    return float(0.5 * J_eff * alpha_dot ** 2 + p.m * p.g * p.l * (np.cos(alpha) - 1.0))


def swingup_torque(state: np.ndarray, p: FurutaParams,
                   sp: SwingUpParams = SwingUpParams()) -> float:
    """Mô-men swing-up bơm năng lượng (N·m).  state = [θ, α, θ̇, α̇]."""
    _, alpha, thd, ad = (float(v) for v in np.asarray(state, float).ravel())
    E = pendulum_energy(alpha, ad, p)
    c = np.cos(alpha)
    if abs(ad) < 1e-2:
        tau = sp.kick * (1.0 if c >= 0 else -1.0)
    else:
        tau = sp.k_sw * E * np.sign(ad * c)
    return float(tau - sp.k_arm * thd)
