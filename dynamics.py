"""Động học thuận Furuta pendulum (rotary inverted pendulum) — TỰ CHỨA.

Module này KHÔNG import bất kỳ file nào trong project (chỉ numpy). Mọi hằng số vật lý
truyền vào qua ``FurutaParams`` nên có thể tái dùng cho plant khác mà không sửa file.

================================================================================
Dẫn xuất từ Lagrangian (point-mass + quán tính con lắc quanh COM)
================================================================================

Toạ độ suy rộng  q = [θ, α]:
    - θ  : góc cánh tay quay quanh trục thẳng đứng (DOF được truyền mô-men τ)
    - α  : góc con lắc, đo TỪ phương thẳng đứng HƯỚNG LÊN (α = 0 ⇒ con lắc dựng thẳng).

Hình học (khung quay theo cánh tay):
    hướng-bán-kính cánh tay  e_r = (cosθ,  sinθ, 0)
    hướng-tiếp-tuyến         e_t = (-sinθ, cosθ, 0)
    thẳng đứng               e_z = (0, 0, 1)

Vị trí COM con lắc (cánh tay dài Lr, COM con lắc cách khớp một đoạn l):
    r = Lr·e_r + l·sinα·e_t + l·cosα·e_z
      x = Lr cosθ − l sinα sinθ
      y = Lr sinθ + l sinα cosθ
      z = l cosα

Bình phương vận tốc COM (rút gọn, các số hạng chéo θ–α triệt tiêu):
    v² = (Lr² + l² sin²α)·θ̇²  +  2 Lr l cosα · θ̇ α̇  +  l² · α̇²

Động năng:
    T = ½ Jr θ̇²            (cánh tay quanh trục đứng)
      + ½ m v²             (khối tâm con lắc)
      + ½ Jp α̇²            (con lắc quay quanh COM theo trục đu)
    ⇒ T = ½[(J0 + m l² sin²α) θ̇² + 2 m Lr l cosα θ̇ α̇ + (Jp + m l²) α̇²],
      với J0 = Jr + m Lr².

Thế năng (gốc tại trục cánh tay):  V = m g l cosα   (cực đại tại α = 0 ⇒ bất ổn định).

Phương trình Euler–Lagrange  d/dt(∂L/∂q̇) − ∂L/∂q = Q  (Q gồm τ và ma sát nhớt):

    Ma trận khối lượng phụ thuộc α qua cosα, sinα:
        M(α) = [[ J0 + m l² sin²α ,  m Lr l cosα ],
                [ m Lr l cosα     ,  Jp + m l²   ]]

    Vế phải (đã chuyển Coriolis/ly tâm/trọng lực/ma sát sang phải):
        rhs_θ = τ − b0 θ̇ − 2 m l² sinα cosα · θ̇ α̇ + m Lr l sinα · α̇²
        rhs_α =     − b1 α̇ + m l² sinα cosα · θ̇²   + m g l sinα

    Gia tốc:  [θ̈, α̈]ᵀ = M(α)⁻¹ · [rhs_θ, rhs_α]ᵀ.

Kiểm tra: gần α = 0, α̈ ≈ (m g l)/(Jp + m l²)·α > 0 ⇒ điểm cân bằng dựng đứng bất ổn định
(đúng bản chất con lắc ngược).

Quy ước trạng thái codebase:  s = [θ, α, θ̇, α̇]  (vị-trí trước, vận-tốc sau).
Điều khiển u = τ (mô-men trên cánh tay, N·m).  τ > 0 quay cánh tay theo chiều +θ.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class FurutaParams(NamedTuple):
    """Hằng số vật lý Furuta (SI). Tự chứa, không phụ thuộc file ngoài.

    Mặc định = RIP thực của Susanto et al. (2025), Results in Control and Optimization
    21, 100629, Table 1. Mô hình con lắc là khối điểm ở ĐẦU thanh (COM cách khớp l = L_ud)
    cộng quán tính riêng J_ud quanh COM — đúng dạng M(q), G(q) của bài báo.

    Quy đổi ma sát: bài báo cho ζ theo N·m/(deg/s); nhân 180/π để ra N·m/(rad/s).
    """

    m: float = 0.192       # m_ud — khối lượng thanh con lắc (kg)
    Lr: float = 0.27       # L_r  — chiều dài cánh tay quay ngang (m)
    l: float = 0.24        # L_ud — chiều dài thanh con lắc = khoảng cách tới khối điểm (m)
    Jr: float = 9.216e-4   # J_r  — quán tính cánh tay quay quanh trục đứng (kg·m²)
    Jp: float = 1.08e-2    # J_ud — quán tính con lắc quanh COM (kg·m²)
    g: float = 9.8         # gia tốc trọng trường (m/s²)
    b0: float = 0.001 * 180.0 / np.pi   # ζ_r quy đổi (N·m·s/rad) ≈ 0.0573
    b1: float = 1.0e-7 * 180.0 / np.pi  # ζ_v quy đổi (N·m·s/rad) ≈ 5.73e-6

    @property
    def J0(self) -> float:
        return self.Jr + self.m * self.Lr * self.Lr


def furuta_accelerations(
    theta: float,
    alpha: float,
    theta_dot: float,
    alpha_dot: float,
    tau: float,
    p: FurutaParams,
) -> np.ndarray:
    """Gia tốc (θ̈, α̈) từ Euler–Lagrange; coupling qua cosα, sinα.

    Input:
        - theta, alpha, theta_dot, alpha_dot: trạng thái [θ, α, θ̇, α̇]
        - tau: mô-men điều khiển trên cánh tay (N·m)
        - p: FurutaParams

    Output:
        - ndarray shape (2,): [θ̈, α̈]
    """
    m, Lr, l = p.m, p.Lr, p.l
    Jp, g, b0, b1 = p.Jp, p.g, p.b0, p.b1
    J0 = p.J0

    c = float(np.cos(alpha))
    s = float(np.sin(alpha))
    thd = float(theta_dot)
    ad = float(alpha_dot)

    m11 = J0 + m * l * l * s * s
    m12 = m * Lr * l * c
    m22 = Jp + m * l * l
    M = np.array([[m11, m12], [m12, m22]], dtype=float)

    rhs_theta = float(tau) - b0 * thd - 2.0 * m * l * l * s * c * thd * ad + m * Lr * l * s * ad * ad
    rhs_alpha = -b1 * ad + m * l * l * s * c * thd * thd + m * g * l * s
    rhs = np.array([rhs_theta, rhs_alpha], dtype=float)

    return np.linalg.solve(M, rhs)


def step_rk4(
    state: np.ndarray,
    tau: float,
    dt: float,
    p: FurutaParams,
) -> np.ndarray:
    """Một bước RK4 cho trạng thái [θ, α, θ̇, α̇].

    Input:
        - state: ndarray (4,) = [θ, α, θ̇, α̇]
        - tau: mô-men giữ không đổi trong bước (zero-order hold)
        - dt: bước thời gian (s)
        - p: FurutaParams

    Output:
        - ndarray (4,): trạng thái sau dt
    """
    s0 = np.asarray(state, dtype=float).ravel()

    def deriv(s: np.ndarray) -> np.ndarray:
        acc = furuta_accelerations(s[0], s[1], s[2], s[3], tau, p)
        return np.array([s[2], s[3], acc[0], acc[1]], dtype=float)

    k1 = deriv(s0)
    k2 = deriv(s0 + 0.5 * dt * k1)
    k3 = deriv(s0 + 0.5 * dt * k2)
    k4 = deriv(s0 + dt * k3)
    return s0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
