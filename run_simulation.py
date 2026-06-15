"""Mô phỏng 2D: swing-up + LQR stabilization — so sánh với Susanto 2025.

Tái tạo Fig. 5 (swing-up trajectory), Fig. 15 (step response), Fig. 16 (α,θ trajectories).

Chạy:  python3 run_simulation.py
Output: terminal (bảng số liệu) + 3 file PNG (biểu đồ).
"""
from __future__ import annotations

import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve_continuous_are

from dynamics import FurutaParams
from controller_swingup import SwingUpParams, swingup_torque, pendulum_energy
from controller_lqr import lqr_u_command
from pipeline import simulate_pipeline, wrap_pi


# ═══════════════════════════════════════════════════════════════════════════════
#  LQR (continuous-time ARE)
# ═══════════════════════════════════════════════════════════════════════════════

def linearize_furuta(plant: FurutaParams):
    """Tuyến tính hoá Furuta quanh upright (α=0). Trả (A 4×4, B 4×1)."""
    m, Lr, l = plant.m, plant.Lr, plant.l
    Jp, g, b0, b1 = plant.Jp, plant.g, plant.b0, plant.b1
    J0 = plant.J0
    M = np.array([[J0, m * Lr * l], [m * Lr * l, Jp + m * l * l]])
    Mi = np.linalg.inv(M)
    mgl = m * g * l
    A = np.zeros((4, 4))
    A[0, 2] = 1.0;  A[1, 3] = 1.0
    A[2, 1] = Mi[0, 1] * mgl;  A[2, 2] = -Mi[0, 0] * b0;  A[2, 3] = -Mi[0, 1] * b1
    A[3, 1] = Mi[1, 1] * mgl;  A[3, 2] = -Mi[1, 0] * b0;  A[3, 3] = -Mi[1, 1] * b1
    B = np.array([[0.0], [0.0], [Mi[0, 0]], [Mi[1, 0]]])
    return A, B


def continuous_lqr_4d(A, B, q_diag, r):
    """LQR gain K (1×4) từ continuous ARE.  u = −K x."""
    Q = np.diag(np.array(q_diag, dtype=float))
    R = np.array([[float(r)]])
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return K, P


# ═══════════════════════════════════════════════════════════════════════════════
#  Print helpers
# ═══════════════════════════════════════════════════════════════════════════════

SEP = "─" * 68

def print_header(title: str):
    print(f"\n{'═' * 68}")
    print(f"  {title}")
    print(f"{'═' * 68}")


def print_table(headers: list[str], rows: list[list], col_widths: list[int] | None = None):
    if col_widths is None:
        col_widths = [max(len(h), max(len(str(r[i])) for r in rows)) + 2
                      for i, h in enumerate(headers)]
    hdr = "│".join(h.center(w) for h, w in zip(headers, col_widths))
    sep = "┼".join("─" * w for w in col_widths)
    print(f"│{hdr}│")
    print(f"│{sep}│")
    for row in rows:
        line = "│".join(str(c).center(w) for c, w in zip(row, col_widths))
        print(f"│{line}│")


# ═══════════════════════════════════════════════════════════════════════════════
#  Settling time utility
# ═══════════════════════════════════════════════════════════════════════════════

def settling_time(t_arr, signal, band_pct=2.0):
    """Thời gian để |signal| nằm trong ±band_pct% của max lần cuối."""
    final = signal[-1]
    band = band_pct / 100.0 * np.max(np.abs(signal))
    if band < 1e-12:
        band = np.deg2rad(0.5)
    for i in range(len(signal) - 1, -1, -1):
        if abs(signal[i] - final) > band:
            return t_arr[min(i + 1, len(t_arr) - 1)] - t_arr[0]
    return 0.0


def overshoot_pct(signal):
    """% overshoot so với giá trị cuối."""
    final = signal[-1]
    peak = np.max(np.abs(signal - final))
    ref = np.max(np.abs(signal))
    if ref < 1e-12:
        return 0.0
    return peak / ref * 100.0


def rise_time(t_arr, signal, low=0.1, high=0.9):
    """Thời gian từ 10% → 90% giá trị cuối."""
    s0, sf = signal[0], signal[-1]
    rng = sf - s0
    if abs(rng) < 1e-12:
        return 0.0
    lo_val = s0 + low * rng
    hi_val = s0 + high * rng
    t_lo = t_hi = None
    for i, v in enumerate(signal):
        if t_lo is None and ((rng > 0 and v >= lo_val) or (rng < 0 and v <= lo_val)):
            t_lo = t_arr[i]
        if t_hi is None and ((rng > 0 and v >= hi_val) or (rng < 0 and v <= hi_val)):
            t_hi = t_arr[i]
    if t_lo is not None and t_hi is not None:
        return t_hi - t_lo
    return float("nan")


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    wall_start = _time.perf_counter()
    plant = FurutaParams()
    dt = 0.001
    t_final = 20.0

    # ── 1. Bảng thông số vật lý (Table 1 bài báo) ───────────────────────────
    print_header("THÔNG SỐ VẬT LÝ  (Table 1 — Susanto 2025)")
    print_table(
        ["Ký hiệu", "Mô tả", "Giá trị"],
        [
            ["m_ud", "Khối lượng con lắc", f"{plant.m} kg"],
            ["L_ud", "Chiều dài con lắc", f"{plant.l} m"],
            ["L_r", "Chiều dài cánh tay", f"{plant.Lr} m"],
            ["J_ud", "Quán tính con lắc", f"{plant.Jp:.4e} kg·m²"],
            ["J_r", "Quán tính cánh tay", f"{plant.Jr:.4e} kg·m²"],
            ["g", "Gia tốc trọng trường", f"{plant.g} m/s²"],
            ["ζ_r", "Ma sát cánh tay", f"{plant.b0:.4f} N·m·s/rad"],
            ["ζ_v", "Ma sát con lắc", f"{plant.b1:.4e} N·m·s/rad"],
        ],
        [10, 24, 22],
    )

    # ── 2. Tuyến tính hoá + LQR ─────────────────────────────────────────────
    A, B = linearize_furuta(plant)
    eig_ol = np.linalg.eigvals(A)

    print_header("TUYẾN TÍNH HOÁ QUANH UPRIGHT  (α = 0)")
    print(f"\n  A (4×4):")
    for row in A:
        print(f"    [{', '.join(f'{v:12.5f}' for v in row)}]")
    print(f"\n  B (4×1): [{', '.join(f'{v:.4f}' for v in B.ravel())}]")
    print(f"\n  Open-loop eigenvalues:")
    for e in sorted(eig_ol, key=lambda x: x.real):
        print(f"    λ = {e.real:+.4f} {'+' if e.imag >= 0 else '-'} {abs(e.imag):.4f}j"
              f"  {'← UNSTABLE' if e.real > 0.01 else ''}")

    Q_lqr = (0.0, 1.0, 0.0, 0.0)
    R_lqr = 1.0
    K, P_are = continuous_lqr_4d(A, B, Q_lqr, R_lqr)
    eig_cl = np.linalg.eigvals(A - B @ K)

    print_header("LQR STABILIZATION  (Continuous-time ARE)")
    print(f"\n  Q = diag{Q_lqr}")
    print(f"  R = {R_lqr}")
    print(f"\n  K = [{', '.join(f'{v:.4f}' for v in K.ravel())}]")
    print(f"\n  P (Riccati solution):")
    for row in P_are:
        print(f"    [{', '.join(f'{v:10.6f}' for v in row)}]")
    print(f"\n  Closed-loop eigenvalues:")
    for e in sorted(eig_cl, key=lambda x: x.real):
        print(f"    λ = {e.real:+.4f} {'+' if e.imag >= 0 else '-'} {abs(e.imag):.4f}j")
    print(f"\n  Bài báo (2D): K = [2.3573, 1.0000], Ts = 0.184s")

    # ── 3. Swing-up parameters ───────────────────────────────────────────────
    sp = SwingUpParams(k_sw=30.0, kick=0.5, k_arm=0.4)

    print_header("SWING-UP PARAMETERS")
    print(f"\n  Phương pháp  : Bơm năng lượng Åström-Furuta (tương đương Eq.5-7)")
    print(f"  k_sw         : {sp.k_sw}   (energy pump gain)")
    print(f"  kick         : {sp.kick}  N·m  (perturbation torque)")
    print(f"  k_arm        : {sp.k_arm}   (arm velocity damping)")
    print(f"  Bài báo (PD) : τ ≈ −(3θ + 40θ̇) qua motor DC [Eq. 14]")

    # ── 4. Simulation ────────────────────────────────────────────────────────
    theta_ref = [0.0]

    def stabilizer(state_w, _prev):
        err = state_w.copy()
        err[0] -= theta_ref[0]
        return lqr_u_command(err, K)

    def stab_reset(hs):
        theta_ref[0] = hs[0]

    x0 = np.array([0.0, np.pi + 0.01, 0.0, 0.0])
    alpha_switch_deg = 20.0
    alpha_exit_deg = 45.0

    print_header("MÔ PHỎNG")
    print(f"\n  x₀ = [θ=0°, α={np.rad2deg(x0[1]):.1f}° (hanging), θ̇=0, α̇=0]")
    print(f"  α_switch     : ±{alpha_switch_deg}°  (→ stabilization)")
    print(f"  α_exit       : ±{alpha_exit_deg}°  (→ swing-up)")
    print(f"  u_max        : 0.8 N·m")
    print(f"  dt           : {dt*1000:.1f} ms")
    print(f"  t_final      : {t_final} s")
    print(f"\n  Đang chạy …", end="", flush=True)

    sim_start = _time.perf_counter()
    result = simulate_pipeline(
        plant, x0, stabilizer,
        alpha_switch=np.deg2rad(alpha_switch_deg),
        alpha_exit=np.deg2rad(alpha_exit_deg),
        sp=sp, u_max=0.8, dt=dt, t_final=t_final,
        stab_reset=stab_reset,
    )
    sim_time = _time.perf_counter() - sim_start
    print(f" xong ({sim_time:.1f}s wall-clock)")

    t = result["t"]
    X = result["x"]
    Xw = result["x_wrap"]
    U = result["u"]
    mode = result["mode"]
    si = result["switch_idx"]

    # ── 5. Kết quả swing-up ──────────────────────────────────────────────────
    print_header("KẾT QUẢ SWING-UP")
    if si >= 0:
        print(f"\n  Trạng thái lúc switch (t = {t[si]:.3f}s):")
        print(f"    θ       = {np.rad2deg(Xw[si, 0]):+.2f}°")
        print(f"    α_wrap  = {np.rad2deg(Xw[si, 1]):+.2f}°")
        print(f"    θ̇       = {np.rad2deg(Xw[si, 2]):+.2f}°/s")
        print(f"    α̇       = {np.rad2deg(Xw[si, 3]):+.2f}°/s")

        E_at_switch = pendulum_energy(Xw[si, 1], Xw[si, 3], plant)
        print(f"    E_pend  = {E_at_switch:.4f} J  (target: 0.0)")

        print(f"\n  So sánh thời gian swing-up:")
        print_table(
            ["", "Mô phỏng", "Bài báo"],
            [["t_switch", f"{t[si]:.3f} s", "3.028 s"]],
            [12, 12, 12],
        )
    else:
        print("\n  ✗ KHÔNG đạt được vùng stabilization trong 20s!")
        print("    Thử tăng k_sw hoặc u_max.")

    # ── 6. Metrics stabilization (Table 2) ───────────────────────────────────
    if si >= 0:
        alpha_stab = Xw[si:, 1]
        t_stab = t[si:] - t[si]
        err = alpha_stab

        rmse = np.sqrt(np.mean(err ** 2))
        itae = np.trapezoid(t_stab * np.abs(err), t_stab)
        iae = np.trapezoid(np.abs(err), t_stab)
        ise = np.trapezoid(err ** 2, t_stab)
        os_val = overshoot_pct(alpha_stab)
        ts_val = settling_time(t_stab, alpha_stab)
        tr_val = rise_time(t_stab, alpha_stab)

        print_header("PERFORMANCE METRICS  (cf. Table 2 — Susanto 2025)")
        print()
        print_table(
            ["Metric", "Mô phỏng (LQR 4D)", "Bài báo LQR", "Bài báo Fuzzy LQR"],
            [
                ["ITAE",      f"{itae:.4f}",           "130.4",    "5.739"],
                ["IAE",       f"{iae:.4f}",             "679.6",    "650.9"],
                ["ISE",       f"{ise:.6f}",             "638",      "638.6"],
                ["RMSE",      f"{rmse:.6f} rad",        "4.33×10²", "4.475×10²"],
                ["% OS",      f"{os_val:.2f}%",         "2.279%",   "1.15%"],
                ["Ts (2%)",   f"{ts_val:.3f} s",        "0.855 s",  "0.854 s"],
                ["Tr (10-90%)", f"{tr_val:.4f} s",      "—",        "—"],
            ],
            [14, 20, 14, 18],
        )
        print(f"\n  Ghi chú: bài báo dùng hệ 2D + motor DC; mô phỏng dùng hệ 4D direct torque.")
        print(f"  Metrics bài báo tính trên cả θ+α (20s); metrics ở đây chỉ trên α (stabilization).")

        # ── Max/Min/Mean values ──────────────────────────────────────────────
        print(f"\n  {SEP}")
        print(f"  Thống kê α trong giai đoạn stabilization:")
        print(f"    α_max   = {np.rad2deg(np.max(alpha_stab)):+.3f}°")
        print(f"    α_min   = {np.rad2deg(np.min(alpha_stab)):+.3f}°")
        print(f"    α_mean  = {np.rad2deg(np.mean(alpha_stab)):+.6f}°")
        print(f"    α_std   = {np.rad2deg(np.std(alpha_stab)):.6f}°")
        print(f"\n  Thống kê torque toàn bộ mô phỏng:")
        print(f"    τ_max   = {np.max(U):+.4f} N·m")
        print(f"    τ_min   = {np.min(U):+.4f} N·m")
        print(f"    τ_rms   = {np.sqrt(np.mean(U**2)):.4f} N·m")
        print(f"    τ_mean  = {np.mean(np.abs(U)):.4f} N·m")

    # ══════════════════════════════════════════════════════════════════════════
    #  PLOTS
    # ══════════════════════════════════════════════════════════════════════════
    print_header("BIỂU ĐỒ")

    # ── Plot 1: Full 20s trajectory (cf. Fig. 5) ─────────────────────────────
    fig1, axes1 = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
    fig1.suptitle("Swing-up + LQR Stabilization  (cf. Fig. 5 — Susanto 2025)",
                  fontsize=13, fontweight="bold")

    # α raw
    ax = axes1[0]
    ax.plot(t, np.rad2deg(X[:, 1]), "b-", lw=0.7, label="α (raw)")
    ax.axhline(0, color="k", ls=":", alpha=0.2, label="upright (0°)")
    ax.axhline(180, color="gray", ls=":", alpha=0.2, label="hanging (180°)")
    if si >= 0:
        ax.axvline(t[si], color="r", ls="--", lw=1, alpha=0.7,
                   label=f"switch at {t[si]:.2f}s")
    ax.set_ylabel("α (degree)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Pendulum angle α  (0° = upright, ±180° = hanging)")
    ax.grid(True, alpha=0.3)

    # α wrapped
    ax = axes1[1]
    ax.plot(t, np.rad2deg(Xw[:, 1]), "b-", lw=0.7)
    ax.axhline(0, color="k", ls=":", alpha=0.2)
    ax.fill_between(t, -alpha_switch_deg, alpha_switch_deg,
                    color="green", alpha=0.08, label=f"±{alpha_switch_deg}° zone")
    if si >= 0:
        ax.axvline(t[si], color="r", ls="--", lw=1, alpha=0.7)
    ax.set_ylabel("α wrapped (°)")
    ax.set_title("Pendulum angle α wrapped [−180°, 180°]")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # θ
    ax = axes1[2]
    ax.plot(t, np.rad2deg(X[:, 0]), "r-", lw=0.7)
    if si >= 0:
        ax.axvline(t[si], color="r", ls="--", lw=1, alpha=0.7)
    ax.set_ylabel("θ (degree)")
    ax.set_title("Arm angle θ")
    ax.grid(True, alpha=0.3)

    # τ
    ax = axes1[3]
    colors = np.where(mode == 0, "C2", "C0")
    ax.scatter(t[::10], U[::10], c=colors[::10], s=0.3, alpha=0.5)
    ax.axhline(0, color="k", ls=":", alpha=0.2)
    ax.axhline(0.8, color="gray", ls="--", lw=0.5, alpha=0.5, label="u_max")
    ax.axhline(-0.8, color="gray", ls="--", lw=0.5, alpha=0.5)
    if si >= 0:
        ax.axvline(t[si], color="r", ls="--", lw=1, alpha=0.7)
    ax.set_ylabel("τ (N·m)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Control torque  (green=swing-up, blue=stabilization)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    for ax in axes1:
        if si >= 0:
            ax.axvspan(t[si], t[-1], color="lightblue", alpha=0.06)

    plt.tight_layout()
    fig1.savefig("plot1_full_trajectory.png", dpi=150, bbox_inches="tight")
    print("\n  [1] plot1_full_trajectory.png  — Full 20s (α, α_wrap, θ, τ)")

    # ── Plot 2: Stabilization zoom (cf. Fig. 15) ────────────────────────────
    if si >= 0:
        fig2, axes2 = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        fig2.suptitle("Stabilization Phase — LQR Response  (cf. Fig. 15-16)",
                      fontsize=13, fontweight="bold")

        i0 = max(0, si - int(0.3 / dt))
        i1 = min(len(t), si + int(5.0 / dt))
        tt = t[i0:i1]

        # α response
        ax = axes2[0]
        ax.plot(tt, np.rad2deg(Xw[i0:i1, 1]), "b-", lw=1.2, label="α (LQR)")
        ax.axhline(0, color="k", ls=":", alpha=0.3, label="target 0°")
        ax.axvline(t[si], color="r", ls="--", lw=0.8, alpha=0.6, label=f"switch")
        ax.fill_between(tt, -2, 2, color="green", alpha=0.05, label="±2° band")
        ax.set_ylabel("α (degree)")
        ax.set_title("α step response  (bài báo: Ts = 0.184s LQR, 1.53s LQG)")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)

        # θ relative
        ax = axes2[1]
        theta_rel = np.rad2deg(Xw[i0:i1, 0]) - np.rad2deg(theta_ref[0])
        ax.plot(tt, theta_rel, "r-", lw=1.2, label="θ − θ_ref")
        ax.axhline(0, color="k", ls=":", alpha=0.3)
        ax.axvline(t[si], color="r", ls="--", lw=0.8, alpha=0.6)
        ax.set_ylabel("θ − θ_ref (°)")
        ax.set_title("Arm angle relative to handoff point")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # τ
        ax = axes2[2]
        ax.plot(tt, U[i0:i1], "g-", lw=1)
        ax.axhline(0, color="k", ls=":", alpha=0.2)
        ax.axvline(t[si], color="r", ls="--", lw=0.8, alpha=0.6)
        ax.set_ylabel("τ (N·m)")
        ax.set_xlabel("Time (s)")
        ax.set_title("Control torque during stabilization")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fig2.savefig("plot2_stabilization.png", dpi=150, bbox_inches="tight")
        print("  [2] plot2_stabilization.png  — Zoom stabilization (α, θ_rel, τ)")

    # ── Plot 3: Energy + Phase portrait ──────────────────────────────────────
    fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
    fig3.suptitle("Energy & Phase Portrait", fontsize=13, fontweight="bold")

    # Energy
    ax = axes3[0]
    E_pend = np.array([pendulum_energy(Xw[i, 1], Xw[i, 3], plant) for i in range(len(t))])
    ax.plot(t, E_pend, "purple", lw=0.7)
    ax.axhline(0, color="k", ls=":", alpha=0.3, label="E = 0 (upright)")
    ax.axhline(-2 * plant.m * plant.g * plant.l, color="gray", ls=":",
               alpha=0.3, label=f"E = {-2*plant.m*plant.g*plant.l:.3f} (hanging)")
    if si >= 0:
        ax.axvline(t[si], color="r", ls="--", lw=0.8, alpha=0.6, label="switch")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("E (J)")
    ax.set_title("Pendulum Energy  (Eq. 5)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Phase portrait (α, α̇) — swing-up only
    ax = axes3[1]
    if si is not None and si > 0:
        n_swing = si
    else:
        n_swing = len(t)
    ax.plot(np.rad2deg(Xw[:n_swing, 1]), np.rad2deg(Xw[:n_swing, 3]),
            "b-", lw=0.4, alpha=0.7, label="swing-up")
    if si >= 0:
        ax.plot(np.rad2deg(Xw[si:, 1]), np.rad2deg(Xw[si:, 3]),
                "r-", lw=0.5, alpha=0.7, label="stabilization")
        ax.plot(np.rad2deg(Xw[si, 1]), np.rad2deg(Xw[si, 3]),
                "ko", ms=5, label="switch point")
    ax.plot(0, 0, "r*", ms=10, label="target (upright)")
    ax.set_xlabel("α (degree)")
    ax.set_ylabel("α̇ (degree/s)")
    ax.set_title("Phase Portrait (α, α̇)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig3.savefig("plot3_energy_phase.png", dpi=150, bbox_inches="tight")
    print("  [3] plot3_energy_phase.png   — Energy curve + Phase portrait")

    # ── Summary ──────────────────────────────────────────────────────────────
    wall_total = _time.perf_counter() - wall_start
    print(f"\n{'═' * 68}")
    print(f"  Tổng thời gian: {wall_total:.1f}s  (mô phỏng: {sim_time:.1f}s)")
    print(f"  Mở file:  open plot1_full_trajectory.png plot2_stabilization.png plot3_energy_phase.png")
    print(f"{'═' * 68}\n")


if __name__ == "__main__":
    main()
