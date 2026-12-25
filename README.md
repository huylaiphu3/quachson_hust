# Furuta Pendulum: Swing-Up and LQR Stabilization

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-%E2%89%A5%202.0-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-Riccati%20solver-8CAAE6?logo=scipy&logoColor=white)

A small, readable Python simulation of a **rotary inverted pendulum**. It starts with the pendulum hanging down, swings it up by pumping energy, then hands over to an LQR controller that balances it upright.

The physical parameters come from [Susanto et al. (2025)](https://doi.org/10.1016/j.rico.2025.100629). The full nonlinear dynamics are derived from the Lagrangian and integrated with RK4, using only NumPy, SciPy and Matplotlib.

![Pendulum angle, arm angle and control torque over 20 seconds](plot1_full_trajectory.png)

*Swing-up until 2.55 s (red dashed line), then LQR. The motor torque is limited to ±0.8 N·m throughout.*

## Quick start

```bash
git clone https://github.com/huylaiphu3/quachson_hust.git
cd quachson_hust
pip install "numpy>=2.0" scipy matplotlib
python3 run_simulation.py
```

The run takes a few seconds. It prints the model, gains and metrics (in Vietnamese) and regenerates the three `plot*.png` files.

## How it works

1. **Swing-up:** from hanging (α ≈ 180°), pump energy into the pendulum until it is within 20° of upright.
2. **Stabilization:** switch to LQR and hold the pendulum upright.
3. **Recovery:** if it falls more than 45° from upright, go back to swing-up.

The two thresholds differ on purpose: the gap stops the controller from chattering between modes.

### Model

The state is $[\theta, \alpha, \dot\theta, \dot\alpha]$, where $\theta$ is the arm angle and $\alpha$ is the pendulum angle measured from upright. The only input is the torque $\tau$ on the arm, so the system is underactuated.

```math
\begin{bmatrix} J_0 + m l^2 \sin^2\alpha & m L_r l \cos\alpha \\ m L_r l \cos\alpha & J_p + m l^2 \end{bmatrix}
\begin{bmatrix} \ddot\theta \\ \ddot\alpha \end{bmatrix}
=
\begin{bmatrix}
\tau - b_0\dot\theta - 2 m l^2 \sin\alpha\cos\alpha\,\dot\theta\dot\alpha + m L_r l \sin\alpha\,\dot\alpha^2 \\
-b_1\dot\alpha + m l^2 \sin\alpha\cos\alpha\,\dot\theta^2 + m g l \sin\alpha
\end{bmatrix}
```

with $J_0 = J_r + m L_r^2$. The full derivation is in the docstring of [`dynamics.py`](dynamics.py).

### Swing-up

The pendulum energy is defined to be zero at upright rest, and the controller drives it there while damping the arm:

```math
E = \tfrac12 (J_p + m l^2)\,\dot\alpha^2 + m g l(\cos\alpha - 1),
\qquad
\tau = k_{sw}\,E\,\mathrm{sign}(\dot\alpha\cos\alpha) - k_{arm}\,\dot\theta
```

A short kick breaks the symmetry when the pendulum is at rest.

### Stabilization

The model is linearized about $\alpha = 0$, where it has an unstable pole at +5.34. The gain comes from the continuous-time algebraic Riccati equation with $Q = \mathrm{diag}(0, 1, 0, 0)$ and $R = 1$:

```math
\tau = -Kx, \qquad K = \begin{bmatrix} 0 & -2.2216 & -0.1146 & -0.3677 \end{bmatrix}
```

## Results

Default run: 20 s with a 1 ms time step, starting at rest 0.57° away from hanging.

| Quantity | Value |
|---|---|
| Handover to LQR | 2.546 s |
| Pendulum angle at handover | +19.97° |
| Peak past upright | −4.53° |
| Time to stay within ±2° after handover | 1.05 s |
| RMS pendulum error after handover | 0.0284 rad (1.63°) |
| Peak torque | 0.8 N·m (at the limit) |

Starting offsets from −0.5 to +0.5 rad around hanging were also tried. All seven runs reached upright in 2.5–2.7 s and stayed there after a single handover.

| Stabilization | Energy and phase portrait |
|---|---|
| ![Response around the handover](plot2_stabilization.png) | ![Pendulum energy and phase portrait](plot3_energy_phase.png) |

## Project structure

| File | Purpose |
|---|---|
| [`dynamics.py`](dynamics.py) | Physical parameters, nonlinear equations of motion, RK4 step |
| [`controller_swingup.py`](controller_swingup.py) | Pendulum energy and the energy-pumping law |
| [`controller_lqr.py`](controller_lqr.py) | Discrete-time LQR helpers and the state-feedback law |
| [`pipeline.py`](pipeline.py) | Closed-loop simulation and mode switching |
| [`run_simulation.py`](run_simulation.py) | Linearization, continuous LQR, metrics and plots |

## Try your own controller

`simulate_pipeline` accepts any function that maps the state and previous torque to a new torque. For example, this swaps in the discrete-time LQR and adds measurement noise:

```python
import numpy as np
from controller_lqr import compute_lqr_gain, lqr_u_command
from dynamics import FurutaParams
from pipeline import simulate_pipeline

plant = FurutaParams()  # or FurutaParams(m=0.25, l=0.30)
K = compute_lqr_gain(0.001, plant, q_diag=(0, 1, 0, 0.1), r=1.0)

result = simulate_pipeline(
    plant,
    x0=np.array([0.0, np.pi + 0.01, 0.0, 0.0]),
    stabilizer=lambda state, prev_tau: lqr_u_command(state, K),
    alpha_switch=np.deg2rad(20),
    alpha_exit=np.deg2rad(45),
    u_max=0.8,
    dt=0.001,
    t_final=10.0,
    meas_noise_std=0.001,
)
print(np.rad2deg(result["x_wrap"][-1, 1]))  # final pendulum angle in degrees
```

## Scope and limitations

- **This is not an exact reproduction of the paper.** The paper drives the arm through a DC motor and uses a PD swing-up. Here the torque is applied directly and swing-up uses energy pumping, because the paper does not give all the motor parameters. Its fuzzy, LQG, extremum-seeking and sliding-mode controllers are not implemented.
- **The metrics table printed by the script is not a like-for-like comparison** with the paper, since the models and error definitions differ. Its `% OS` row also counts the initial 20° error, so it always shows about 100% here; use the peak past upright instead.
- **The arm angle is not regulated.** Its weight in $Q$ is zero, so the arm stops wherever balancing leaves it.
- **Simulation only.** Nothing here has been tested on hardware.

## Reference

E. Susanto, S. Sumaryo, M. F. Hassan, "LQR, LQG, Extremum Seeking and Sliding Mode controls combined with Fuzzy for a rotary inverted pendulum stabilization," *Results in Control and Optimization*, vol. 21, 100629, 2025. [doi:10.1016/j.rico.2025.100629](https://doi.org/10.1016/j.rico.2025.100629)

The copy of the paper in this repository is © 2025 The Authors, distributed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
