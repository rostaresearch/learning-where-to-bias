"""
2D analytical potential energy surface for the TransformerPPO experiment.

Matches Arash's analytical_rel_20260617_v1/env_gaussian_2d.py background:
  - 9 negative-Gaussian wells
  - 1 elongated barrier (horizontal ridge at y ~ pi)
  - quadratic hard walls outside [BOX_LOW, BOX_HIGH]

Pure numpy. Stateless. Energies in kJ/mol, distances in nm.
"""
import numpy as np

# ---- box ----
BOX_LOW = 0.0
BOX_HIGH = 9.0
K_WALL = 1000.0  # kJ/mol/nm^2

# ---- well + barrier params (verbatim from env_gaussian_2d._multiwell_params) ----
_AMP_KJ = 10.0 * 4.184
_A_I  = np.array([0.9, 0.3, 0.5, 1.0, 0.2, 0.4, 0.9, 0.9, 0.9]) * _AMP_KJ
_X0_I = np.array([1.12, 1.0, 3.0, 4.15, 4.0, 5.27, 5.5, 6.0, 1.0])
_Y0_I = np.array([1.34, 2.25, 2.31, 3.62, 5.0, 4.14, 4.5, 1.52, 5.0])
_SX_I = np.array([0.5, 0.3, 0.4, 2.0, 0.9, 1.0, 0.3, 0.5, 0.5])
_SY_I = np.array([0.5, 0.3, 1.0, 0.8, 0.2, 0.3, 1.0, 0.6, 0.7])

_A_J  = np.array([0.3]) * _AMP_KJ
_X0_J = np.array([np.pi])
_Y0_J = np.array([np.pi])
_SX_J = np.array([3.0])
_SY_J = np.array([0.3])

START = np.array([5.0, 4.0])
TARGET = np.array([1.1, 1.4])
TARGET_RADIUS = 0.3  # slightly more lenient than the original 0.1


def background_U(x, y):
    """Background PES, kJ/mol."""
    U = _AMP_KJ
    dx = x - _X0_I; dy = y - _Y0_I
    U -= np.sum(_A_I * np.exp(-(dx*dx/(2*_SX_I*_SX_I) + dy*dy/(2*_SY_I*_SY_I))))
    dxj = x - _X0_J; dyj = y - _Y0_J
    U += np.sum(_A_J * np.exp(-(dxj*dxj/(2*_SX_J*_SX_J) + dyj*dyj/(2*_SY_J*_SY_J))))
    if x < BOX_LOW:  U += K_WALL * (BOX_LOW - x) ** 2
    if x > BOX_HIGH: U += K_WALL * (x - BOX_HIGH) ** 2
    if y < BOX_LOW:  U += K_WALL * (BOX_LOW - y) ** 2
    if y > BOX_HIGH: U += K_WALL * (y - BOX_HIGH) ** 2
    return float(U)


def background_F(x, y):
    """-grad of background potential, kJ/mol/nm. Returns (Fx, Fy)."""
    Fx = 0.0; Fy = 0.0
    # wells (negative gaussians: F = -grad U, U decreases toward center -> force pulls toward center)
    dx = x - _X0_I; dy = y - _Y0_I
    e = np.exp(-(dx*dx/(2*_SX_I*_SX_I) + dy*dy/(2*_SY_I*_SY_I)))
    Fx -= np.sum(_A_I * e * dx / (_SX_I * _SX_I))
    Fy -= np.sum(_A_I * e * dy / (_SY_I * _SY_I))
    # barrier
    dxj = x - _X0_J; dyj = y - _Y0_J
    ej = np.exp(-(dxj*dxj/(2*_SX_J*_SX_J) + dyj*dyj/(2*_SY_J*_SY_J)))
    Fx += np.sum(_A_J * ej * dxj / (_SX_J * _SX_J))
    Fy += np.sum(_A_J * ej * dyj / (_SY_J * _SY_J))
    # walls
    if x < BOX_LOW:  Fx += 2.0 * K_WALL * (BOX_LOW - x)
    if x > BOX_HIGH: Fx -= 2.0 * K_WALL * (x - BOX_HIGH)
    if y < BOX_LOW:  Fy += 2.0 * K_WALL * (BOX_LOW - y)
    if y > BOX_HIGH: Fy -= 2.0 * K_WALL * (y - BOX_HIGH)
    return float(Fx), float(Fy)


def bias_F(x, y, biases):
    """Sum of -grad of all positive 2D Gaussian biases.
    biases: list of (x0, y0, amp_kj, sigma).  amp > 0 = repulsive (pushes away).
    """
    Fx = 0.0; Fy = 0.0
    for (x0, y0, amp, sig) in biases:
        dx = x - x0; dy = y - y0
        e = amp * np.exp(-(dx*dx + dy*dy) / (2.0 * sig * sig))
        Fx += e * dx / (sig * sig)
        Fy += e * dy / (sig * sig)
    return Fx, Fy


def bias_U(x, y, biases):
    U = 0.0
    for (x0, y0, amp, sig) in biases:
        dx = x - x0; dy = y - y0
        U += amp * np.exp(-(dx*dx + dy*dy) / (2.0 * sig * sig))
    return U
