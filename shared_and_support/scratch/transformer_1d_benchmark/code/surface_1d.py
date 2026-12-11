"""
1D analytical free-energy surface for the TransformerPPO 1D benchmark.

Matches the DHAM1D manuscript benchmark (util.py apply_fes mode='multiwell',
corrected NEGATIVE-well sign as in claude/oracle1d_correct_exact_20260714):

  U(x) [kcal/mol] = amp  -  sum_i A_i * exp(-(x-x0_i)^2 / (2 sigma_i^2))  +  walls

with amp=6 kcal/mol, A_i = base_i * amp, and soft sigmoid walls (k=5, offset=0.4)
confining x to ~[0.6, 6.68].  Domain x in [0, 2*pi].  START x=2.0, TARGET x=5.2
(the biased end_state of the manuscript; unbiased target was 3.9).

Energies are stored in kJ/mol (kcal * 4.184) so that bias amplitudes are on the
SAME scale as the 2D surface.py (AMP_CEILING 8 / 20 kJ/mol carry over unchanged).
kBT = R*300 = 2.494 kJ/mol (= 0.5962 kcal/mol), identical to the 2D benchmark.

Pure numpy. Stateless. Positive Gaussian biases (amp>0) are repulsive.
"""
import numpy as np

KCAL = 4.184  # kJ per kcal

# ---- box / domain ----
BOX_LOW = 0.0
BOX_HIGH = 2.0 * np.pi          # 6.283...

# ---- multiwell params (verbatim from DHAM1D util.py, corrected negative wells) ----
_AMP_KCAL = 6.0
_BASE  = np.array([0.9, 0.3, 0.7, 1.0, 0.2, 0.4, 0.9, 0.9, 0.9])
_A_I   = _BASE * _AMP_KCAL * KCAL                     # well depths, kJ/mol
_X0_I  = np.array([1.12, 1.0, 3.0, 4.15, 4.0, 5.27, 4.75, 6.0, 1.0])
_SX_I  = np.array([0.5, 0.3, 0.4, 2.0, 0.9, 1.0, 0.3, 0.5, 0.5])
_BASELINE = _AMP_KCAL * KCAL                          # flat offset, kJ/mol

# ---- soft sigmoid walls, k=10, offset=1.0, max=100 kJ/mol ----
# (canonical corrected-oracle convention: walls pushed out to x=0 and x=2pi+1
#  so the left x~1 basin is a genuine deep trap, matching the manuscript's
#  rare-event unbiased MFPT ~3e5 for START 2.0 -> TARGET 5.2.)
_WALL_M = 100.0
_WALL_K = 10.0
_WALL_CL = 1.0 - 1.0                                  # left wall centre = 0.0
_WALL_CR = BOX_HIGH + 1.0                             # right wall centre = 7.283

# ---- endpoints ----
START = 2.0
TARGET = 5.2
TARGET_RADIUS = 0.2


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def background_U(x):
    """Background PES at scalar x, kJ/mol."""
    dx = x - _X0_I
    U = _BASELINE - np.sum(_A_I * np.exp(-(dx * dx) / (2.0 * _SX_I * _SX_I)))
    U += _WALL_M * _sig(-_WALL_K * (x - _WALL_CL))    # left wall
    U += _WALL_M * _sig(_WALL_K * (x - _WALL_CR))     # right wall
    return float(U)


def fes_F(x):
    """-d/dx of the multiwell part only (no walls), kJ/mol/x-unit."""
    dx = x - _X0_I
    e = np.exp(-(dx * dx) / (2.0 * _SX_I * _SX_I))
    # U = base - sum A e ;  dU/dx = sum A e (x-x0)/s^2 ;  F = -dU/dx
    return float(-np.sum(_A_I * e * dx / (_SX_I * _SX_I)))


def wall_F(x):
    """-d/dx of the confining walls only, kJ/mol/x-unit."""
    sL = _sig(-_WALL_K * (x - _WALL_CL))
    sR = _sig(_WALL_K * (x - _WALL_CR))
    return float(_WALL_K * _WALL_M * sL * (1.0 - sL) - _WALL_K * _WALL_M * sR * (1.0 - sR))


def background_F(x):
    """-dU/dx of background (wells + walls), kJ/mol/x-unit. Returns scalar Fx.

    A static reference bias V(x) = -c*(F_fes) cancels a fraction c of the FES,
    so total force under that bias = wall_F(x) + (1-c)*fes_F(x)  (walls kept).
    c=0 -> unbiased, c=1 -> free diffusion inside the walls (MFPT-optimal limit)."""
    return fes_F(x) + wall_F(x)


def bias_F(x, biases):
    """Sum of -grad of all positive 1D Gaussian biases.
    biases: list of (x0, amp_kj, sigma). amp>0 = repulsive (pushes away)."""
    Fx = 0.0
    for (x0, amp, sig) in biases:
        dx = x - x0
        e = amp * np.exp(-(dx * dx) / (2.0 * sig * sig))
        Fx += e * dx / (sig * sig)
    return Fx


def bias_U(x, biases):
    U = 0.0
    for (x0, amp, sig) in biases:
        dx = x - x0
        U += amp * np.exp(-(dx * dx) / (2.0 * sig * sig))
    return U
