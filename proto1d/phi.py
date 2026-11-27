"""
phi correction (1D field line): keep n_e equal to its target (n_i) to round-off by adding a
mobility-weighted correction flux at faces, applied as PURE TRANSPORT (no work, no heating).

Correction number flux through face f (cells L | R), positive toward +s:
    Q_f = -a_f (psi_R - psi_L),   a_f = A_f * M_f / ds_f
Cell balance (after all other operations, density n*):
    Q_{f+} - Q_{f-} = V_i (n*_i - n_target_i) / dt      ->  tridiagonal in psi
M = electron parallel step-mobility  n / (nu_e + 1/dt)  (constant factors cancel; in 1D only
electrons move along b; ions are frozen in this test).
Boundary faces: Dirichlet psi = 0 in the ghost cell -> the open ends can exchange correction
electrons with the outside (consistent with an open boundary).

Applied as a uniform shift of the UPWIND cell's whole distribution: content transferred
from the upwind cell in proportion to its F[k, j]  -> carries its own energy and shape.
"""
import numpy as np
from collisions import thomas


def phi_correct(N, fl, n_target, dt, nu):
    """N[i,k,j] content (number per cell); returns corrected N, and (number, energy-label
    content) that left through the two boundary faces as arrays of shape (K, J)."""
    V = fl.V
    ne = N.sum(axis=(1, 2)) / V
    M = ne / (nu + 1.0 / dt)                                   # per cell
    ns = len(V)
    # face coefficients: interior harmonic mean, boundary uses the end cell and half spacing
    dsc = np.diff(fl.sc)
    Mf = 2 * M[:-1] * M[1:] / (M[:-1] + M[1:])
    a_int = fl.Af[1:-1] * Mf / dsc
    a_L = fl.Af[0] * M[0] / (0.5 * fl.ds[0])
    a_R = fl.Af[-1] * M[-1] / (0.5 * fl.ds[-1])
    R = V * (ne - n_target) / dt
    di = np.zeros(ns); lo = np.zeros(ns); up = np.zeros(ns)
    di[:-1] += a_int; di[1:] += a_int
    di[0] += a_L; di[-1] += a_R
    lo[1:] = -a_int; up[:-1] = -a_int
    psi = thomas(lo, di, up, R)
    # face fluxes (number per time), positive toward +s
    Q = np.empty(ns + 1)
    Q[1:-1] = -a_int * (psi[1:] - psi[:-1])
    Q[0] = -a_L * (psi[0] - 0.0)
    Q[-1] = -a_R * (0.0 - psi[-1])
    shape = N / N.sum(axis=(1, 2))[:, None, None]             # distribution shape per cell
    Nn = N.copy()
    # interior faces: upwind cell gives its shape
    for f in range(1, ns):
        q = dt * Q[f]
        if q > 0:
            dN = q * shape[f - 1]
        else:
            dN = q * shape[f]                                  # q < 0: from right cell, negative
        Nn[f - 1] -= dN
        Nn[f] += dN
    # boundary faces: outflow takes the end cell's shape; inflow brings the end cell's shape
    # (zero-gradient ghost, consistent with the open boundary)
    outL = -dt * Q[0] * shape[0]          # number leaving through s=0 (if Q[0] < 0)
    outR = dt * Q[-1] * shape[-1]         # number leaving through s=L (if Q[-1] > 0)
    Nn[0] -= outL
    Nn[-1] -= outR
    return Nn, outL + outR
