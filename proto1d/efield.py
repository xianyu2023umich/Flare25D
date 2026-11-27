"""
Parallel electric field E∥ acting on tier-2 electrons, and the current constraint that
determines it (E∥ as a Lagrange multiplier, one scalar per cell).

Force on an electron along +b: F = -e E (E in statV/cm, +s direction).  In (phat, xi):
  phat_dot = (-e E / m c) * xi ,   xi_dot = (-e E / m c) * (1 - xi^2) / phat
Explicit first-order upwind fluxes in p and xi.

Energy-consistent p-flux: the p-flux is scaled so that, per cell,
  sum_k Phi_{k+1/2} (eps_{k+1} - eps_k) = dt * (-e E) * sum_{open} v_k <xi>_j F_kj
i.e. the discrete energy gained equals E times the discrete current EXACTLY (apart from
p-boundary cells whose flux would leave the grid, which carry negligible content).
xi-fluxes are energy-neutral (labels depend on k only).

Current constraint: choose E per cell so that, AFTER the E step, the electron parallel
number flux  Gamma = sum_kj v_k <xi>_j F_kj  equals a target.  For fixed upwind direction
the update is linear in E, so the root is found exactly from two probes (E > 0, E < 0).
"""
import numpy as np
from grid import ME, C, QE, MEC2_KEV


class EField:
    def __init__(self, g):
        self.g = g
        self.pf = g.pe[1:-1]
        self.de = np.diff(g.eps)                               # keV
        # energy-consistency factors for the two upwind choices at each interior p face
        #   Phi = dt*pdot*F_up * p_f^2/Vp_up * kappa_up ,  kappa_up = MEC2 (v_up/c) Vp_up / (p_f^2 de)
        self.kap_lo = MEC2_KEV * (g.v[:-1] / C) * g.Vp[:-1] / (self.pf**2 * self.de)   # upwind = k
        self.kap_hi = MEC2_KEV * (g.v[1:] / C) * g.Vp[1:] / (self.pf**2 * self.de)     # upwind = k+1
        self.xf = g.xe[1:-1]

    def flux(self, F):
        """parallel electron number flux per cell (electrons / cm^2 / s along +s)"""
        g = self.g
        return np.einsum('ikj,k,j->i', F, g.v, g.xi1)

    def apply(self, F, E, dt):
        """Apply E (array per cell) for dt. Returns new F and energy gained per cell (keV/cm^3)."""
        g = self.g
        a = (-QE * E / (ME * C))[:, None, None]                  # phat/s per unit xi (per cell)
        pdot = a * g.xi1[None, None, :]                          # (i,1,J)
        # p fluxes at interior faces (i, K-1, J)
        Fk, Fk1 = F[:, :-1, :], F[:, 1:, :]
        up_lo = pdot > 0                                         # flux toward higher k uses F_k
        Phi_p = np.where(up_lo,
                         dt * pdot * self.pf[None, :, None]**2 / g.Vp[None, :-1, None] * self.kap_lo[None, :, None] * Fk,
                         dt * pdot * self.pf[None, :, None]**2 / g.Vp[None, 1:, None] * self.kap_hi[None, :, None] * Fk1)
        dW = np.einsum('ikj,k->i', Phi_p, self.de)
        # xi fluxes at interior xi faces (i, K, J-1), from the SAME starting state (unsplit,
        # so the update is exactly linear in E for a fixed upwind direction)
        xidot = a * (1.0 - self.xf[None, None, :]**2) / g.pc[None, :, None]
        Gj, Gj1 = F[:, :, :-1] / g.dxi[None, None, :-1], F[:, :, 1:] / g.dxi[None, None, 1:]
        Fn = F.copy()
        Fn[:, :-1, :] -= Phi_p
        Fn[:, 1:, :] += Phi_p
        Phi_x = dt * xidot * np.where(xidot > 0, Gj, Gj1)
        Fn[:, :, :-1] -= Phi_x
        Fn[:, :, 1:] += Phi_x
        return Fn, dW

    def solve(self, F, target, dt, Eprobe=1e-6):
        """E per cell such that flux(apply(F,E)) == target exactly (piecewise-linear in E)."""
        n = F.shape[0]
        G0 = self.flux(F)
        Ep = np.full(n, Eprobe)
        Gp = self.flux(self.apply(F, Ep, dt)[0])
        Gm = self.flux(self.apply(F, -Ep, dt)[0])
        sp = (Gp - G0) / Eprobe
        sm = (G0 - Gm) / Eprobe
        E = (target - G0) / sp
        neg = E < 0
        E[neg] = ((target - G0) / sm)[neg]
        return E
