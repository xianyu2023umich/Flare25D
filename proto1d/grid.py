"""
Stage-0 prototype: grids and phase-space bookkeeping for tier-2 electrons in (s, p, xi).

Conventions (cgs, relativistic kinematics):
  p  : momentum magnitude in the plasma frame, stored as phat = p / (m_e c)
  xi : cos(pitch angle), cells on [-1, 1], symmetric about 0, finer near +-1
  State is the CELL CONTENT  F[s, k, j] = number of electrons per cm^3 of space
  in momentum cell (k, j).  Then n = sum_kj F, W = sum_kj eps_k F.
  Phase volume of momentum cell (k, j): 2 pi * Vp_k * dxi_j   (in phat^3 units)
  so the distribution function is f = F / (2 pi Vp_k dxi_j).
"""
import numpy as np

ME = 9.1093837e-28        # g
C = 2.99792458e10         # cm/s
MEC2_KEV = 510.99895      # keV
KEV = 1.602176634e-9      # erg
QE = 4.80320471e-10       # statC
KB = 1.380649e-16         # erg/K


def gamma(ph):
    return np.sqrt(1.0 + ph**2)


def eps_kev(ph):
    """kinetic energy in keV"""
    return MEC2_KEV * (gamma(ph) - 1.0)


def vel(ph):
    """speed in cm/s"""
    return C * ph / gamma(ph)


def phat_of_kev(E):
    g = 1.0 + E / MEC2_KEV
    return np.sqrt(g**2 - 1.0)


class MomentumGrid:
    """Finite-volume (p, xi) grid.  p: uniform in ln p.  xi: xi = sin(pi*eta/2), eta uniform."""

    def __init__(self, Emin_kev=1e-3, Emax_kev=3e4, dlnp=0.1, nxi=32, from_zero=False, maxwellian='label',
                 fine=None, ramp=0.4):
        """from_zero: the lowest bin is [0, p_1] instead of [p_min, p_1], so every electron has a
        bin (needed when E|| moves electrons down in energy: nothing may land below the grid).
        maxwellian: what 'a Maxwellian at T' means on this grid, used by EVERY piece of the code
        (initial states, the collisions' resting state, the streaming lookups and landing):
          'count' : the true number of electrons the curve exp(-eps/T) puts in each bin;
          'label' : the curve read at the bin label times the bin volume (default; Tests 1-17).
        fine: (E1_kev, E2_kev, dlnp_fine) - finer bins between E1 and E2 (the thermal tail, where bins
        must stay narrow compared with T); the step changes smoothly over 'ramp' in ln p on both sides."""
        pmin, pmax = phat_of_kev(Emin_kev), phat_of_kev(Emax_kev)
        if fine is None:
            nk = int(np.ceil(np.log(pmax / pmin) / dlnp))
            self.pe = pmin * np.exp(dlnp * np.arange(nk + 1))      # p edges
        else:
            E1, E2, df = fine
            a, b = np.log(phat_of_kev(E1)), np.log(phat_of_kev(E2))
            step = lambda x: dlnp - (dlnp - df) * 0.25 * (1 + np.tanh((x - a) / ramp * 2)) * (1 + np.tanh((b - x) / ramp * 2))
            x, xs = np.log(pmin), [np.log(pmin)]
            while x < np.log(pmax) - 1e-12:
                h = step(x + 0.5 * step(x))
                x = min(x + h, np.log(pmax)); xs.append(x)
            if len(xs) > 2 and xs[-1] - xs[-2] < 0.5 * step(xs[-2]):
                xs.pop(-2)                                           # no sliver bin at the top
            self.pe = np.exp(np.array(xs))
            nk = len(xs) - 1
        self.pc = np.sqrt(self.pe[1:] * self.pe[:-1])               # p centres (geometric)
        if from_zero:
            self.pe[0] = 0.0
            self.pc[0] = 0.75 * self.pe[1]                          # p^2-weighted mean p over [0, p_1]
        self.nk = nk
        self.Vp = (self.pe[1:]**3 - self.pe[:-1]**3) / 3.0          # int p^2 dp
        # fixed energy / speed LABELS: p^2-weighted cell averages (exact ledger uses these)
        self.eps = self._cell_avg(eps_kev)                           # keV
        self.v = self._cell_avg(vel)                                 # cm/s
        self.pv = self._cell_avg(lambda ph: ph * MEC2_KEV * vel(ph) / C)  # p*v in keV (for pressures)
        eta = np.linspace(-1.0, 1.0, nxi + 1)
        self.xe = np.sin(0.5 * np.pi * eta)                          # xi edges
        self.xe[0], self.xe[-1] = -1.0, 1.0
        self.xc = 0.5 * (self.xe[1:] + self.xe[:-1])
        self.dxi = np.diff(self.xe)
        self.nxi = nxi
        # xi-moments per cell (exact integrals of polynomials over the cell)
        self.xi1 = (self.xe[1:]**2 - self.xe[:-1]**2) / 2 / self.dxi             # <xi>
        self.xi2 = (self.xe[1:]**3 - self.xe[:-1]**3) / 3 / self.dxi             # <xi^2>
        self.maxwellian = maxwellian
        # quadrature inside each bin (weights p^2 dp / Vp, so they sum to 1 per bin)
        x, w = np.polynomial.legendre.leggauss(12)
        a, b = self.pe[:-1, None], self.pe[1:, None]
        self.qp = 0.5 * (b - a) * x[None, :] + 0.5 * (a + b)
        self.qw = 0.5 * (b - a) * w[None, :] * self.qp**2 / self.Vp[:, None]
        self.qde = eps_kev(self.qp) - self.eps[:, None]                 # energy offsets from the label

    def _cell_avg(self, g, nq=8):
        x, w = np.polynomial.legendre.leggauss(nq)
        a, b = self.pe[:-1, None], self.pe[1:, None]
        ph = 0.5 * (b - a) * x[None, :] + 0.5 * (a + b)
        return np.sum(w * g(ph) * ph**2, axis=1) * 0.5 * (b - a)[:, 0] / self.Vp

    # ---- moments of a content array F[..., k, j] ----
    def density(self, F):
        return F.sum(axis=(-1, -2))

    def energy(self, F):                      # keV / cm^3
        return np.einsum('...kj,k->...', F, self.eps)

    def par_flux(self, F):                    # electrons / cm^2 / s along +b
        return np.einsum('...kj,k,j->...', F, self.v, self.xi1)

    def pressures(self, F):                   # keV/cm^3 : P_par = <p v xi^2>, P_perp = <p v (1-xi^2)/2>
        Ppar = np.einsum('...kj,k,j->...', F, self.pv, self.xi2)
        Pperp = np.einsum('...kj,k,j->...', F, self.pv, 0.5 * (1.0 - self.xi2))
        return Ppar, Pperp

    # ---- the discrete Maxwellian (one definition for the whole code) ----
    def log_m(self, T):
        """log of m_k(T) = bin average of exp(-eps/T) (count) or exp(-eps_k/T) (label).
        T: scalar or array (...); returns (..., K)."""
        T = np.asarray(T, float)[..., None]
        if self.maxwellian == 'label':
            return -self.eps / T
        a = -self.qde / T[..., None]                                      # (..., K, nq)
        amax = a.max(-1)
        return -self.eps / T + amax + np.log(np.sum(self.qw * np.exp(a - amax[..., None]), -1))

    def xgap(self, T):
        """Resting-state ratio between neighbouring bins: m_k / m_{k+1} = exp(x_k).  (..., K-1)"""
        if self.maxwellian == 'label':
            return np.diff(self.eps) / np.asarray(T, float)[..., None]
        lm = self.log_m(T)
        return lm[..., :-1] - lm[..., 1:]

    def maxwellian_content(self, n, T_kev):
        """Discrete (Juttner) Maxwellian content, normalised so sum = n exactly."""
        lm = self.log_m(T_kev)
        w = self.Vp * np.exp(lm - lm.max())
        F = np.outer(w, self.dxi)
        return F * (n / F.sum())

    def mean_eps(self, T):
        lm = self.log_m(T)
        w = self.Vp * np.exp(lm - lm.max(-1, keepdims=True))
        return (w * self.eps).sum(-1) / w.sum(-1)

    def T_of(self, epsbar):
        """Temperature parameter of the discrete Maxwellian with mean (label) energy epsbar (per cell):
        the T for which this grid's Maxwellian has exactly that mean. Bisection in log T."""
        e = np.atleast_1d(np.asarray(epsbar, float))
        lo, hi = np.log(np.maximum(e / 30.0, 1e-8)), np.log(e * 3.0)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            up = self.mean_eps(np.exp(mid)) > e
            hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)
        return np.exp(0.5 * (lo + hi))
