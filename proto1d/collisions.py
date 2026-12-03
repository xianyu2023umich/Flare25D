"""
Collision operator for tier-2 electrons on the (p, xi) grid.

Two pieces, applied implicitly (backward Euler), operator-split:

1. Energy relaxation (drag + energy diffusion), a p-flux in every xi column:
     J = -D(p) [ df/dp + (v/T) dE/dp-weighted f ]   with equilibrium f ~ exp(-eps/T)  (Juttner)
   Discretised with Scharfetter-Gummel exponential fitting:
     Phi_{k+1/2} = (p^2 D / dp)_{k+1/2} [ B(x) F_k / Vp_k - B(-x) F_{k+1} / Vp_{k+1} ],
     x = (eps_{k+1} - eps_k) / T,   B(x) = x / (e^x - 1)
   * the discrete Maxwellian  F_k ~ Vp_k exp(-eps_k / T)  is an EXACT equilibrium
   * large x (tail) reduces to upwind drag; no overflow
   * zero-flux end faces -> number exactly conserved; M-matrix -> positivity
   * T is chosen by a scalar root-find so that the discrete energy sum_k eps_k F_k is
     EXACTLY unchanged by the step (self-consistent e-e relaxation)

2. Pitch-angle scattering, a xi-flux in every p row:
     Phi_{j+1/2} = (nu_D/2) (1 - xi_{j+1/2}^2) / dxi_c [ F_j/dxi_j - F_{j+1}/dxi_{j+1} ]
   * isotropic content (F ~ dxi) is an exact equilibrium
   * energy-neutral exactly (eps depends only on k); number exactly conserved

3. Electron-ion energy exchange (ei_step_b), a p-flux like 1. but against a Maxwellian proton
   background at the END-OF-STEP ion temperature T* (backward Euler in both species):
     J = -D_ei(p) [ df/dp + (dE/dp) f / T* ],   D_ei = (m_e/m_p) nu_D^ei(v) m_e T*   (v >> v_ti),
     nu_D^ei = 4 pi n_i e^4 lnL / (p^2 v)   (Lorentz deflection rate on Z = 1 ions)
   For Maxwellian electrons this gives exactly Braginskii's  Q_ei = 3 (m_e/m_p) n (T_e - T_i)/tau_e.
   Same Scharfetter-Gummel discretisation, so the discrete Maxwellian at T* is an exact equilibrium.
   T* is root-found so that T* = T_i after the step (ions lose exactly what electrons gain):
   unconditionally stable, no overshoot, T_i > 0, and the stiff limit lands on the common T.
   The energy given to the ions is not booked separately: eps_i comes from subtraction.
   USE energy_ei_step_b / step_ei_b (e-e and e-i fluxes in ONE implicit solve, temperatures T_ee and
   T* from nested exact roots). ei_step_b alone (split after e-e) is kept only for comparison: it
   loses 10-30% of the exchange because the rate is set by slow electrons, where it is stiff (Test 12).

4. Physical pitch-angle (deflection) rate, used whenever ions are present (step_ei_b):
     nu_D = nu_D^ee + nu_D^ei,  A = 4 pi n e^4 lnL,
     nu_D^ei = A n_i/(p^2 v)                              (Lorentz, Z = 1 protons, at rest)
     nu_D^ee = A n_e/(p^2 v) [erf(x) - G(x)],  x = v/v_Te  (Chandrasekhar, Maxwellian field electrons)
5. Physical e-e energy relaxation (rates='physical', the default since Test 14):
     D_pp = A n_e G(x)/v  (Maxwellian field electrons at the moment T), times a stopping-power factor
     kappa (phased in by 1 - B(d_eps/T)) so the discrete tail drag gives exactly dE/dt = -A n/(m v);
     slowing-down within 1% of Spitzer for E >= 3T at dlnp = 0.025-0.1.
   rates='model' restores the model rate below, with which Tests 1-11 were run. As a rate it was poor:
   0.1-0.6x nu_D^ee at thermal speeds, 1.9x too large at 300 keV (v^3 instead of p^2 v), and its
   slowing-down was 0.73-0.85x Spitzer below 100 keV.

6. Momentum restoring (momentum=True, default since Test 20): e-e collisions conserve the electrons'
   total momentum, but the two steps above relax each speed shell / pitch column toward a Maxwellian
   AT REST, which drags the whole electron fluid like an extra ion population (sigma = 0.5 Spitzer).
   After each step, the e-e share of the momentum change is given back with the shape
       h_kj = w(v_k) v_k N_k <xi>_j dxi_j      (N_k: electrons in speed shell k; w: nu_D^ee or nu_s^ee)
   (the standard model field-particle term ~ nu v_par f_M). h is odd in xi, so it carries no number
   and no energy: exact momentum by one linear scalar per cell, number and energy stay exact.
   The pitch step restores only the e-e share nu_D^ee/nu_D of each speed row's loss (e-i collisions
   really do remove momentum). Momentum of bin (k, j): p(eps_k) <xi>_j.

Collision frequency (model, Coulomb-like):  nu(v) = nu0 * vT^3 / (v^3 + vT^3),
nu0 = 2.91e-6 n lnL T_eV^(-3/2)  (NRL electron rate), vT = sqrt(2T/m).
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf
from grid import MEC2_KEV, C, gamma, vel, eps_kev, ME, QE, KEV, phat_of_kev

MP = 1.67262192e-24       # proton mass, g (ions: protons, Z = 1)


def thomas(lo, di, up, rhs):
    """Batched tridiagonal solve along the last axis. lo[...,0] and up[...,-1] are ignored."""
    n = di.shape[-1]
    cp = np.empty_like(rhs)
    dp = np.empty_like(rhs)
    lo, di, up = np.broadcast_to(lo, rhs.shape), np.broadcast_to(di, rhs.shape), np.broadcast_to(up, rhs.shape)
    cp[..., 0] = up[..., 0] / di[..., 0]
    dp[..., 0] = rhs[..., 0] / di[..., 0]
    for i in range(1, n):
        m = di[..., i] - lo[..., i] * cp[..., i - 1]
        cp[..., i] = up[..., i] / m
        dp[..., i] = (rhs[..., i] - lo[..., i] * dp[..., i - 1]) / m
    x = np.empty_like(rhs)
    x[..., -1] = dp[..., -1]
    for i in range(n - 2, -1, -1):
        x[..., i] = dp[..., i] - cp[..., i] * x[..., i + 1]
    return x


def bern(x):
    """B(x) = x/(e^x - 1), stable; B(0)=1."""
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    small = np.abs(x) < 1e-8
    xs = x[~small]
    with np.errstate(over='ignore'):
        out[~small] = xs / np.expm1(xs)
    out[small] = 1.0 - 0.5 * x[small]
    return out


def chandra(x):
    """erf(x) and the Chandrasekhar function G(x) = [erf x - x erf'(x)]/(2x^2), stable at small x."""
    xs = np.maximum(x, 1e-300)
    ef = erf(xs)
    with np.errstate(over='ignore', invalid='ignore'):
        G = np.where(x > 1e-3, (ef - 2.0 * xs / np.sqrt(np.pi) * np.exp(-xs * xs)) / (2.0 * xs * xs),
                     2.0 * xs / (3.0 * np.sqrt(np.pi)))
    return ef, G


class Collisions:
    def __init__(self, g, lnL=20.0, rates='physical', momentum=True, mshape='kernel'):
        self.rates = rates
        self.momentum = momentum                 # restore the e-e momentum change (item 6)
        self.mshape = mshape                     # e-e momentum return: 'kernel' (exact field-particle term, default since Test 27; the split
                                                 # steps fall back to 'nus'), 'nus' (fixed shape nu_s^ee) or 'nuD' (nu_D^ee)
        self.pk = phat_of_kev(g.eps)             # momentum of each energy label (phat)                       # 'physical' (default) or 'model' (Tests 1-11 as run)
        self.g = g
        self.lnL = lnL
        self.pf = g.pe[1:-1]                     # interior p faces
        self.dpc = np.diff(g.pc)                 # centre-to-centre spacing
        self.de = np.diff(g.eps)                 # label differences (keV)
        self.vf = vel(self.pf)
        self.gf = gamma(self.pf)
        xf = g.xe[1:-1]
        self.xfac = (1.0 - xf**2) / np.diff(g.xc)  # (1 - xi^2)/dxi_c at interior xi faces
        # Stopping-power consistency (physical rates): in the tail (x = d_eps/T >> 1) the SG flux is
        # upwind drag and a particle in cell k+1 loses d_eps at rate coef/V_{k+1} * d_eps/T, where
        # coef = p_f^2 D_f / dp_c. Physical: D(p) v^2 / T at the cell's own p. Their ratio is a pure
        # geometry factor once D's v-dependence in the tail (D ~ T/(m v^3), i.e. G -> T/(m v^2)) is used:
        #   kappa_f = D_tail(v_{k+1}) v_{k+1}^2 dp_c V_{k+1} / (p_f^2 D_tail(v_f) d_eps^2),  D_tail ~ 1/v^3.
        # It only rescales the face coefficient: equilibrium, number and energy stay exact. It removes a
        # first-order (~1.1 dlnp) deficit of the beam energy-loss rate at > 30 keV.
        vc1 = g.v[1:]
        self.kappa = (self.vf**3 / vc1**3) * (MEC2_KEV * vc1 / C)**2 * self.dpc * g.Vp[1:] / (self.pf**2 * self.de**2)

    def nu(self, n, T_kev, v):
        T_ev = 1e3 * T_kev
        nu0 = 2.91e-6 * n * self.lnL * T_ev**-1.5
        vT = np.sqrt(2.0 * T_kev / MEC2_KEV) * C
        return nu0 * vT**3 / (v**3 + vT**3)

    def D_ee(self, n, Tf, T, vf, gf):
        """e-e energy-diffusion coefficient at p faces, phat^2/s, for operator temperature T.
        physical: D_pp = A n_e G(x)/v (Maxwellian field electrons at Tf, x = v/v_Tf, A = 4 pi e^4 lnL);
                  gives the drag dp/dt = -D_pp v/T -> -A n/(m v^2) for fast electrons (cold-target loss).
        model   : nu(v) gamma T / (m c^2) with the model nu (Tests 1-11 as originally run)."""
        if self.rates == 'model':
            return self.nu(n, Tf, vf) * gf * T / MEC2_KEV
        # stopping-power correction kappa, phased in where the SG flux is upwind drag (x = d_eps/T >> 1)
        Ta = np.asarray(T, float)
        xl = self.de / Ta if Ta.ndim == 0 else self.de[None, :] / Ta
        w = 1.0 - bern(xl)
        # In the tail the drag rate is coef * x (x = the resting-state gap between bins). kappa was
        # calibrated for x = d_eps/T; with the bin-count Maxwellian the gap is g.xgap(T), so rescale
        # by (d_eps/T)/xgap to keep the physical stopping power (r = 1 for the label Maxwellian).
        xg = self.g.xgap(Ta) if Ta.ndim == 0 else self.g.xgap(Ta.reshape(-1)).reshape(xl.shape)
        r = xl / xg
        return self._Dpp(n, Tf, vf) * (1.0 + (self.kappa * r - 1.0) * w)

    def _Dpp(self, n, Tf, v):
        _, G = chandra(v / np.sqrt(2.0 * Tf * KEV / ME))
        return 4.0 * np.pi * QE**4 * self.lnL * n * G / (v * (ME * C)**2)

    def nuD_e(self, n, Tf, ph, v, ni=0.0):
        """Deflection rate used for xi-scattering: physical (ee [+ ei]) or the model."""
        if self.rates == 'model' and np.all(np.asarray(ni) == 0):
            return self.nu(n, Tf, v)
        return self.nuD_phys(n, Tf, ni, ph, v)

    # ---------- energy relaxation in one spatial cell: F[k, j] ----------
    def _energy_solve(self, F, n, T, Tnu, dt):
        g = self.g
        D = self.D_ee(n, Tnu, T, self.vf, self.gf)             # phat^2 / s
        coef = self.pf**2 * D / self.dpc
        x = self.g.xgap(T)                                     # resting state: the grid's Maxwellian
        A = coef * bern(x) / g.Vp[:-1]                         # out of k   (k -> k+1)
        Bm = coef * bern(-x) / g.Vp[1:]                        # out of k+1 (k+1 -> k)
        K = g.nk
        lo = np.zeros(K); di = np.ones(K); up = np.zeros(K)
        di[:-1] += dt * A
        di[1:] += dt * Bm
        lo[1:] = -dt * A
        up[:-1] = -dt * Bm
        # solve along k for every xi column: put k last
        Fs = thomas(lo, di, up, F.T).T
        # re-apply as an explicit flux divergence with the implicit state -> exact telescoping
        Phi = A[:, None] * Fs[:-1] - Bm[:, None] * Fs[1:]       # flux k -> k+1, (K-1, J)
        Fn = F.copy()
        Fn[:-1] -= dt * Phi
        Fn[1:] += dt * Phi
        return Fn

    def energy_step(self, F, dt):
        g = self.g
        n = F.sum()
        W0 = np.dot(g.eps, F.sum(axis=1))
        Tguess = max(2.0 / 3.0 * W0 / n, 1e-6)
        Tnu = Tguess                                          # frequency evaluated at current T

        def resid(T):
            Fn = self._energy_solve(F, n, T, Tnu, dt)
            return (np.dot(g.eps, Fn.sum(axis=1)) - W0) / W0

        a, b = 0.5 * Tguess, 2.0 * Tguess
        while resid(a) > 0: a *= 0.5
        while resid(b) < 0: b *= 2.0
        T = brentq(resid, a, b, xtol=1e-16 * Tguess, rtol=1e-15, maxiter=200)
        return self._energy_solve(F, n, T, Tnu, dt), T

    # ---------- pitch-angle scattering in one spatial cell ----------
    def pitch_step(self, F, dt, Tnu):
        g = self.g
        n = F.sum()
        nuD = self.nuD_e(n, Tnu, g.pc, g.v)                    # per p row
        c = 0.5 * nuD[:, None] * self.xfac[None, :]           # (k, interior xi faces)
        a = c / g.dxi[None, :-1]                              # out of j
        b = c / g.dxi[None, 1:]                               # out of j+1
        J = g.nxi
        lo = np.zeros((g.nk, J)); di = np.ones((g.nk, J)); up = np.zeros((g.nk, J))
        di[:, :-1] += dt * a
        di[:, 1:] += dt * b
        lo[:, 1:] = -dt * a
        up[:, :-1] = -dt * b
        Fs = thomas(lo, di, up, F)
        Phi = a * Fs[:, :-1] - b * Fs[:, 1:]                    # flux j -> j+1, (K, J-1)
        Fn = F.copy()
        Fn[:, :-1] -= dt * Phi
        Fn[:, 1:] += dt * Phi
        return Fn

    def step(self, F, dt):
        """One collision step for one spatial cell F[k, j]. Returns new F and operator T."""
        F1, T = self.energy_step(F, dt)
        F2 = self.pitch_step(F1, dt, T)
        return F2, T

    # ================= batched over spatial cells: F[i, k, j] =================
    def _energy_solve_b(self, F, n, T, Tnu, dt):
        g = self.g
        D = self.D_ee(n[:, None], Tnu[:, None], T[:, None], self.vf[None, :], self.gf[None, :])  # (ns, K-1)
        coef = self.pf[None, :]**2 * D / self.dpc[None, :]
        x = self.g.xgap(T)                               # resting state: the grid's Maxwellian
        A = coef * bern(x) / g.Vp[None, :-1]
        Bm = coef * bern(-x) / g.Vp[None, 1:]
        ns, K = F.shape[0], g.nk
        lo = np.zeros((ns, K)); di = np.ones((ns, K)); up = np.zeros((ns, K))
        di[:, :-1] += dt * A
        di[:, 1:] += dt * Bm
        lo[:, 1:] = -dt * A
        up[:, :-1] = -dt * Bm
        Fs = thomas(lo[:, None, :], di[:, None, :], up[:, None, :], np.swapaxes(F, 1, 2))
        Fs = np.swapaxes(Fs, 1, 2)                                              # (ns, K, J)
        Phi = A[:, :, None] * Fs[:, :-1] - Bm[:, :, None] * Fs[:, 1:]
        Fn = F.copy()
        Fn[:, :-1] -= dt * Phi
        Fn[:, 1:] += dt * Phi
        return Fn

    def energy_step_b(self, F, dt, tol=1e-15, maxit=60):
        """Batched energy relaxation; per-cell operator T found by a vectorised secant
        iteration so that each cell's discrete energy is unchanged."""
        g = self.g
        n = F.sum(axis=(1, 2))
        W0 = np.einsum('ikj,k->i', F, g.eps)
        Tg = np.maximum(2.0 / 3.0 * W0 / n, 1e-6)
        Tnu = Tg.copy()

        def resid(T):
            Fn = self._energy_solve_b(F, n, T, Tnu, dt)
            return (np.einsum('ikj,k->i', Fn, g.eps) - W0) / W0, Fn

        # The relaxed energy increases monotonically with the operator temperature: bracket the
        # root per cell, narrow it with Illinois (safeguarded false position), then return the
        # CONVEX COMBINATION of the two bracket solutions that has exactly the initial energy.
        # Energy is linear in F, so this is exact to round-off even where the stiff solve's own
        # round-off (~eps * nu dt) makes the residual noisy; number and positivity are kept.
        Ta, Tb = Tg * 0.9, Tg * 1.1
        ra, Fa = resid(Ta); rb, Fb = resid(Tb)
        for _ in range(60):                                         # expand until bracketed
            lo_bad, hi_bad = ra > 0, rb < 0
            if not (lo_bad.any() or hi_bad.any()):
                break
            Ta = np.where(lo_bad, Ta * 0.5, Ta); Tb = np.where(hi_bad, Tb * 2.0, Tb)
            ra2, Fa2 = resid(Ta); rb2, Fb2 = resid(Tb)
            ra = np.where(lo_bad, ra2, ra); rb = np.where(hi_bad, rb2, rb)
            Fa = np.where(lo_bad[:, None, None], Fa2, Fa); Fb = np.where(hi_bad[:, None, None], Fb2, Fb)
        wa, wb = ra.copy(), rb.copy()                               # Illinois-weighted residuals
        side = np.zeros_like(Tg)
        for _ in range(maxit):
            if np.max(np.minimum(-ra, rb)) < tol or np.max(Tb - Ta) < 1e-14 * np.max(Tb):
                break
            Tn = (Ta * wb - Tb * wa) / np.where(wb != wa, wb - wa, 1.0)
            Tn = np.where((Tn <= Ta) | (Tn >= Tb), 0.5 * (Ta + Tb), Tn)
            rn, Fnn = resid(Tn)
            up = rn > 0
            wa = np.where(up & (side == -1), 0.5 * wa, wa)
            wb = np.where(~up & (side == 1), 0.5 * wb, wb)
            Tb = np.where(up, Tn, Tb); rb = np.where(up, rn, rb); wb = np.where(up, rn, wb)
            Ta = np.where(~up, Tn, Ta); ra = np.where(~up, rn, ra); wa = np.where(~up, rn, wa)
            Fb = np.where(up[:, None, None], Fnn, Fb); Fa = np.where(~up[:, None, None], Fnn, Fa)
            side = np.where(up, -1, 1)
        # exact energy by convex combination of the bracket solutions (true residuals ra <= 0 <= rb)
        lam = np.where(rb > ra, -ra / np.where(rb > ra, rb - ra, 1.0), 0.0)
        lam = np.clip(lam, 0.0, 1.0)
        Fn = (1 - lam)[:, None, None] * Fa + lam[:, None, None] * Fb
        T1 = (1 - lam) * Ta + lam * Tb
        r1 = (np.einsum('ikj,k->i', Fn, g.eps) - W0) / W0
        self.max_resid = max(getattr(self, 'max_resid', 0.0), float(np.max(np.abs(r1))))
        return self._restore(F, Fn), T1


    # ---------- momentum restoring (item 6) ----------
    def _restore(self, F0, Fn, frac=None):
        """Give back the e-e share of the momentum change F0 -> Fn with the odd-in-xi shape h.
        frac (ns, K): e-e share of each speed row's change (None: all of it)."""
        if not self.momentum:
            return Fn
        g = self.g
        dP = np.einsum('ikj,j->ik', Fn - F0, g.xi1) * self.pk[None, :]
        dP = (dP if frac is None else frac * dP).sum(1)
        N = Fn.sum(2)                                                      # (ns, K)
        n = N.sum(1)
        Te = np.maximum(2.0 / 3.0 * np.einsum('ik,k->i', N, g.eps) / n, 1e-6)
        ef, G = chandra(g.v[None, :] / np.sqrt(2.0 * Te[:, None] * KEV / ME))
        w = (ef - G) / (self.pk[None, :]**2 * g.v[None, :])                # nu_D^ee shape (per unit n A)
        if self.mshape in ('nus', 'kernel'):            # kernel: h only carries the rank-one momentum fix (split steps: nus)
            w = w * 2.0 * (g.v[None, :]**2 / (2.0 * Te[:, None] * KEV / ME)) * G / np.maximum(ef - G, 1e-300)
        h = (w * g.v[None, :] * N)[:, :, None] * (g.xi1 * g.dxi)[None, None, :]
        Ph = np.einsum('ikj,k,j->i', h, self.pk, g.xi1)
        a = np.where(Ph > 0, -dP / np.where(Ph > 0, Ph, 1.0), 0.0)
        return Fn + a[:, None, None] * h

    def momentum_of(self, F):
        """Electron momentum per cell (phat units x number)."""
        return np.einsum('ikj,k,j->i', F, self.pk, self.g.xi1)

    # ---------- shared pieces: SG implicit p-relaxation with a given face coefficient ----------
    def _sg_solve_b(self, F, Dhat, T, dt):
        """Implicit SG relaxation toward exp(-eps/T) in every xi column, batched over cells.
        Dhat (ns, K-1): face diffusion coefficient per unit T (D = Dhat*T, phat^2/s)."""
        g = self.g
        coef = self.pf[None, :]**2 * Dhat * T[:, None] / self.dpc[None, :]
        x = self.g.xgap(T)                               # resting state: the grid's Maxwellian
        A = coef * bern(x) / g.Vp[None, :-1]
        Bm = coef * bern(-x) / g.Vp[None, 1:]
        ns, K = F.shape[0], g.nk
        lo = np.zeros((ns, K)); di = np.ones((ns, K)); up = np.zeros((ns, K))
        di[:, :-1] += dt * A
        di[:, 1:] += dt * Bm
        lo[:, 1:] = -dt * A
        up[:, :-1] = -dt * Bm
        Fs = np.swapaxes(thomas(lo[:, None, :], di[:, None, :], up[:, None, :], np.swapaxes(F, 1, 2)), 1, 2)
        Phi = A[:, :, None] * Fs[:, :-1] - Bm[:, :, None] * Fs[:, 1:]
        Fn = F.copy()
        Fn[:, :-1] -= dt * Phi
        Fn[:, 1:] += dt * Phi
        return Fn

    @staticmethod
    def _bracket_root(resid, Ta, Tb, tol, maxit=60):
        """Vectorised root of an increasing residual r(T) per cell: expand the bracket, narrow it
        with Illinois, return the convex combination of the two bracket solutions F (and T) that
        zeroes the (linear-in-F) residual.  resid(T) -> (r, F)."""
        ra, Fa = resid(Ta); rb, Fb = resid(Tb)
        for _ in range(60):
            lo_bad, hi_bad = ra > 0, rb < 0
            if not (lo_bad.any() or hi_bad.any()):
                break
            Ta = np.where(lo_bad, Ta * 0.5, Ta); Tb = np.where(hi_bad, Tb * 2.0, Tb)
            ra2, Fa2 = resid(Ta); rb2, Fb2 = resid(Tb)
            ra = np.where(lo_bad, ra2, ra); rb = np.where(hi_bad, rb2, rb)
            Fa = np.where(lo_bad[:, None, None], Fa2, Fa); Fb = np.where(hi_bad[:, None, None], Fb2, Fb)
        wa, wb = ra.copy(), rb.copy()
        side = np.zeros_like(Ta)
        for _ in range(maxit):
            if np.max(np.minimum(-ra, rb)) < tol or np.max(Tb - Ta) < 1e-14 * np.max(Tb):
                break
            Tn = (Ta * wb - Tb * wa) / np.where(wb != wa, wb - wa, 1.0)
            Tn = np.where((Tn <= Ta) | (Tn >= Tb), 0.5 * (Ta + Tb), Tn)
            rn, Fnn = resid(Tn)
            up = rn > 0
            wa = np.where(up & (side == -1), 0.5 * wa, wa)
            wb = np.where(~up & (side == 1), 0.5 * wb, wb)
            Tb = np.where(up, Tn, Tb); rb = np.where(up, rn, rb); wb = np.where(up, rn, wb)
            Ta = np.where(~up, Tn, Ta); ra = np.where(~up, rn, ra); wa = np.where(~up, rn, wa)
            Fb = np.where(up[:, None, None], Fnn, Fb); Fa = np.where(~up[:, None, None], Fnn, Fa)
            side = np.where(up, -1, 1)
        lam = np.clip(np.where(rb > ra, -ra / np.where(rb > ra, rb - ra, 1.0), 0.0), 0.0, 1.0)
        Fn = (1 - lam)[:, None, None] * Fa + lam[:, None, None] * Fb
        return Fn, (1 - lam) * Ta + lam * Tb

    def _root_warm(self, resid, T0, tol, rel=2e-5, wtol=2e-4, maxit=60):
        """As _bracket_root, but from a narrow bracket T0 (1 +- rel) around a good guess (the previous step's
        root), widened x8 on the side that fails, and stopped once the bracket is wtol (relative) wide.
        The convex combination of the two bracket solutions zeroes the linear-in-F residual exactly
        (energy exact), so the bracket width only sets how well the operator T is known: to 2e-4 in a
        transient, exactly in a steady state (the warm start is the root). Usually 2 solves per step."""
        w = rel * T0
        Ta, Tb = T0 - w, T0 + w
        ra, Fa = resid(Ta); rb, Fb = resid(Tb)
        for _ in range(60):
            lo_bad, hi_bad = ra > 0, rb < 0
            if not (lo_bad.any() or hi_bad.any()):
                break
            Ta2 = np.where(lo_bad, np.maximum(Ta - 8.0 * (Tb - Ta), 0.5 * Ta), Ta)
            Tb2 = np.where(hi_bad, Tb + 8.0 * (Tb - Ta), Tb)
            if lo_bad.any():
                ra2, Fa2 = resid(Ta2)
                ra = np.where(lo_bad, ra2, ra); Fa = np.where(lo_bad[:, None, None], Fa2, Fa)
            if hi_bad.any():
                rb2, Fb2 = resid(Tb2)
                rb = np.where(hi_bad, rb2, rb); Fb = np.where(hi_bad[:, None, None], Fb2, Fb)
            Ta, Tb = Ta2, Tb2
        wa, wb = ra.copy(), rb.copy()
        side = np.zeros_like(Ta)
        for _ in range(maxit):
            if np.max(np.minimum(-ra, rb)) < tol or np.max((Tb - Ta) / Tb) < wtol:
                break
            Tn = (Ta * wb - Tb * wa) / np.where(wb != wa, wb - wa, 1.0)
            Tn = np.where((Tn <= Ta) | (Tn >= Tb), 0.5 * (Ta + Tb), Tn)
            rn, Fnn = resid(Tn)
            up = rn > 0
            wa = np.where(up & (side == -1), 0.5 * wa, wa)
            wb = np.where(~up & (side == 1), 0.5 * wb, wb)
            Tb = np.where(up, Tn, Tb); rb = np.where(up, rn, rb); wb = np.where(up, rn, wb)
            Ta = np.where(~up, Tn, Ta); ra = np.where(~up, rn, ra); wa = np.where(~up, rn, wa)
            Fb = np.where(up[:, None, None], Fnn, Fb); Fa = np.where(~up[:, None, None], Fnn, Fa)
            side = np.where(up, -1, 1)
        lam = np.clip(np.where(rb > ra, -ra / np.where(rb > ra, rb - ra, 1.0), 0.0), 0.0, 1.0)
        Fn = (1 - lam)[:, None, None] * Fa + lam[:, None, None] * Fb
        self._root_res = float(np.max(np.abs((1 - lam) * ra + lam * rb)))   # residual of the combination
        return Fn, (1 - lam) * Ta + lam * Tb

    def _root2d(self, solve, o, ni, Tee0, Ti0, W0, rel=2e-5, wtol=2e-4, maxit=6):
        """Both roots of step_implicit_b (T_ee: e-e conserves W_e; T*: e-i partner temperature) at once.
        Both residuals are LINEAR in the solution (F_new, the e-i energy moved, T*), so the combination
        sum_k lam_k (solution at operator point k) of three nearby solutions with sum lam = 1 has residuals
        sum_k lam_k r_k; lam from a 3x3 solve per cell zeroes both exactly (energy exact, as the nested
        roots' convex combination). The operator point is then known to the distance from the base
        point; accept when that is < wtol (relative, as _root_warm), else re-centre there and repeat.
        3 linear solves per cell per step in a steady state (the nested roots need ~13).
        Returns (F_new, T_ee, T*) or None (no convergence / sign problem: the caller uses the nested roots)."""
        g = self.g
        Tee, Ts = Tee0.copy(), Ti0.copy()
        for _ in range(maxit):
            pts = ((Tee, Ts), (Tee * (1 + rel), Ts), (Tee, Ts * (1 + rel)))
            R, Fs = [], []
            for Te_k, Ts_k in pts:
                self._ei_coef(o, ni, Ts_k)
                Fn, dei = solve(Te_k)
                dW = np.einsum('ikj,k->i', Fn, g.eps) - W0
                R.append(((dW - dei) / W0, (Ts_k - (Ti0 - dW / (1.5 * ni))) / Ti0))
                Fs.append(Fn)
            A = np.stack([np.stack([R[k][0] for k in range(3)], -1),
                          np.stack([R[k][1] for k in range(3)], -1),
                          np.ones((len(Tee), 3))], 1)                          # (ns, 3, 3)
            b = np.zeros((len(Tee), 3, 1)); b[:, 2] = 1.0
            lam = np.linalg.solve(A, b)[..., 0]                                 # (ns, 3)
            Tc = sum(lam[:, k] * pts[k][0] for k in range(3))
            Sc = sum(lam[:, k] * pts[k][1] for k in range(3))
            dist = max(np.max(np.abs(Tc / Tee - 1)), np.max(np.abs(Sc / Ts - 1)))
            if dist < wtol:
                Fn = sum(lam[:, k, None, None] * Fs[k] for k in range(3))
                if Fn.min() < 0 and min(F.min() for F in Fs) >= 0:
                    return None
                self.ee_resid = float(np.max(np.abs(sum(lam[:, k] * R[k][0] for k in range(3)))))
                self._root_res = self.ee_resid
                self._Tee = Tc
                self._Tratio = Tc / o['Tnu']
                self.root2d_its = getattr(self, 'root2d_its', 0) + 1
                return Fn, Tc, Sc
            Tee, Ts = Tc, Sc
        return None

    # ---------- electron-ion energy exchange, batched: F[i, k, j], eps_i[i] (erg/cm^3) ----------
    def ei_Dhat(self, ni):
        """Face coefficient per unit T for e-i exchange: (m_e/m_p) nu_D^ei(p) gamma / (m_e c^2)."""
        pf = self.pf * ME * C                                              # p at faces, cgs
        nuD = 4.0 * np.pi * ni[:, None] * QE**4 * self.lnL / (pf[None, :]**2 * self.vf[None, :])
        return (ME / MP) * nuD * self.gf[None, :] / MEC2_KEV

    def ei_step_b(self, F, eps_i, ni, dt, tol=1e-14):
        """Backward-Euler e-i exchange. Returns new F and the common operator temperature T*
        (= ion temperature after the step, keV). Energy moved: sum eps (Fn - F) * KEV, to come
        out of eps_i (by subtraction in the caller)."""
        g = self.g
        Dhat = self.ei_Dhat(ni)
        W0 = np.einsum('ikj,k->i', F, g.eps)                              # keV/cm^3
        Te = 2.0 / 3.0 * W0 / F.sum(axis=(1, 2))
        Ti0 = eps_i / (1.5 * ni * KEV)
        scale = np.maximum(Te, Ti0)

        def resid(T):                                                      # increasing in T
            Fn = self._sg_solve_b(F, Dhat, T, dt)
            dW = np.einsum('ikj,k->i', Fn, g.eps) - W0
            return (T - (Ti0 - dW / (1.5 * ni))) / scale, Fn

        Fn, T = self._bracket_root(resid, 0.9 * np.minimum(Te, Ti0), 1.1 * np.maximum(Te, Ti0), tol)
        return Fn, T

    # ---------- combined e-e + e-i energy relaxation (the physical one; e-i must not be split) ----------
    def _sg2_solve_b(self, F, parts, dt):
        """Implicit solve of  F' = F + dt * div( sum_parts SG flux(coef_q, T_q) ),  batched.
        parts = [(Dhat_q (ns,K-1), T_q (ns,))]. Returns F' and each part's energy change
        dt * sum_faces Phi_q(F') * d_eps (keV/cm^3), evaluated on the implicit state."""
        g = self.g
        AB = []
        for Dhat, T in parts:
            coef = self.pf[None, :]**2 * Dhat * T[:, None] / self.dpc[None, :]
            x = self.g.xgap(T)                               # resting state: the grid's Maxwellian
            AB.append((coef * bern(x) / g.Vp[None, :-1], coef * bern(-x) / g.Vp[None, 1:]))
        A = sum(a for a, _ in AB); Bm = sum(b for _, b in AB)
        ns, K = F.shape[0], g.nk
        lo = np.zeros((ns, K)); di = np.ones((ns, K)); up = np.zeros((ns, K))
        di[:, :-1] += dt * A
        di[:, 1:] += dt * Bm
        lo[:, 1:] = -dt * A
        up[:, :-1] = -dt * Bm
        Fs = np.swapaxes(thomas(lo[:, None, :], di[:, None, :], up[:, None, :], np.swapaxes(F, 1, 2)), 1, 2)
        Fn = F.copy()
        dW = []
        for a, b in AB:
            Phi = a[:, :, None] * Fs[:, :-1] - b[:, :, None] * Fs[:, 1:]        # k -> k+1
            Fn[:, :-1] -= dt * Phi
            Fn[:, 1:] += dt * Phi
            dW.append(dt * np.einsum('ikj,k->i', Phi, self.de))
        return Fn, dW

    def energy_ei_step_b(self, F, eps_i, ni, dt, tol=1e-13):
        """e-e relaxation and e-i exchange in ONE backward-Euler solve. Two temperatures per cell:
          T_ee : e-e part conserves electron energy exactly (inner root),
          T*   : the ion temperature after the step, T* = T_i0 - dW_e/(1.5 n_i) (outer root).
        Why combined: the e-i energy rate is dominated by slow electrons (Q ~ <1/v> - f(p->0) T_i);
        there e-i alone is stiff, saturates in one step, and the split e-e step cannot keep the
        core Maxwellian during it -> 10-30% too slow exchange at dt << tau_eq (Test 12)."""
        g = self.g
        n = F.sum(axis=(1, 2))
        W0 = np.einsum('ikj,k->i', F, g.eps)
        Te = np.maximum(2.0 / 3.0 * W0 / n, 1e-6)
        Ti0 = eps_i / (1.5 * ni * KEV)
        Dee = lambda T: self.D_ee(n[:, None], Te[:, None], T[:, None], self.vf[None, :], self.gf[None, :]) / T[:, None]
        Dei = self.ei_Dhat(ni)
        scale = np.maximum(Te, Ti0)
        self._Tee = Te.copy()

        def inner(Ts):
            def r_ee(T):
                Fn, (dee, _) = self._sg2_solve_b(F, [(Dee(T), T), (Dei, Ts)], dt)
                return dee / W0, Fn
            Tg = self._Tee
            Fn, Tee = self._bracket_root(r_ee, 0.95 * Tg, 1.05 * Tg, tol)
            self._Tee = Tee
            return Fn, Tee

        def outer(Ts):
            Fn, Tee = inner(Ts)
            dW = np.einsum('ikj,k->i', Fn, g.eps) - W0
            return (Ts - (Ti0 - dW / (1.5 * ni))) / scale, Fn

        Fn, Ts = self._bracket_root(outer, 0.9 * np.minimum(Te, Ti0), 1.1 * np.maximum(Te, Ti0), tol)
        # diagnostics on the final state: e-e energy residual (should be ~tol)
        _, (dee, dei) = self._sg2_solve_b(F, [(Dee(self._Tee), self._Tee), (Dei, Ts)], dt)
        self.ee_resid = float(np.max(np.abs(dee / W0)))
        return self._restore(F, Fn), self._Tee, Ts

    def step_ei_b(self, F, eps_i, ni, dt):
        F1, Tee, Ts = self.energy_ei_step_b(F, eps_i, ni, dt)
        return self.pitch_step_b(F1, dt, Tee, ni), Tee, Ts

    def nuD_phys(self, ne, Te, ni, p_hat, v):
        """Physical deflection rate nu_D^ee + nu_D^ei (1/s); ne, Te, ni broadcast against p_hat, v."""
        A = 4.0 * np.pi * QE**4 * self.lnL
        p = p_hat * ME * C
        ef, G = chandra(v / np.sqrt(2.0 * Te * KEV / ME))
        return A / (p**2 * v) * (ne * (ef - G) + ni)

    def nuD_cells(self, F, Tnu=None, ni=None):
        """Deflection rate per cell and speed bin (ns, K), as used by the pitch-angle step.
        The UGKS streaming face flux must use the same rate."""
        g = self.g
        n = F.sum(axis=(1, 2))
        if ni is None:                                                          # electrons only
            Te = 2.0 / 3.0 * np.einsum('ikj,k->i', F, g.eps) / n if (self.rates == 'physical' or Tnu is None) else Tnu
            return self.nuD_e(n[:, None], Te[:, None], g.pc[None, :], g.v[None, :])
        Te = 2.0 / 3.0 * np.einsum('ikj,k->i', F, g.eps) / n                      # field-electron T (moment)
        return self.nuD_phys(n[:, None], Te[:, None], ni[:, None], g.pc[None, :], g.v[None, :])

    def pitch_step_b(self, F, dt, Tnu, ni=None, nuD=None):
        g = self.g
        if nuD is None:
            nuD = self.nuD_cells(F, Tnu, ni)
        # e-e share of the deflection (its momentum loss is restored; the e-i share is real)
        frac = np.clip(self.nuD_cells(F, Tnu, None) / np.maximum(nuD, 1e-300), 0.0, 1.0) if (ni is not None) else None
        c = 0.5 * nuD[:, :, None] * self.xfac[None, None, :]
        a = c / g.dxi[None, None, :-1]
        b = c / g.dxi[None, None, 1:]
        ns, K, J = F.shape
        lo = np.zeros((ns, K, J)); di = np.ones((ns, K, J)); up = np.zeros((ns, K, J))
        di[:, :, :-1] += dt * a
        di[:, :, 1:] += dt * b
        lo[:, :, 1:] = -dt * a
        up[:, :, :-1] = -dt * b
        Fs = thomas(lo, di, up, F)
        Phi = a * Fs[:, :, :-1] - b * Fs[:, :, 1:]
        Fn = F.copy()
        Fn[:, :, :-1] -= dt * Phi
        Fn[:, :, 1:] += dt * Phi
        return self._restore(F, Fn, frac)

    def step_b(self, F, dt):
        F1, T = self.energy_step_b(F, dt)
        return self.pitch_step_b(F1, dt, T), T

    # ---------- combined implicit step: energy + pitch + momentum return in one solve (Test 24) ----------
    def _implicit_ops(self, F, ni=None, nuD=None, energy=True):
        """Frozen pieces of the linear collision operator L = E + P + M per cell (see step_implicit_b):
        pitch coefficients, e-e share, momentum weights, return shape h and the pitch part of r.
        nuD: override of the deflection rate (ns, K) (Lorentz gas); energy=False drops E."""
        g = self.g
        ns, K, J = F.shape
        N = F.sum(2)
        n = N.sum(1)
        W0 = np.einsum('ikj,k->i', F, g.eps)
        Tnu = np.maximum(2.0 / 3.0 * W0 / n, 1e-6)
        if nuD is None:
            nuD = self.nuD_cells(F, None, ni)
            frac = (np.clip(self.nuD_cells(F, None, None) / np.maximum(nuD, 1e-300), 0.0, 1.0) if ni is not None
                    else np.ones((ns, K)))
        else:
            frac = np.ones((ns, K))
        c = 0.5 * nuD[:, :, None] * self.xfac[None, None, :]
        o = dict(ns=ns, K=K, J=J, n=n, W0=W0, Tnu=Tnu, nuD=nuD, energy=energy,
                 pa=c / g.dxi[None, None, :-1], pb=c / g.dxi[None, None, 1:])   # (ns, K, J-1)
        m = self.pk[:, None] * g.xi1[None, :]                              # momentum weights m_kj = p_k xi_j
        o['dmk'] = m[1:] - m[:-1]
        dmj = m[:, 1:] - m[:, :-1]
        o['use_m'] = self.momentum
        if self.momentum:
            ef, G = chandra(g.v[None, :] / np.sqrt(2.0 * Tnu[:, None] * KEV / ME))
            w = (ef - G) / (self.pk[None, :]**2 * g.v[None, :])
            if self.mshape in ('nus', 'kernel'):            # kernel: h only carries the rank-one momentum fix (split steps: nus)
                w = w * 2.0 * (g.v[None, :]**2 / (2.0 * Tnu[:, None] * KEV / ME)) * G / np.maximum(ef - G, 1e-300)
            Nb = N
            if self.mshape == 'kernel':                     # background = the cell's discrete Maxwellian (same n, W),
                lm = g.log_m(g.T_of(W0 / n))                  # not N itself: a beam in N must not answer its own drag
                wM = g.Vp[None, :] * np.exp(lm - lm.max(-1, keepdims=True))
                Nb = n[:, None] * wM / wM.sum(1, keepdims=True)
            o['h'] = (w * g.v[None, :] * Nb)[:, :, None] * (g.xi1 * g.dxi)[None, None, :]
            o['mh'] = np.einsum('ikj,kj->i', o['h'], m)
            if self.mshape == 'kernel':
                o['kern'] = self._field_kernel(Nb, Tnu, m, o['h'], o['mh'])
        rP = np.zeros((ns, K, J))                                          # pitch part of r
        rP[:, :, :-1] += frac[:, :, None] * o['pa'] * dmj[None]
        rP[:, :, 1:] -= frac[:, :, None] * o['pb'] * dmj[None]
        o['rP'] = rP
        return o

    def _field_kernel(self, N, Tnu, m, h, mh):
        """Field-particle part of the linearised e-e operator for the odd (l = 1) part, mshape='kernel'.
        Linearising C_ee around the Maxwellian f_M: C_ee(f) = C(f1, f_M) [test part: E + P, as built]
        + C(f_M, f1) [field part: how the background electrons answer f1]. With the Rosenbluth
        potentials (H1, G1) of f1, the field part is exactly
            C(f_M, f1) = Gam f_M [4 pi f1 - H1 / vt^2 + (2 / vt^4) v_i v_j d_i d_j G1],
        Gam = 4 pi e^4 lnL / m^2, vt^2 = 2T/m. For f1 = F(v) xi:
            H1 = (8 pi/3) (I3/v^2 + v J0) xi,   v_i v_j d_ij G1 = v^2 g'' xi = (8 pi/5) (I5/v^2 + v^3 J0) xi,
            I_n = int_0^v F v'^n dv',  J0 = int_v^inf F dv'.
        So the momentum an electron at speed v' loses to e-e collisions comes back at speed v with the
        kernel K(v, v') that the collision integral itself prescribes (not a fixed shape).
        Discrete form, per cell: a_k = sum_j X_kj xi_j is the l = 1 content of speed bin k
        (int_bin F v^n dv = (3/4pi) a_k v_k^(n-2)); the returned content is
            R_kj = Gam N_k (xi_j dxi_j / 2) [12 pi a_k / Vv_k - (8 pi/3)(I3_k/v_k^2 + v_k J0_k)/vt^2
                                             + (16 pi/5)(I5_k/v_k^2 + v_k^3 J0_k)/vt^4]       (f_M = N_k / Vv_k)
        The cumulative integrals are extra unknowns with one-step recurrences (midpoint in the own bin):
            I3_k = I3_{k-1} + (3/4pi)(a_{k-1} v_{k-1} + a_k v_k)/2,  I5 likewise with v^3,
            J0_k = J0_{k+1} + (3/4pi)(a_{k+1}/v_{k+1}^2 + a_k/v_k^2)/2,
        so the whole operator stays sparse (see _kernel_solve). The momentum the kernel returns matches the
        test part's e-e loss to 4e-4 on the grid; a rank-one term through the old shape h removes the rest:
            M X = R - h (r.X + m.R) / mh   (total e-e momentum change exactly zero).
        Returns per-cell coefficients: kx (ns, K) of a_k, k3, k5, kj (ns, K) of I3, I5, J0, and the
        geometry (v, Vv, w_j = xi_j dxi_j / 2)."""
        g = self.g
        v = g.v
        ve = vel(g.pe)
        Vv = 4.0 * np.pi / 3.0 * (ve[1:]**3 - ve[:-1]**3)                 # velocity-space volume of a speed bin
        Gam = 4.0 * np.pi * QE**4 * self.lnL / ME**2
        vt2 = (2.0 * Tnu * KEV / ME)[:, None]
        GN = Gam * N                                                       # (ns, K)
        return dict(kx=GN * 12.0 * np.pi / Vv[None, :],
                    k3=GN * (-(8.0 * np.pi / 3.0) / vt2 / v[None, :]**2),
                    k5=GN * ((16.0 * np.pi / 5.0) / vt2**2 / v[None, :]**2),
                    kj=GN * (-(8.0 * np.pi / 3.0) * v[None, :] / vt2 + (16.0 * np.pi / 5.0) * v[None, :]**3 / vt2**2),
                    wj=0.5 * g.xi1 * g.dxi)

    @staticmethod
    def _ruiz(aV, R_, C_, n, maxit=20):
        """Ruiz equilibration of a sparse matrix (|entries| aV at rows R_, columns C_): row and column
        scalings dr, dc with every row and column max of |dr A dc| close to 1."""
        dr = np.ones(n); dc = np.ones(n)
        for _ in range(maxit):
            w = aV * dr[R_] * dc[C_]
            rmax = np.zeros(n); np.maximum.at(rmax, R_, w)
            cmax = np.zeros(n); np.maximum.at(cmax, C_, w)
            dr /= np.sqrt(rmax); dc /= np.sqrt(cmax)
            if max(abs(np.log(rmax)).max(), abs(np.log(cmax)).max()) < 0.1:
                break
        return dr, dc

    def _kernel_solve(self, o, i, dt, Ae, Be, B, r):
        """mshape='kernel': solve (I - dt (E + P + M)) X = B for cell i with the field-particle kernel.
        Unknowns [X (K*J), I3 (K), I5 (K), J0 (K)], ordered per speed bin -> banded LU (equilibrated) + Sherman-Morrison for the
        rank-one momentum fix. Returns X (K*J, nr) and M X (K*J, nr)."""
        g, K, J = self.g, o['K'], o['J']
        kn = o['kern']
        v, xi, wj = g.v, g.xi1, kn['wj']
        KJ = K * J
        n = KJ + 3 * K
        ix = lambda k, j: k * J + j
        kk, jj = np.meshgrid(np.arange(K), np.arange(J), indexing='ij')
        pat = getattr(self, '_kpat', None)                                 # sparsity pattern: built once per grid
        if pat is not None and pat['KJ'] != (K, J):
            pat = None
        rows, cols, vals, shapes = [], [], [], []
        def add(rw, cl, vl):
            if pat is None:
                rw, cl, vl = np.broadcast_arrays(rw, cl, vl)
                shapes.append(vl.shape)
                rows.append(rw.ravel()); cols.append(cl.ravel()); vals.append(vl.ravel())
            else:
                vals.append(np.broadcast_to(vl, pat['shapes'][len(vals)]).ravel())
        # I - dt (E + P)
        pa, pb = o['pa'][i], o['pb'][i]
        At, Bt = self._tot(o, i, Ae, Be)
        dia = np.ones((K, J))
        dia[:-1] += dt * At[:, None]; dia[1:] += dt * Bt[:, None]
        dia[:, :-1] += dt * pa; dia[:, 1:] += dt * pb
        add(ix(kk, jj), ix(kk, jj), dia)
        add(ix(kk[:-1], jj[:-1]), ix(kk[1:], jj[1:]), -dt * np.repeat(Bt[:, None], J, 1))
        add(ix(kk[1:], jj[1:]), ix(kk[:-1], jj[:-1]), -dt * np.repeat(At[:, None], J, 1))
        add(ix(kk[:, :-1], jj[:, :-1]), ix(kk[:, 1:], jj[:, 1:]), -dt * pb)
        add(ix(kk[:, 1:], jj[:, 1:]), ix(kk[:, :-1], jj[:, :-1]), -dt * pa)
        # field part R: local (a_k) within each speed bin, and the three cumulative unknowns
        k3d = np.arange(K)[:, None, None]
        add(ix(k3d, jj[0][None, :, None]), ix(k3d, jj[0][None, None, :]),
            -dt * kn['kx'][i][:, None, None] * wj[None, :, None] * xi[None, None, :])
        for off, coef in ((0, kn['k3']), (K, kn['k5']), (2 * K, kn['kj'])):
            add(ix(kk, jj), KJ + off + kk, -dt * coef[i][:, None] * wj[None, :])
        # recurrences (rows KJ + ...): I3_k - I3_{k-1} - c (a_{k-1} v_{k-1} + a_k v_k)/2 = 0, etc.
        c = 3.0 / (4.0 * np.pi)
        ks = np.arange(K)
        for off, pw in ((0, 1), (K, 3)):
            add(KJ + off + ks, KJ + off + ks, 1.0)
            add(KJ + off + ks[1:], KJ + off + ks[:-1], -1.0)
            add(KJ + off + kk, ix(kk, jj), -0.5 * c * v[:, None]**pw * xi[None, :])
            add(KJ + off + kk[1:], ix(kk[:-1], jj[:-1]), -0.5 * c * v[:-1, None]**pw * xi[None, :])
        add(KJ + 2 * K + ks, KJ + 2 * K + ks, 1.0)
        add(KJ + 2 * K + ks[:-1], KJ + 2 * K + ks[1:], -1.0)
        add(KJ + 2 * K + kk, ix(kk, jj), -0.5 * c / v[:, None]**2 * xi[None, :])
        add(KJ + 2 * K + kk[:-1], ix(kk[1:], jj[1:]), -0.5 * c / v[1:, None]**2 * xi[None, :])
        # banded order: per speed bin [X_k0 .. X_k,J-1, I3_k, I5_k, J0_k]  (kl = 2J+3, ku = J+3)
        if pat is None:
            Jb = J + 3
            perm = np.concatenate([(np.arange(KJ) // J) * Jb + np.arange(KJ) % J,
                                   np.arange(K) * Jb + J, np.arange(K) * Jb + J + 1, np.arange(K) * Jb + J + 2])
            R_, C_ = perm[np.concatenate(rows)], perm[np.concatenate(cols)]
            kl, ku = int(np.max(R_ - C_)), int(np.max(C_ - R_))            # ~ 2J+3, J+3
            pat = self._kpat = dict(KJ=(K, J), shapes=shapes, perm=perm, R=R_, C=C_, kl=kl, ku=ku,
                                    bidx=(ku + R_ - C_) * n + C_)
        perm, R_, C_, kl, ku = pat['perm'], pat['R'], pat['C'], pat['kl'], pat['ku']
        V_ = np.concatenate(vals)
        nb = kl + ku + 1
        # Ruiz equilibration (rows and columns together, iterated): the coupling coefficients to the running
        # integrals span ~40 decades (k5 ~ 1e-28 ... kj ~ 1e13), which one row-then-column pass cannot balance
        # The scaling barely changes between the T-root evaluations of one step: computed once per cell and dt.
        aV = np.abs(V_)
        key = (i, dt)
        cache = o.setdefault('ruiz', {})
        if key in cache:
            dr, dc = cache[key]
        else:
            dr, dc = self._ruiz(aV, R_, C_, n)
            cache[key] = (dr, dc)
        # LAPACK band LU of the equilibrated augmented matrix, factored once (dgbtrf storage: kl extra rows on top)
        from scipy.linalg.lapack import dgbtrf, dgbtrs
        abf = np.zeros((2 * kl + ku + 1, n))
        abf[kl:] = np.bincount(pat['bidx'], V_ * dr[R_] * dc[C_], minlength=nb * n).reshape(nb, n)
        lub, piv, info = dgbtrf(abf, kl, ku)

        def prec(bx):
            """approximate inverse on the X block: augmented band solve with zero right-hand side in the
            integral rows. Exact in exact arithmetic, but the augmented matrix is far worse conditioned than
            the physical one (cond ~1e30 vs ~1e7: the running integrals span ~45 decades and nearly cancel),
            so on long speed grids at dt >> tau it can be wrong by O(1): used as a preconditioner only."""
            bp = np.zeros((n, bx.shape[1])); bp[perm[:KJ]] = bx
            xp, _ = dgbtrs(lub, kl, ku, dr[:, None] * bp, piv)
            return (dc[:, None] * xp)[perm[:KJ]]

        c4 = 3.0 / (4.0 * np.pi)
        def integrals(Xc):
            """running integrals I3, I5, J0 of X (K*J, nr): the recurrences of the matrix, by cumulative sums"""
            aa = (Xc.reshape(K, J, -1) * xi[None, :, None]).sum(1)
            t3 = 0.5 * c4 * aa * v[:, None]; t5 = 0.5 * c4 * aa * v[:, None]**3; tj = 0.5 * c4 * aa / v[:, None]**2
            I3 = np.cumsum(t3, 0); I3[1:] += np.cumsum(t3, 0)[:-1]
            I5 = np.cumsum(t5, 0); I5[1:] += np.cumsum(t5, 0)[:-1]
            Jr = np.cumsum(tj[::-1], 0)[::-1]; J0 = Jr.copy(); J0[:-1] += Jr[1:]
            return aa, I3, I5, J0

        def field(Xc):
            """R X (K*J, nr) and the full augmented vector [X, I3, I5, J0]"""
            aa, I3, I5, J0 = integrals(Xc)
            Rk = kn['kx'][i][:, None] * aa + kn['k3'][i][:, None] * I3 + kn['k5'][i][:, None] * I5 + kn['kj'][i][:, None] * J0
            return (Rk[:, None, :] * wj[None, :, None]).reshape(KJ, -1), np.concatenate([Xc, I3, I5, J0])

        def matvec(Xc):
            """(I - dt (E + P + R)) X, exactly as the matrix, without the augmented unknowns"""
            out = np.empty_like(Xc)
            for col in range(Xc.shape[1]):
                out[:, col] = Xc[:, col] - dt * self._rate(o, i, Xc[:, col].reshape(K, J), Ae, Be).ravel()
            return out - dt * field(Xc)[0]

        def gmres(bx, tol=1e-13, maxit=40):
            """right-preconditioned GMRES, one column at a time (usually 1 iteration: prec exact to ~1e-13)"""
            X = np.zeros_like(bx)
            for col in range(bx.shape[1]):
                b0 = bx[:, col:col + 1]; nb0 = np.linalg.norm(b0)
                if nb0 == 0.0:
                    continue
                x0 = prec(b0); rres = b0 - matvec(x0)
                beta = np.linalg.norm(rres)
                Vk = [rres / max(beta, 1e-300)]; Zk = []; Hm = np.zeros((maxit + 1, maxit)); its = 0
                while beta > tol * nb0 and its < maxit:
                    zj = prec(Vk[its]); Zk.append(zj); w = matvec(zj)
                    for m_ in range(its + 1):
                        Hm[m_, its] = float(Vk[m_].T @ w); w = w - Hm[m_, its] * Vk[m_]
                    Hm[its + 1, its] = np.linalg.norm(w); Vk.append(w / max(Hm[its + 1, its], 1e-300)); its += 1
                    e1 = np.zeros(its + 1); e1[0] = beta
                    yls = np.linalg.lstsq(Hm[:its + 1, :its], e1, rcond=None)[0]
                    if np.linalg.norm(Hm[:its + 1, :its] @ yls - e1) <= tol * nb0:
                        break
                if its:
                    x0 = x0 + sum(yls[m_] * Zk[m_] for m_ in range(its))
                X[:, col:col + 1] = x0
                self.gmres_its = max(getattr(self, 'gmres_its', 0), its)
            return X

        # R as a linear map of the extended unknowns, and m.R
        m = (self.pk[:, None] * xi[None, :]).ravel()
        mw = (self.pk[:, None] * xi[None, :] * wj[None, :]).sum(1)          # sum_j m_kj w_j per speed bin
        qR = np.zeros(n)
        qR[:KJ] = (mw * kn['kx'][i])[:, None].repeat(J, 1).ravel() * np.tile(xi, K)
        qR[KJ:KJ + K] = mw * kn['k3'][i]; qR[KJ + K:KJ + 2 * K] = mw * kn['k5'][i]; qR[KJ + 2 * K:] = mw * kn['kj'][i]
        q = qR.copy(); q[:KJ] += r
        hn = o['h'][i].ravel() / o['mh'][i]
        yx = gmres(np.column_stack([B, dt * hn]))
        yz = field(yx)[1]                                                  # full vectors [X, I3, I5, J0]
        y, z = yz[:, :-1], yz[:, -1]
        Z = y - np.outer(z, q @ y) / (1.0 + q @ z)
        hn = np.concatenate([hn, np.zeros(3 * K)])
        # M X = R - hn (r.X + m.R)
        Rx = np.zeros((KJ, B.shape[1]))
        aX = (Z[:KJ].reshape(K, J, -1) * xi[None, :, None]).sum(1)          # (K, nr)
        Rk = (kn['kx'][i][:, None] * aX + kn['k3'][i][:, None] * Z[KJ:KJ + K] + kn['k5'][i][:, None] * Z[KJ + K:KJ + 2 * K]
              + kn['kj'][i][:, None] * Z[KJ + 2 * K:])
        Rx = (Rk[:, None, :] * wj[None, :, None]).reshape(KJ, -1)
        MX = Rx - np.outer(hn[:KJ], q @ Z)
        return Z[:KJ], MX

    def _energy_coef(self, o, T):
        """SG energy-flux coefficients (Ae, Be), each (ns, K-1), at operator temperature T (ns,)."""
        g = self.g
        if not o['energy']:
            z = np.zeros((o['ns'], o['K'] - 1))
            return z, z
        D = self.D_ee(o['n'][:, None], o['Tnu'][:, None], T[:, None], self.vf[None, :], self.gf[None, :])
        coef = self.pf[None, :]**2 * D / self.dpc[None, :]
        x = g.xgap(T)
        return coef * bern(x) / g.Vp[None, :-1], coef * bern(-x) / g.Vp[None, 1:]

    def _ei_coef(self, o, ni, Ts):
        """e-i energy exchange as an SG flux toward the ion temperature Ts (as energy_ei_step_b), stored in o:
        it enters the matrix and the rate, but not r (e-i momentum loss is real, never returned)."""
        g = self.g
        coef = self.pf[None, :]**2 * self.ei_Dhat(ni) * Ts[:, None] / self.dpc[None, :]
        x = g.xgap(Ts)
        o['ei'] = (coef * bern(x) / g.Vp[None, :-1], coef * bern(-x) / g.Vp[None, 1:])

    @staticmethod
    def _tot(o, i, Ae, Be):
        """Energy-flux coefficients of cell i in the matrix: e-e (Ae, Be) plus e-i if set."""
        if o.get('ei') is None:
            return Ae[i], Be[i]
        return Ae[i] + o['ei'][0][i], Be[i] + o['ei'][1][i]

    def _rate(self, o, i, X, Ae, Be):
        """(E + P) X for cell i (flux form), X (K, J); E includes e-i exchange if set."""
        out = np.zeros_like(X)
        At, Bt = self._tot(o, i, Ae, Be)
        Phi = At[:, None] * X[:-1] - Bt[:, None] * X[1:]
        out[:-1] -= Phi; out[1:] += Phi
        Ph = o['pa'][i] * X[:, :-1] - o['pb'][i] * X[:, 1:]
        out[:, :-1] -= Ph; out[:, 1:] += Ph
        return out

    def _band_solve(self, o, i, dt, Ae, Be, B):
        """Solve (I - dt (E + P + M)) X = B for cell i; B (K*J, nr). Banded LU (bandwidth J) plus
        Sherman-Morrison for the rank-one M (fixed return shape); mshape='kernel' goes to _kernel_solve.
        Returns X (K*J, nr) and M X (K*J, nr)."""
        from scipy.linalg import solve_banded
        K, J = o['K'], o['J']
        pa, pb = o['pa'][i], o['pb'][i]
        At, Bt = self._tot(o, i, Ae, Be)
        ab = np.zeros((2 * J + 1, K * J))
        dia = np.ones((K, J))
        dia[:-1] += dt * At[:, None]; dia[1:] += dt * Bt[:, None]
        dia[:, :-1] += dt * pa; dia[:, 1:] += dt * pb
        ab[J] = dia.ravel()
        # energy neighbours: A[(k,j),(k+1,j)] = -dt Be_k ; A[(k+1,j),(k,j)] = -dt Ae_k   (offset +-J)
        up_e = np.zeros((K, J)); up_e[1:] = -dt * Bt[:, None]
        lo_e = np.zeros((K, J)); lo_e[:-1] = -dt * At[:, None]
        ab[0] = up_e.ravel(); ab[2 * J] = lo_e.ravel()
        # pitch neighbours: A[(k,j),(k,j+1)] = -dt pb ; A[(k,j+1),(k,j)] = -dt pa   (offset +-1)
        up_p = np.zeros((K, J)); up_p[:, 1:] = -dt * pb
        lo_p = np.zeros((K, J)); lo_p[:, :-1] = -dt * pa
        ab[J - 1] = up_p.ravel(); ab[J + 1] = lo_p.ravel()
        if not o['use_m']:
            return solve_banded((J, J), ab, B), np.zeros_like(B)
        r = o['rP'][i].copy()                                              # r.X: e-e momentum rate of (E + P) X (e-e coefficients only)
        r[:-1] += Ae[i][:, None] * o['dmk']; r[1:] -= Be[i][:, None] * o['dmk']
        rv = r.ravel()
        if self.mshape == 'kernel':
            return self._kernel_solve(o, i, dt, Ae, Be, B, rv)
        hn = o['h'][i].ravel() / o['mh'][i]                                # M X = -h (r.X)/mh (rank one)
        YZ = solve_banded((J, J), ab, np.column_stack([B, dt * hn]))       # A = A0 + dt hn r^T
        Y, z = YZ[:, :-1], YZ[:, -1]
        X = Y - np.outer(z, rv @ Y) / (1.0 + rv @ z)
        return X, -np.outer(hn, rv @ X)

    def lean_solve(self, F, S, ni=None, nuD=None, energy=True, mirror=None):
        """Steady response of the linear collision operator to an odd drive:  G = L^{-1} S  per cell,
        L = E + P + M frozen at each cell's own temperature (Chapman-Enskog first order: L G = S).
        F, S (nc, K, J); S may carry extra right-hand sides as (nc, K, J, nr).
        L has the isotropic Maxwellian in its null space, so (delta - L) X = -S is solved with a tiny
        delta (1e-7 of the smallest nu_D), and the result is projected on its odd part (mirror: xi index
        map), which removes the null direction exactly (S is odd).
        Used by the UGKS face flux: its collided lean in the collisional limit is this G."""
        o = self._implicit_ops(F, ni, nuD, energy)
        K, J = o['K'], o['J']
        Ae, Be = self._energy_coef(o, o['Tnu'])
        S4 = S if S.ndim == 4 else S[..., None]
        G = np.zeros_like(S4)
        for i in range(o['ns']):
            if not np.any(S4[i]):
                continue
            dtb = 1e7 / np.min(o['nuD'][i])
            X, _ = self._band_solve(o, i, dtb, Ae, Be, -dtb * S4[i].reshape(K * J, -1))
            G[i] = X.reshape(K, J, -1)
        if mirror is not None:
            G = 0.5 * (G - G[:, :, mirror])
        return G if S.ndim == 4 else G[..., 0]

    def step_implicit_b(self, F, dt, ni=None, eps_i=None, tol=1e-15, maxit=60):
        """One backward-Euler step of the whole electron collision operator per cell:
            (I - dt (E + P + M)) X = F,      F_new = F + dt (E + P + M) X   (flux form: number exact)
        E: e-e energy relaxation (SG, as energy_step_b) in every xi column, operator temperature T;
        P: pitch-angle scattering (e-e + e-i if ni is given), as pitch_step_b;
        M: the e-e momentum return written as a RATE: M X = -h (r.X)/(m.h), where r.X is the momentum
           change rate the e-e parts of E and P give X, h the return shape (as _restore), m_kj = p_k xi_j.
        Coefficients (field n, T, nu_D, e-e share, h) are frozen at the start of the step, so each solve is
        linear: a banded (bandwidth nxi) LU plus one Sherman-Morrison correction for the rank-one M. The
        operator T is found per cell (bracket + Illinois + convex combination) so energy is exact.
        Steady state: (E + P + M) F = source exactly, for any dt (the split steps are exact only for dt << tau).
        With eps_i (ion thermal energy, erg/cm^3; needs ni): e-i energy exchange is part of E, as an SG flux
        toward the ion temperature T* after the step (as energy_ei_step_b, fully implicit). Two roots per
        cell: T_ee so that e-e conserves electron energy exactly (inner), T* = T_i0 - dW_e/(1.5 n_i) (outer).
        The electrons' energy change is what the ions lose (the caller takes it out of eps_i by subtraction).
        Returns (F_new, T_operator), or (F_new, T_ee, T*) with eps_i."""
        g = self.g
        o = self._implicit_ops(F, ni)
        ns, K, J = o['ns'], o['K'], o['J']
        W0, Tnu = o['W0'], o['Tnu']

        def solve(T):
            Ae, Be = self._energy_coef(o, T)
            Fn = np.empty_like(F)
            dei = np.zeros(ns)
            for i in range(ns):
                X, MX = self._band_solve(o, i, dt, Ae, Be, F[i].reshape(K * J, 1))
                X, MX = X[:, 0].reshape(K, J), MX[:, 0].reshape(K, J)
                Fn[i] = F[i] + dt * (self._rate(o, i, X, Ae, Be) + MX)
                if o.get('ei') is not None:                                # energy the e-i part moved (keV/cm^3)
                    Phi = o['ei'][0][i][:, None] * X[:-1] - o['ei'][1][i][:, None] * X[1:]
                    dei[i] = dt * np.einsum('kj,k->', Phi, self.de)
            return Fn, dei

        def r_ee(T):                                                       # e-e energy change / W0
            Fn, dei = solve(T)
            return (np.einsum('ikj,k->i', Fn, g.eps) - W0 - dei) / W0, Fn

        # warm start: the previous step's operator T / moment T per cell (same cell count)
        Tr = getattr(self, '_Tratio', None)
        Tg = Tnu * (Tr if Tr is not None and Tr.shape == Tnu.shape else 1.0)
        if eps_i is None:
            o['ei'] = None
            Fn, T1 = self._root_warm(r_ee, Tg, tol, maxit=maxit)
            self._Tratio = T1 / Tnu
            r1 = (np.einsum('ikj,k->i', Fn, g.eps) - W0) / W0
            self.max_resid = max(getattr(self, 'max_resid', 0.0), float(np.max(np.abs(r1))))
            return Fn, T1

        Ti0 = eps_i / (1.5 * ni * KEV)
        self._Tee = Tg.copy()

        ee_res = []

        def outer(Ts):
            self._ei_coef(o, ni, Ts)
            Fn, Tee = self._root_warm(r_ee, self._Tee, tol, maxit=maxit)
            ee_res.append(self._root_res)                                  # e-e energy residual (exact combination)
            self._Tee = Tee
            dW = np.einsum('ikj,k->i', Fn, g.eps) - W0
            return (Ts - (Ti0 - dW / (1.5 * ni))) / Ti0, Fn

        if getattr(self, 'root2d', True):
            out = self._root2d(solve, o, ni, Tg, Ti0, W0)
            if out is not None:
                return out

        # e-i exchange is slow (m/M): T* stays close to T_i0
        Fn, Ts = self._root_warm(outer, Ti0, 1e-14, rel=1e-5, maxit=maxit)
        self._Tratio = self._Tee / Tnu
        # the result combines two outer solutions whose e-e parts each conserve W_e: so does the combination
        self.ee_resid = max(ee_res[-2:])
        return Fn, self._Tee, Ts
