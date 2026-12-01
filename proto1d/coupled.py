"""
Coupled 1D field-aligned model: plasma fluid (rho, rho*u, total energy) + tier-2 kinetic
electrons f (plasma frame) on a uniform straight flux tube with reflecting walls.

Conserved fluid state per cell (cgs):  rho,  m = rho*u,  Etot = 1/2 rho u^2 + eps_i + W_e
  (W_e = electron energy from f, the electron partition INSIDE Etot; the electrons' share of
   the bulk motion is in rho = n (m_p + m_e)).
Ion thermal energy by subtraction:  eps_i = Etot - 1/2 rho u^2 - W_e ;  p_i = (2/3) eps_i.

One step (first order, explicit transport):
  1. Rusanov fluxes for rho, m, (1/2 rho u^2 + eps_i) with total pressure p_i + P_e||
     in the momentum flux; Etot additionally gets P_e|| u at faces.
  2. electron transport: advection with the FLUID mass flux (shape of the upwind cell) +
     parallel streaming (upwind in xi, specular reflection at walls). The electron energy
     moved by these fluxes is added to Etot (exact, flux form).
  3. compression (Fermi, D = S = du/ds in 1D): pdot = -p xi^2 D, xidot = -xi (1-xi^2) D,
     energy-consistent p-flux.  Internal exchange: changes W_e only; the bulk side is the
     P_e|| term in momentum, and Etot is unchanged -> any discrete mismatch lands in eps_i.
  4. collisions (exact per cell, W_e unchanged).
  5. E|| from the current constraint (zero electron flux relative to the plasma), energy
     gained booked into Etot as external field work (1D: static B).
  6. phi correction to n_e = rho / m_tot (pure transport, Neumann at walls); the electron
     energy it moves is moved in Etot too.

Face-field mode (step2 with self.face = True, Test 21): streaming and E|| together through
efield_face.FaceField, replacing the streaming in the stages, the cell E|| (5) and phi (6):
  Heun stages: fluid + electron advection with the fluid mass flux + paired exchange (no streaming)
  then  FaceField.solve: UGKS streaming with E|| as a potential step at each face, net electron
        flux through every face exactly zero (electrons already move with the ions by advection),
        so n_e = rho / m_tot holds by construction (no phi);  W_e change per cell -> Etot
  then  collisions.
  Requires a grid from p = 0 (MomentumGrid(from_zero=True)).
"""
import numpy as np
from grid import MomentumGrid, ME, C, KEV, MEC2_KEV, QE
from collisions import Collisions, thomas
from efield import EField

MP = 1.67262192e-24
MTOT = MP + ME
GAM = 5.0 / 3.0


class Coupled:
    def __init__(self, ns, L, g, lnL=20.0, order=1):
        self.order = order
        self.ns, self.L, self.g = ns, L, g
        self.ds = L / ns
        self.sc = (np.arange(ns) + 0.5) * self.ds
        self.col = Collisions(g, lnL)                  # mshape='kernel' by default (Test 26)
        # physics defaults (Test 27): the whole collision operator in one implicit step with the ions in it
        # (e-i deflection and energy exchange), and the full-operator face lean in face mode.
        # legacy() restores the pre-Test-27 setting (split e-e steps, no ions, nu_D-only face lean).
        self.coll = 'implicit'
        self.ei = True
        self.face_lean = True
        self.ef = EField(g)
        self.mirror = np.arange(g.nxi)[::-1]
        self.pos = g.xi1 > 0
        self.pf = g.pe[1:-1]
        self.de = np.diff(g.eps)
        self.kap_lo = MEC2_KEV * (g.v[:-1] / C) * g.Vp[:-1] / (self.pf**2 * self.de)
        self.kap_hi = MEC2_KEV * (g.v[1:] / C) * g.Vp[1:] / (self.pf**2 * self.de)
        self.xf = g.xe[1:-1]

    # ---------------- electron moments (cgs) ----------------
    def emom(self, F):
        g = self.g
        n = F.sum(axis=(1, 2))
        W = np.einsum('ikj,k->i', F, g.eps) * KEV
        Ppar, Pperp = g.pressures(F)
        return n, W, Ppar * KEV, Pperp * KEV

    # ---------------- 1. fluid fluxes ----------------
    def fluid_fluxes(self, rho, m, Ef, Pe, pe_in_mom=True):
        """Rusanov with walls. Ef = 1/2 rho u^2 + eps_i (fluid-only energy). Pe = P_e||."""
        u = m / rho
        pi = (GAM - 1) * (Ef - 0.5 * rho * u**2)
        # ghosts (reflecting walls)
        def ext(a, odd=False):
            return np.concatenate([[-a[0] if odd else a[0]], a, [-a[-1] if odd else a[-1]]])
        R, U, P, PE, EF = ext(rho), ext(u, True), ext(pi), ext(Pe), ext(Ef)
        M = R * U
        cs = np.sqrt((GAM * P + 3.0 * PE) / R)
        a = np.maximum(np.abs(U[:-1]) + cs[:-1], np.abs(U[1:]) + cs[1:])
        def rus(fl, fr, ql, qr):
            return 0.5 * (fl + fr) - 0.5 * a * (qr - ql)
        Fr = rus(M[:-1], M[1:], R[:-1], R[1:])
        PM = PE if pe_in_mom else 0.0 * PE
        Fm = rus(M[:-1] * U[:-1] + P[:-1] + PM[:-1], M[1:] * U[1:] + P[1:] + PM[1:], M[:-1], M[1:])
        Fe = rus((EF[:-1] + P[:-1]) * U[:-1], (EF[1:] + P[1:]) * U[1:], EF[:-1], EF[1:])
        # electron P_e|| u at faces (central), walls: u = 0
        Fpe = 0.5 * (PE[:-1] * U[:-1] + PE[1:] * U[1:])
        Fr[0] = Fr[-1] = 0.0; Fe[0] = Fe[-1] = 0.0; Fpe[0] = Fpe[-1] = 0.0
        return Fr, Fm, Fe, Fpe, a.max()

    # ---------------- 2. electron transport ----------------
    def e_transport(self, F, Fr, dt):
        g, ds = self.g, self.ds
        n = F.sum(axis=(1, 2))
        shape = F / n[:, None, None]
        Fn = F.copy()
        # advection with the fluid mass flux (interior faces)
        G = Fr[1:-1] / MTOT                                        # electrons / cm^2 / s
        up = np.where(G[:, None, None] > 0, shape[:-1], shape[1:])
        d = dt / ds * G[:, None, None] * up
        Fn[:-1] -= d; Fn[1:] += d
        # streaming along b (first or second order in s), specular reflection at walls
        if self.order == 1:
            return Fn + dt * self._stream_rhs(F, order=1)
        F1 = Fn + dt * self._stream_rhs(Fn, order=2)                 # SSP-RK2 on streaming
        F2 = F1 + dt * self._stream_rhs(F1, order=2)
        return 0.5 * (Fn + F2)

    @staticmethod
    def ugks_weights(x, h):
        """Step-averaged UGKS weights for x = nu*h: A = <e^{-nu t}> (never collided), and the mean
        flight length of the collided electrons C = <(1-e^{-nu t})/nu - t e^{-nu t}> (cm per (cm/s))."""
        x = np.asarray(x, float)
        small = x < 1e-3
        xs = np.where(small, 1.0, x)
        A = np.where(small, 1.0 - x / 2 + x**2 / 6 - x**3 / 24, -np.expm1(-xs) / xs)
        ct = np.where(small, x**2 / 6 - x**3 / 12 + x**4 / 40,
                      1.0 - (-2.0 * np.expm1(-xs) - xs * np.exp(-xs)) / xs)       # = nu*C
        C = np.where(small, h * (x / 6 - x**2 / 12 + x**3 / 40), ct / np.where(small, 1.0, x) * h)
        # E = <t e^{-nu t}> over the step (for the free flight along the upstream slope): h e(x),
        # e(x) = (1 - e^{-x}(1+x))/x^2  ->  1/2 at x = 0 (MUSCL-Hancock)
        e = np.where(small, 0.5 - x / 3 + x**2 / 8, (1.0 - np.exp(-xs) * (1.0 + xs)) / xs**2)
        return A, C, e * h

    def _stream_rhs(self, F, order=2, dt=None, nuD=None):
        """-(d/ds)(v xi F) with upwind face states; MUSCL (MC limiter) if order 2.
        Walls: the incoming state at a wall face is the mirror image (xi -> -xi) of the
        outgoing state, so the net wall flux is exactly zero.
        UGKS (if nuD (ns, K) and dt are given): the face content of each (k, j) bin is
          A * F_up + (1 - A) * F0_face - v xi_j * C * dF0/ds,
        F0 = the same bin's electrons spread evenly in direction (sum_j F_j * dxi_j / 2),
        A, C = step-averaged no-collision probability and collided flight length (ugks_weights).
        nuD = 0 reproduces the upwind flux exactly."""
        g, ds = self.g, self.ds
        vxi = (g.v[:, None] * g.xi1[None, :])[None]
        if order == 2:
            Fg = np.concatenate([F[:1][:, :, self.mirror], F, F[-1:][:, :, self.mirror]], axis=0)
            a, b = F - Fg[:-2], Fg[2:] - F
            sl = np.where(a * b > 0, np.sign(a) * np.minimum(np.minimum(2 * abs(a), 2 * abs(b)), 0.5 * abs(a + b)), 0.0)
        else:
            sl = np.zeros_like(F)
        FR = F + 0.5 * sl                                          # state at the right face of each cell
        FL = F - 0.5 * sl                                          # state at the left face of each cell
        ns = self.ns
        # faces 0..ns ; face f between cells f-1 and f
        up_pos = np.concatenate([FL[:1][:, :, self.mirror], FR], axis=0)   # + movers come from the left
        up_neg = np.concatenate([FL, FR[-1:][:, :, self.mirror]], axis=0)  # - movers come from the right
        Fup = np.where(self.pos[None, None, :], up_pos, up_neg)             # (ns+1, K, J)
        if nuD is not None and dt is not None:
            N = F.sum(axis=2)                                                # (ns, K) bin totals
            Ng = np.concatenate([N[:1], N, N[-1:]], axis=0)                  # walls: mirror -> same N
            Nf = 0.5 * (Ng[:-1] + Ng[1:])                                    # (ns+1, K)
            dN = (Ng[1:] - Ng[:-1]) / ds
            nug = np.concatenate([nuD[:1], nuD, nuD[-1:]], axis=0)
            nuf = 0.5 * (nug[:-1] + nug[1:])
            A, Cl, Et = self.ugks_weights(nuf * dt, dt)                      # (ns+1, K)
            w = 0.5 * g.dxi[None, None, :]                                   # even-spread share of each xi bin
            # Never collided: the upstream reconstruction traced back along the flight, x_face - v xi t,
            # averaged with the no-collision probability e^{-nu t}: A F_up - v xi <t e^{-nu t}> slope/ds.
            # (nu = 0: MUSCL-Hancock, the one-step second-order upwind scheme.)
            sg = np.concatenate([-sl[:1][:, :, self.mirror], sl, -sl[-1:][:, :, self.mirror]], axis=0)  # ghost slopes
            sl_up = np.where(self.pos[None, None, :], sg[:-1], sg[1:])        # slope of the upstream cell
            # The EVEN-SPREAD part f0 is continuous at the face; the left/right jump of its reconstruction
            # is an artefact that the free term would amplify by ~ dx/(v dt) for slow, collisional bins.
            # Electrons that collide during the step see the continuous f0: so, with weight (1 - P),
            # P = e^{-nu dt}, use the face-centred f0 and the cell-to-cell slope for the even-spread part.
            # The lean (direction pattern) is real information and stays upwind. nu = 0: P = 1, plain
            # MUSCL-Hancock.
            if getattr(self, 'ugks_survival', True):
                P = np.exp(-nuf * dt)[:, :, None]         # probability of no collision during the step
                Nl, Nr = up_pos.sum(axis=2), up_neg.sum(axis=2)              # bin totals of the two face states
                Nup = np.where(self.pos[None, None, :], Nl[:, :, None], Nr[:, :, None])
                Fup = Fup - (1.0 - P) * (Nup - 0.5 * (Nl + Nr)[:, :, None]) * w
                # ... and its slope seen along the flight: the continuous slope between the two cells
                # (the one the collided part uses) instead of the upstream cell's limited slope
                sN = np.where(self.pos[None, None, :], sg[:-1].sum(axis=2)[:, :, None], sg[1:].sum(axis=2)[:, :, None])
                sl_up = sl_up - (1.0 - P) * w * (sN - (dN * ds)[:, :, None])
            Ffree = A[:, :, None] * Fup - vxi * Et[:, :, None] * sl_up / ds
            # Collided: last collision a time tau ago, at distance v xi tau upstream, with the even-spread value there.
            Fface = (Ffree + (1 - A)[:, :, None] * Nf[:, :, None] * w
                     - vxi * Cl[:, :, None] * dN[:, :, None] * w)
            # No negative content crossing a face: caps each direction's flux at free streaming
            # (the physical saturation limit) and keeps F >= 0 where the diffusion form would overshoot.
            self.ugks_clip = float(np.mean(Fface < 0))
            Fface = np.maximum(Fface, 0.0)
            # Positivity: a cell cannot send out more electrons in a direction during the step than it
            # holds in that direction. Each (k, j) bin leaves a cell through one face only (its downstream
            # face, since face contents are >= 0), so scale that face's flux by
            # theta = min(1, F_ij / outflow_ij). Flux form -> exact conservation. Walls: mirrored theta.
            if getattr(self, 'ugks_pos', True):
                out_pos = dt / ds * np.abs(vxi) * Fface[1:]                   # cell i, xi > 0: right face
                out_neg = dt / ds * np.abs(vxi) * Fface[:-1]                  # cell i, xi < 0: left face
                out = np.where(self.pos[None, None, :], out_pos, out_neg)
                th = np.where(out > F, F / np.maximum(out, 1e-300), 1.0)
                th = np.maximum(th, 0.0)
                thg = np.concatenate([th[:1][:, :, self.mirror], th, th[-1:][:, :, self.mirror]], axis=0)
                th_face = np.where(self.pos[None, None, :], thg[:-1], thg[1:])   # theta of the upstream cell
                self.ugks_theta_min = float(th.min())
                Fface = Fface * th_face
            self.ugks_A_min = float(A.min())
        else:
            Fface = Fup
        Phi = vxi * Fface
        return -(Phi[1:] - Phi[:-1]) / ds

    # ---------------- 3. compression (Fermi, 1D) ----------------
    def e_compress(self, F, D, dt, side=None):
        """side (optional, bool per cell): True -> upwind as for D < 0 (pdot > 0).  With the
        side fixed, the update is exactly linear in D (used by the paired exchange)."""
        g = self.g
        b = -D[:, None, None]                                      # pdot = b * p * xi^2
        pdot = b * g.pc[None, :, None] * g.xi2[None, None, :]      # at cell centres (i,K,J)
        pdot_f = b * self.pf[None, :, None] * g.xi2[None, None, :] # at interior p faces
        Fk, Fk1 = F[:, :-1], F[:, 1:]
        up = (pdot_f > 0) if side is None else np.broadcast_to(side[:, None, None], pdot_f.shape)
        Phi_p = np.where(up,
                         dt * pdot_f * self.pf[None, :, None]**2 / g.Vp[None, :-1, None] * self.kap_lo[None, :, None] * Fk,
                         dt * pdot_f * self.pf[None, :, None]**2 / g.Vp[None, 1:, None] * self.kap_hi[None, :, None] * Fk1)
        # energy-consistency factors were built for pdot ~ p-independent force; here pdot ∝ p,
        # so rescale to the upwind-cell p (kappa uses v_up): use p_up/p_f
        Phi_p = np.where(up, Phi_p * (g.pc[None, :-1, None] / self.pf[None, :, None]),
                         Phi_p * (g.pc[None, 1:, None] / self.pf[None, :, None]))
        xidot = -self.xf[None, None, :] * (1 - self.xf[None, None, :]**2) * D[:, None, None]
        Gj, Gj1 = F[:, :, :-1] / g.dxi[None, None, :-1], F[:, :, 1:] / g.dxi[None, None, 1:]
        Phi_x = dt * xidot * np.where(xidot > 0, Gj, Gj1)           # energy-neutral (labels depend on p only)
        Fn = F.copy()
        Fn[:, :-1] -= Phi_p; Fn[:, 1:] += Phi_p
        Fn[:, :, :-1] -= Phi_x; Fn[:, :, 1:] += Phi_x
        return Fn

    # ---------------- 6. phi (walls: Neumann) ----------------
    def phi(self, F, ntarget, dt, nu):
        ns, ds = self.ns, self.ds
        n = F.sum(axis=(1, 2))
        M = n / (nu + 1.0 / dt)
        a = 2 * M[:-1] * M[1:] / (M[:-1] + M[1:]) / ds
        R = ds * (n - ntarget) / dt
        di = np.zeros(ns); lo = np.zeros(ns); up = np.zeros(ns)
        di[:-1] += a; di[1:] += a; lo[1:] = -a; up[:-1] = -a
        R = R - R.mean()                                           # solvability (closed domain)
        # Neumann problem: psi defined up to a constant -> pin psi_0 = 0 (drop cell 0's row;
        # it is implied by the others because sum(R) = 0)
        di[0], up[0], R[0] = 1.0, 0.0, 0.0
        lo[1] = lo[1]                                              # row 1 keeps its psi_0 coupling (psi_0 = 0)
        psi = thomas(lo, di, up, R)
        Q = -a * (psi[1:] - psi[:-1])                              # interior faces, + toward +s
        shape = F / n[:, None, None]
        q = dt / ds * Q[:, None, None]
        self.phi_mag = np.max(np.abs(Q)) * dt / ds / n.mean()       # max fractional transfer per step
        d = np.where(q > 0, q * shape[:-1], q * shape[1:])
        Fn = F.copy()
        Fn[:-1] -= d; Fn[1:] += d
        return Fn

    # ---------------- paired electron-pressure exchange ----------------
    def _paired(self, rho, m, Et, Ef, F, Pe, dt):
        """Electron-pressure force, electron compression and the total-energy flux built from
        the SAME face quantities, so the bulk-flow loss equals the electron gain exactly per cell
        (ions receive nothing from this exchange):
          P~_i  = -dW_i/(D_i dt)   electron pressure as seen by the compression operator
                                   (the operator is linear in D once its upwind side is fixed)
          force on cell i:  -(Pf_{i+1/2} - Pf_{i-1/2})/ds,  Pf = arithmetic mean of P~
          D_i = (w_{i+1/2} - w_{i-1/2})/ds,  w = arithmetic mean of u*
          energy flux  G_{i+1/2} = (P~_i u*_{i+1} + P~_{i+1} u*_i)/2
          u* = (m_rest + m_new)/(2 rho_new): makes dKE from the force = dt * force * u* exactly.
        The Rusanov mass diffusion only transports electrons (advection), it does no work."""
        g, ds = self.g, self.ds
        Fr, Fm, Fe, _, amax = self.fluid_fluxes(rho, m, Ef, Pe, pe_in_mom=False)
        rho_n = rho - dt / ds * np.diff(Fr)
        m_rest = m - dt / ds * np.diff(Fm)
        Et_n = Et - dt / ds * np.diff(Fe)
        W0 = np.einsum('ikj,k->i', F, g.eps) * KEV
        F = self.e_transport(F, Fr, dt)
        W1 = np.einsum('ikj,k->i', F, g.eps) * KEV
        Et_n += W1 - W0
        # predicted sign of D fixes the upwind side of the compression operator
        u_p = m_rest / rho_n
        wp = np.concatenate([[0.0], 0.5 * (u_p[:-1] + u_p[1:]), [0.0]])
        side = np.diff(wp) < 0
        Pt = -(np.einsum('ikj,k->i', self.e_compress(F, np.ones(self.ns), dt, side), g.eps) * KEV - W1) / dt
        Pf = np.concatenate([[Pt[0]], 0.5 * (Pt[:-1] + Pt[1:]), [Pt[-1]]])
        m_n = m_rest - dt / ds * np.diff(Pf)
        us = 0.5 * (m_rest + m_n) / rho_n
        w = np.concatenate([[0.0], 0.5 * (us[:-1] + us[1:]), [0.0]])
        D = np.diff(w) / ds
        G = np.concatenate([[0.0], 0.5 * (Pt[:-1] * us[1:] + Pt[1:] * us[:-1]), [0.0]])
        Et_n -= dt / ds * np.diff(G)
        F = self.e_compress(F, D, dt, side)
        dW_comp = np.einsum('ikj,k->i', F, g.eps) * KEV - W1
        # exactness diagnostic: ion share of this exchange (should be round-off)
        dKE = 0.5 * (m_n**2 - m_rest**2) / rho_n
        self.exch_res = (-dt / ds * np.diff(G) - dKE - dW_comp) / np.maximum(np.abs(dW_comp).max(), 1e-300)
        self.nflip = int(np.sum(side != (D < 0)))
        return Fr, Fm, Fe, G, amax, rho_n, m_n, Et_n, F, D, dW_comp

    # ---------------- second-order version: MUSCL fluid + SSP-RK2 on the whole transport ----------------
    @staticmethod
    def _mc(qm, q0, qp):
        a, b = q0 - qm, qp - q0
        return np.where(a * b > 0, np.sign(a) * np.minimum(np.minimum(2 * abs(a), 2 * abs(b)), 0.5 * abs(a + b)), 0.0)

    def fluid_fluxes2(self, rho, m, Ef, Pe):
        """Rusanov on MUSCL (MC) face states of the primitives (rho, u, p_i); reflecting walls.
        P_e is NOT in the momentum flux (paired separately); it is in the signal speed."""
        u = m / rho
        pi = (GAM - 1) * (Ef - 0.5 * rho * u**2)
        def ext(a, odd=False):
            return np.concatenate([[-a[0] if odd else a[0]], a, [-a[-1] if odd else a[-1]]])
        R, U, P, PE = ext(rho), ext(u, True), ext(pi), ext(Pe)
        def faces(Q):                                   # (left state, right state) at faces 0..ns
            sl = self._mc(Q[:-2], Q[1:-1], Q[2:])
            QR = Q[1:-1] + 0.5 * sl; QL = Q[1:-1] - 0.5 * sl   # right / left face of each cell
            return QR[:-1], QL[1:], QR, QL
        Rl, Rr, RR, RL = faces(R); Ul, Ur, UR, UL = faces(U); Pl, Pr, PR, PL = faces(P)
        # wall faces: mirror of the adjacent interior face state
        Rl = np.concatenate([[RL[0]], Rl, [RR[-1]]]); Rr = np.concatenate([[RL[0]], Rr, [RR[-1]]])
        Ul = np.concatenate([[-UL[0]], Ul, [UR[-1]]]); Ur = np.concatenate([[UL[0]], Ur, [-UR[-1]]])
        Pl = np.concatenate([[PL[0]], Pl, [PR[-1]]]); Pr = np.concatenate([[PL[0]], Pr, [PR[-1]]])
        cs = np.sqrt((GAM * P + 3.0 * PE) / R)
        a = np.maximum(np.abs(U[:-1]) + cs[:-1], np.abs(U[1:]) + cs[1:])
        def cons(r, v, p):
            return r, r * v, 0.5 * r * v**2 + p / (GAM - 1)
        rl, ml, el = cons(Rl, Ul, Pl); rr, mr, er = cons(Rr, Ur, Pr)
        def rus(fl, fr, ql, qr):
            return 0.5 * (fl + fr) - 0.5 * a * (qr - ql)
        Fr = rus(ml, mr, rl, rr)
        Fm = rus(ml * Ul + Pl, mr * Ur + Pr, ml, mr)
        Fe = rus((el + Pl) * Ul, (er + Pr) * Ur, el, er)
        Fr[0] = Fr[-1] = 0.0; Fe[0] = Fe[-1] = 0.0
        return Fr, Fm, Fe, a.max()

    def e_advect2(self, F, Fr, dt):
        """Electrons advected with the fluid mass flux; per-electron shape from the MUSCL face
        state of the upwind cell (normalized, so the number flux equals Fr/m_tot exactly)."""
        Fg = np.concatenate([F[:1], F, F[-1:]], axis=0)
        sl = self._mc(Fg[:-2], Fg[1:-1], Fg[2:])
        FR, FL = F + 0.5 * sl, F - 0.5 * sl
        G = Fr[1:-1] / MTOT
        face = np.where(G[:, None, None] > 0, FR[:-1], FL[1:])
        shape = face / face.sum(axis=(1, 2))[:, None, None]
        d = dt / self.ds * G[:, None, None] * shape
        Fn = F.copy(); Fn[:-1] -= d; Fn[1:] += d
        return Fn

    def _stage(self, rho, m, Et, F, dt, Rs=None):
        """One forward-Euler stage of everything hyperbolic: MUSCL fluid, second-order electron
        advection + streaming (both from the stage's starting F), then the paired exchange."""
        g, ds = self.g, self.ds
        W0 = np.einsum('ikj,k->i', F, g.eps) * KEV
        _, _, Pe, _ = self.emom(F)
        Fr, Fm, Fe, amax = self.fluid_fluxes2(rho, m, Et - W0, Pe)
        rho_n = rho - dt / ds * np.diff(Fr)
        m_rest = m - dt / ds * np.diff(Fm)
        Et_n = Et - dt / ds * np.diff(Fe)
        Fa = self.e_advect2(F, Fr, dt)
        if getattr(self, 'no_stream', False):
            F = Fa
        elif Rs is not None:                                  # UGKS: one time-integrated flux per step (from step2)
            F = Fa + dt * Rs
        else:
            F = Fa + dt * self._stream_rhs(F, order=2)
        W1 = np.einsum('ikj,k->i', F, g.eps) * KEV
        Et_n += W1 - W0
        m_n, Et_n, F, D, dW = self._exchange(rho_n, m_rest, Et_n, F, W1, dt)
        return rho_n, m_n, Et_n, F, D, dW, amax

    def _exchange(self, rho_n, m_rest, Et_n, F, W1, dt):
        """Paired electron-pressure exchange (see _paired)."""
        g, ds = self.g, self.ds
        u_p = m_rest / rho_n
        wp = np.concatenate([[0.0], 0.5 * (u_p[:-1] + u_p[1:]), [0.0]])
        side = np.diff(wp) < 0
        # P~ depends on the upwind side, and the side on D: iterate until consistent where |D|
        # matters (cells with D ~ 0 may stay flipped; there the side is irrelevant)
        for itr in range(4):
            Pt = -(np.einsum('ikj,k->i', self.e_compress(F, np.ones(self.ns), dt, side), g.eps) * KEV - W1) / dt
            Pf = np.concatenate([[Pt[0]], 0.5 * (Pt[:-1] + Pt[1:]), [Pt[-1]]])
            m_n = m_rest - dt / ds * np.diff(Pf)
            us = 0.5 * (m_rest + m_n) / rho_n
            w = np.concatenate([[0.0], 0.5 * (us[:-1] + us[1:]), [0.0]])
            D = np.diff(w) / ds
            bad = (side != (D < 0)) & (np.abs(D) > 1e-3 * np.abs(D).max())
            if not bad.any():
                break
            side = np.where(bad, D < 0, side)
        self.side_iter = max(getattr(self, 'side_iter', 0), itr)
        G = np.concatenate([[0.0], 0.5 * (Pt[:-1] * us[1:] + Pt[1:] * us[:-1]), [0.0]])
        Et_n = Et_n - dt / ds * np.diff(G)
        if getattr(self, 'ent_diag', False):
            S0 = self.entropy(F)
        F = self.e_compress(F, D, dt, side)
        if getattr(self, 'ent_diag', False):
            # numerical entropy production of the compression operator: exact Liouville
            # compression changes S by -n D dt (phase-flow divergence = -D)
            self.ent_prod_stages.append(self.entropy(F) - S0 + F.sum(axis=(1, 2)) * D * dt)
        dW = np.einsum('ikj,k->i', F, g.eps) * KEV - W1
        dKE = 0.5 * (m_n**2 - m_rest**2) / rho_n
        W = np.einsum('ikj,k->i', F, g.eps) * KEV
        self.exch_res = max(getattr(self, 'exch_res_acc', 0.0), np.abs(-dt / ds * np.diff(G) - dKE - dW).max() / W.max())
        self.exch_res_acc = self.exch_res
        self.nflip = int(np.sum(side != (D < 0)))
        return m_n, Et_n, F, D, dW

    def entropy(self, F):
        """S = -sum F ln f per cell (f = F / phase-cell volume; constants cancel in differences)."""
        vol = self.g.Vp[:, None] * self.g.dxi[None, :]
        Fp = np.maximum(F, 1e-300)
        return -np.sum(F * np.log(Fp / vol[None]), axis=(1, 2))

    def legacy(self):
        """Pre-Test-27 physics, to reproduce the archived logs of Tests 1-26: split e-e collision steps
        with the fixed momentum-return shape, no ions in the collisions, nu_D-only face lean."""
        self.coll, self.ei, self.face_lean = 'split', False, False
        self.col.mshape = 'nus'
        return self

    def collide(self, rho, m, Et, F, dt):
        """Collisions. Default (coll = 'implicit', Test 27): Collisions.step_implicit_b, the whole operator
        (e-e energy, e-e + e-i deflection, e-e momentum return by the field-particle kernel, e-i energy
        exchange) in one implicit solve per cell; any dt. With ei = False the ions are left out.
        coll = 'split' (legacy): e-e only (Collisions.step_b), or e-e + e-i energy (Collisions.step_ei_b)
        followed by e-e pitch with ei = True.
        Et is untouched: what the electrons gain or lose comes out of eps_i, defined by subtraction."""
        g = self.g
        ei = getattr(self, 'ei', False)
        if getattr(self, 'coll', 'split') == 'implicit' and not ei:
            return self.col.step_implicit_b(F, dt)
        if not ei:
            return self.col.step_b(F, dt)
        ni = rho / MTOT
        W = np.einsum('ikj,k->i', F, g.eps) * KEV
        eps_i = Et - 0.5 * m**2 / rho - W
        if getattr(self, 'coll', 'split') == 'implicit':
            F, T, self.Tstar = self.col.step_implicit_b(F, dt, ni=ni, eps_i=eps_i)
        else:
            F, T, self.Tstar = self.col.step_ei_b(F, eps_i, ni, dt)
        self.ei_dW = np.einsum('ikj,k->i', F, g.eps) * KEV - W            # erg/cm^3, >0: ions -> electrons
        return F, T

    def step2(self, st, dt, use_phi=True):
        """SSP-RK2 (Heun) over the hyperbolic part; collisions, E||, phi split after, as in step."""
        g, ds = self.g, self.ds
        U0 = (st['rho'], st['m'], st['Et'], st['F'])
        self.ent_prod_stages = []
        Rs = None
        face = getattr(self, 'face', False)
        if face:                                            # streaming happens in the face step below
            saved_ns, self.no_stream = getattr(self, 'no_stream', False), True
        elif getattr(self, 'ugks', False) and not getattr(self, 'no_stream', False):
            # UGKS face flux integrates streaming AND the collisions during the flights over the whole
            # step, so it is computed once from the step-start state and used in both Heun stages
            # (their average then applies it exactly once). Same nu_D as the collision step.
            ni = st['rho'] / MTOT if getattr(self, 'ei', False) else None
            Rs = self._stream_rhs(U0[3], order=2, dt=dt, nuD=self.col.nuD_cells(U0[3], None, ni))
        r1, m1, e1, F1, _, _, amax = self._stage(*U0, dt, Rs)
        r2, m2, e2, F2, D, dW, _ = self._stage(r1, m1, e1, F1, dt, Rs)
        rho_n, m_n, Et_n, F = [0.5 * (a + b) for a, b in zip(U0, (r2, m2, e2, F2))]
        if face:
            self.no_stream = saved_ns
            if not saved_ns:
                F, Et_n, st = self._face_step(F, Et_n, rho_n, dt, st)
        # RK averaging defect: 1/2 (KE0 + KE2) - KE(avg) >= 0 (convexity of m^2/2rho), goes to eps_i
        self.rk_defect = 0.5 * (0.5 * U0[1]**2 / U0[0] + 0.5 * m2**2 / r2) - 0.5 * m_n**2 / rho_n
        Wc0 = np.einsum('ikj,k->i', F, g.eps)
        F, T = self.collide(rho_n, m_n, Et_n, F, dt)
        # e-e part must conserve W_e exactly (with e-i on: its energy flux on the implicit state)
        dWc = self.col.ee_resid if getattr(self, 'ei', False) else np.max(np.abs(np.einsum('ikj,k->i', F, g.eps) - Wc0) / Wc0)
        self.coll_dw = max(getattr(self, 'coll_dw', 0.0), dWc)
        if face:
            E = st.get('E', np.zeros(self.ns))
            use_phi = False
        else:
            E = self.ef.solve(F, np.zeros(self.ns), dt)
            F, dWE = self.ef.apply(F, E, dt)
            Et_n = Et_n + dWE * KEV
            st['Ework'] = st.get('Ework', 0.0) + np.sum(dWE * KEV) * ds
        if use_phi:
            nu = 2.91e-6 * F.sum(axis=(1, 2)) * self.col.lnL * (1e3 * T)**-1.5
            Wb = np.einsum('ikj,k->i', F, g.eps) * KEV
            F = self.phi(F, rho_n / MTOT, dt, nu)
            Et_n += np.einsum('ikj,k->i', F, g.eps) * KEV - Wb
        st.update(rho=rho_n, m=m_n, Et=Et_n, F=F, E=E, T=T, D=D, dWcomp=dW, amax=amax)
        return st

    def _face_step(self, F, Et_n, rho_n, dt, st):
        """Streaming + E|| through FaceField (zero net electron flux at every face, walls closed).
        The electrons' energy change per cell (transport + field work) is moved in Etot; the field
        work summed over faces is booked in st['Ework'] (round-off: zero net flux per face)."""
        from efield_face import FaceField
        g, ds = self.g, self.ds
        if getattr(self, 'ff', None) is None:
            self.ff = FaceField(self, slope_U=getattr(self, 'face_slope', 'hybrid'))
            self.ff_U = None
        ni = rho_n / MTOT if getattr(self, 'ei', False) else None
        self.ff.lean = dict(col=self.col, ni=ni) if getattr(self, 'face_lean', False) else None   # Test 25
        Wb = np.einsum('ikj,k->i', F, g.eps) * KEV
        dF, self.ff_U = self.ff.solve(F, dt, self.col.nuD_cells(F, None, ni), Us=self.ff_U, passes=getattr(self, 'face_passes', 1))
        F = F + dF
        Et_n = Et_n + np.einsum('ikj,k->i', F, g.eps) * KEV - Wb
        st['Ework'] = st.get('Ework', 0.0) + self.ff.face_work.sum() * KEV * ds
        self.face_resid = float(np.max(np.abs(self.ff.face_resid)))
        Ef = -self.ff_U * KEV / (QE * ds)                       # statV/cm at faces 0..ns (walls: 0)
        st['Eface'] = Ef
        st['E'] = 0.5 * (Ef[:-1] + Ef[1:])                       # cell value, for diagnostics
        return F, Et_n, st

    # ---------------- full step ----------------
    def step(self, st, dt, use_phi=True):
        g, ds = self.g, self.ds
        rho, m, Et, F = st['rho'], st['m'], st['Et'], st['F']
        ne, We, Pe, _ = self.emom(F)
        u = m / rho
        Ef = Et - We                                               # fluid-only energy
        if getattr(self, 'paired', False):
            Fr, Fm, Fe, Fpe, amax, rho_n, m_n, Et_n, F, D, dW_comp = self._paired(rho, m, Et, Ef, F, Pe, dt)
        else:
            Fr, Fm, Fe, Fpe, amax = self.fluid_fluxes(rho, m, Ef, Pe)
            rho_n = rho - dt / ds * np.diff(Fr)
            m_n = m - dt / ds * np.diff(Fm)
            Et_n = Et - dt / ds * np.diff(Fe + Fpe)
            # electron transport (with the fluid mass flux) + its exact energy flux into Et
            W0 = np.einsum('ikj,k->i', F, g.eps) * KEV
            F = self.e_transport(F, Fr, dt)
            Et_n += np.einsum('ikj,k->i', F, g.eps) * KEV - W0
            # compression: face velocities from the mass flux (consistent with advection)
            rho_up = np.concatenate([[rho[0]], np.where(Fr[1:-1] > 0, rho[:-1], rho[1:]), [rho[-1]]])
            uf = Fr / rho_up
            D = np.diff(uf) / ds
            Wb = np.einsum('ikj,k->i', F, g.eps) * KEV
            F = self.e_compress(F, D, dt)
            dW_comp = np.einsum('ikj,k->i', F, g.eps) * KEV - Wb       # internal exchange
        # collisions
        F, T = self.collide(rho_n, m_n, Et_n, F, dt)
        # E|| : zero electron flux relative to the plasma
        E = self.ef.solve(F, np.zeros(self.ns), dt)
        F, dWE = self.ef.apply(F, E, dt)
        Et_n += dWE * KEV                                          # field work (booked)
        st['Ework'] = st.get('Ework', 0.0) + np.sum(dWE * KEV) * ds
        # phi
        if use_phi:
            nu = 2.91e-6 * F.sum(axis=(1, 2)) * self.col.lnL * (1e3 * T)**-1.5
            Wb = np.einsum('ikj,k->i', F, g.eps) * KEV
            F = self.phi(F, rho_n / MTOT, dt, nu)
            Et_n += np.einsum('ikj,k->i', F, g.eps) * KEV - Wb
        st.update(rho=rho_n, m=m_n, Et=Et_n, F=F, E=E, T=T, D=D, dWcomp=dW_comp, amax=amax)
        return st


class CoupledB(Coupled):
    """Option B: E|| lives on FACES (de Rham: E on edges) and is chosen so that the
    streaming face fluxes - the fluxes that actually move charge - carry exactly the required
    current (zero relative to the plasma).  Cell force = average of its two face fields
    (walls: zero-gradient).  E is applied BEFORE transport, so the transport sees it.
    Face constraint f (cells L=f-1, R=f):  Gamma+_L(F*) + Gamma-_R(F*) = 0, with F* = F after
    the E step; F* is linear in the cell field for a fixed sign -> tridiagonal in E_faces,
    iterated on the branch signs.  No phi needed: n_e follows n_i exactly."""

    def _onesided(self, F):
        g = self.g
        vxi = g.v[:, None] * g.xi1[None, :]
        Gp = np.einsum('ikj,kj->i', np.where(self.pos[None, None, :], F, 0.0), vxi)
        Gm = np.einsum('ikj,kj->i', np.where(~self.pos[None, None, :], F, 0.0), vxi)
        return Gp, Gm

    def solve_faces(self, F, dt, Eprev=None, eps=1e-9, maxit=8):
        ns = self.ns
        Gp0, Gm0 = self._onesided(F)
        # one-sided flux response per unit cell field, for both branches
        resp = {}
        for sgn in (+1, -1):
            Fs, _ = self.ef.apply(F, np.full(ns, sgn * eps), dt)
            Gp, Gm = self._onesided(Fs)
            resp[sgn] = ((Gp - Gp0) / (sgn * eps), (Gm - Gm0) / (sgn * eps))
        Ec = np.ones(ns) if Eprev is None else np.where(Eprev == 0, 1.0, Eprev)
        Ef = None
        for _ in range(maxit):
            sg = np.where(Ec >= 0, 1, -1)
            gp = np.where(sg > 0, resp[1][0], resp[-1][0])
            gm = np.where(sg > 0, resp[1][1], resp[-1][1])
            # unknowns: interior faces f = 1..ns-1  (index q = f-1), E_c,i = (E_{i-1/2}+E_{i+1/2})/2
            nq = ns - 1
            lo = np.zeros(nq); di = np.zeros(nq); up = np.zeros(nq); rhs = np.zeros(nq)
            for q in range(nq):
                L, R = q, q + 1                                  # cells around face f = q+1
                rhs[q] = -(Gp0[L] + Gm0[R])
                # cell L field = (E_{f-1} + E_f)/2 ; cell R field = (E_f + E_{f+1})/2
                di[q] += 0.5 * gp[L] + 0.5 * gm[R]
                if q - 1 >= 0: lo[q] += 0.5 * gp[L]
                else:          di[q] += 0.5 * gp[L]                # wall: E_0 = E_1
                if q + 1 < nq: up[q] += 0.5 * gm[R]
                else:          di[q] += 0.5 * gm[R]                # wall: E_ns = E_{ns-1}
            Ef_new = thomas(lo, di, up, rhs)
            Efull = np.concatenate([[Ef_new[0]], Ef_new, [Ef_new[-1]]])
            Ec_new = 0.5 * (Efull[:-1] + Efull[1:])
            if Ef is not None and np.all(np.sign(Ec_new) == np.sign(Ec)):
                Ec, Ef = Ec_new, Ef_new
                break
            Ec, Ef = Ec_new, Ef_new
        return Ec, Ef

    def step(self, st, dt, use_phi=False):
        g, ds = self.g, self.ds
        rho, m, Et, F = st['rho'], st['m'], st['Et'], st['F']
        # 0. E|| first (face-based), applied before transport
        Ec, Ef = self.solve_faces(F, dt, st.get('E'))
        F, dWE = self.ef.apply(F, Ec, dt)
        Et = Et + dWE * KEV
        st['Ework'] = st.get('Ework', 0.0) + np.sum(dWE * KEV) * ds
        # face-flux residual of the constraint (diagnostic)
        Gp, Gm = self._onesided(F)
        st['face_res'] = np.max(np.abs(Gp[:-1] + Gm[1:]))
        ne, We, Pe, _ = self.emom(F)
        Ef_fluid = Et - We
        Fr, Fm, Fe, Fpe, amax = self.fluid_fluxes(rho, m, Ef_fluid, Pe)
        rho_n = rho - dt / ds * np.diff(Fr)
        m_n = m - dt / ds * np.diff(Fm)
        Et_n = Et - dt / ds * np.diff(Fe + Fpe)
        W0 = np.einsum('ikj,k->i', F, g.eps) * KEV
        F = self.e_transport(F, Fr, dt)
        Et_n += np.einsum('ikj,k->i', F, g.eps) * KEV - W0
        rho_up = np.concatenate([[rho[0]], np.where(Fr[1:-1] > 0, rho[:-1], rho[1:]), [rho[-1]]])
        D = np.diff(Fr / rho_up) / ds
        F = self.e_compress(F, D, dt)
        F, T = self.col.step_b(F, dt)
        st.update(rho=rho_n, m=m_n, Et=Et_n, F=F, E=Ec, Eface=Ef, T=T, D=D, amax=amax)
        return st
