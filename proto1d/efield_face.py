"""
E|| as a potential step at each face (design_notes §3.4), on top of the UGKS face flux.

Inside a cell the potential is flat; across face f (between cells L = f-1 and R = f) it steps,
and an electron going L -> R gains kinetic energy U_f = e (phi_R - phi_L)  [keV]
(U_f = -e E_face ds). One rule: total energy (eps - e phi) and mu (p_perp) are conserved on
crossing.

  * Free part: the crossing electrons are remapped at the face: new energy eps + U, new pitch
    from p_perp = const, reflection (xi -> -xi, same cell) if they cannot climb.
    In u = xi^2 the flux inside a xi cell is uniform and the map is linear:
        1 - u' = (1 - u) p^2 / p'^2 ,
    so the landing fractions are exact interval overlaps (as in streaming.py).
    Energy landing (remap=): the bin's electrons are spread over the bin with a reconstructed
    profile ('exp': linear in log f, the default; 'linear'; 'flat'), the interval is shifted by U
    and shared among the target bins it overlaps; an exact-energy tilt then makes the landed energy
    exactly eps + U (number unchanged). 'point': all at the label, two-bin split (Test 16).
  * Every comparison between neighbouring cells is made at EQUAL TOTAL ENERGY: the collided
    even-spread face value and gradient, the survival correction and the MUSCL slopes.
    Values at a shifted energy: log-linear interpolation of f in eps (exact for exp(-eps/T)).
    -> the collided gradient carries the ohmic drift, and a Boltzmann profile
       n ~ exp(e phi / T) gives zero collided flux exactly.
    Slopes use the previous step's U (Us), so each face depends on its own U only.
  * U_f: total electron number flux through the face = target (the plasma's flux).
    One monotone scalar root per face; the update is the convex blend of the two bracket
    solutions, so the face flux equals the target to round-off.

Walls: specular reflection, no field (as in Coupled._stream_rhs).
"""
import numpy as np
from grid import phat_of_kev, eps_kev


def _mc(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(np.minimum(2 * abs(a), 2 * abs(b)), 0.5 * abs(a + b)), 0.0)


class FaceField:
    def __init__(self, cp, well_balanced=True, remap='exp', slope_U='hybrid', relax=0.2):
        """slope_U: the potential step used to compare neighbours in the MUSCL slopes.
          'lag'      : the previous step's solved field (exact in any steady state; unstable with strong
                       T gradients in the coupled code: the slope -> U map has gain > 1, Test 21)
          'estimate' : the local pressure-balance step  Tbar ln(n_R/n_L) + (T_R - T_L)  from this step's
                       cells (no feedback from the solve; exact for the isothermal Boltzmann state, but
                       wrong where E|| is not set by pressure: Ohmic return current gave E = 0.46 E_Ohm)
          'hybrid'   : this step's estimate + the previous step's remainder (U_solved - its estimate):
                       exact in any steady state; only the non-pressure part is lagged, and it relaxes
                       toward the solved one by a fraction relax per step (damps the slope -> U feedback)
        remap: how a bin's electrons land in energy after gaining U (see energy_matrix):
        'exp' (default), 'maxw' (the source cell's Maxwellian shape), 'point' (all at the bin label, two-bin
        split), 'flat', 'linear' (in f), 'exp' (linear in log f)."""
        self.cp, self.g = cp, cp.g
        g = self.g
        self.remap = remap
        self.slope_U = slope_U
        self.relax = relax
        self.utol = 0.0                                # >0: stop when the bracket is narrower than utol*T (1e-7 moved E by 2e-4 over 79 Test-21 steps; off)
        self.hrel = 1e-2                               # half-width of the first bracket around the previous U, in T (widened x4 until it brackets)
        self.ee = eps_kev(g.pe)                        # energy edges of the bins (0 if the grid starts at p = 0)
        self.tilt_fallback = 0
        J = g.nxi
        assert J % 2 == 0, 'needs an xi edge at 0'
        Jh = J // 2
        self.Jh = Jh
        self.jp = Jh + np.arange(Jh)                   # xi > 0 cells, ordered by |xi|
        self.jn = Jh - 1 - np.arange(Jh)               # their mirror images (xi < 0)
        ue = g.xe[Jh:]**2                              # u = xi^2 edges of the |xi| cells
        self.ua, self.ub = ue[:-1], ue[1:]
        self.pk = phat_of_kev(g.eps)                   # momentum of each energy label
        self.vxi = g.v[:, None] * g.xi1[None, self.jp] # (K, Jh)  > 0
        self.w = 0.5 * g.dxi[self.jp]                  # even-spread share of a xi cell (same for its mirror)
        self.vol = g.Vp[:, None] * g.dxi[None, :]      # phase volume of (k, j)
        self.vol1 = 2.0 * g.Vp[:, None]                # phase volume of a whole speed bin
        self.wb = well_balanced                        # False: compare neighbours at equal KINETIC energy

    # ---------------- values of a neighbour at equal total energy ----------------
    def shift(self, G, U, vol, T):
        """Content, at the energy labels eps_k + U, of the population with content G (m, K, J'),
        read relative to that population's own Maxwellian (the grid's definition, temperature T (m,)):
        h = G / (vol m(T)) is interpolated log-linearly in energy, and the result is
        h(eps_k + U) * (the Maxwellian's content of bin k shifted by U) = h * exp(-U/T) m_k(T) vol.
        Exact for a Maxwellian at any T (h = const), with either grid definition."""
        if not self.wb:
            return G
        eps, K = self.g.eps, self.g.nk
        lm = self.g.log_m(T)                                            # (m, K)
        lh = np.log(np.maximum(G / vol, 1e-300)) - lm[:, :, None]
        e = eps[None, :] + U[:, None]
        i = np.clip(np.searchsorted(eps, e) - 1, 0, K - 2)
        t = (e - eps[i]) / (eps[i + 1] - eps[i])
        ib = np.broadcast_to(i[:, :, None], lh.shape)
        l0 = np.take_along_axis(lh, ib, axis=1)
        d = np.take_along_axis(lh, ib + 1, axis=1) - l0
        d = np.where(t[:, :, None] > 1, np.minimum(d, 0.0), d)     # never extrapolate upward past the top
        return np.exp(np.minimum(l0 + t[:, :, None] * d + (lm - U[:, None] / T[:, None])[:, :, None], 700.0)) * vol

    # ---------------- crossing: pass fraction, pitch and energy landing ----------------
    def crossing(self, G):
        """Pass fraction (m, K, Jh) for electrons of each (k, |xi| cell) gaining G (m,) keV."""
        e = self.g.eps[None, :] + G[:, None]
        ok = e > 0
        r = np.where(ok, (self.pk[None, :] / phat_of_kev(np.where(ok, e, 1.0)))**2, np.inf)   # p^2 / p'^2
        uc = np.clip(1.0 - 1.0 / r, 0.0, 1.0)                   # need u = xi^2 >= uc to pass
        lo = np.maximum(self.ua[None, None, :], uc[:, :, None])
        pas = np.clip((self.ub - lo) / (self.ub - self.ua), 0.0, 1.0)
        return pas, r, lo

    def landing(self, G):
        """pas (m,K,Jh); M (m,K,Jh,Jh): share of the source flux landing in each destination |xi|
        cell (rows sum to pas exactly); Emat (m,K,K): energy split of eps_k + G over two bins."""
        g = self.g
        pas, r, lo = self.crossing(G)
        rr = np.where(np.isfinite(r), r, 1.0)[:, :, None, None]
        mlo = 1.0 - (1.0 - lo[..., None]) * rr
        mhi = 1.0 - (1.0 - self.ub[None, None, :, None]) * rr
        ov = np.clip(np.minimum(mhi, self.ub[None, None, None, :]) - np.maximum(mlo, self.ua[None, None, None, :]), 0.0, None)
        M = ov / (rr * (self.ub - self.ua)[None, None, :, None])
        M = np.where(pas[..., None] > 0, M, 0.0)
        s = M.sum(-1)
        M *= np.where(s > 0, pas / np.where(s > 0, s, 1.0), 0.0)[..., None]
        e = g.eps[None, :] + G[:, None]
        i = np.clip(np.searchsorted(g.eps, e) - 1, 0, g.nk - 2)
        a = np.clip((g.eps[i + 1] - e) / (g.eps[i + 1] - g.eps[i]), 0.0, 1.0)
        Em = np.zeros(e.shape + (g.nk,))
        np.put_along_axis(Em, i[..., None], a[..., None], axis=2)
        np.put_along_axis(Em, i[..., None] + 1, (1.0 - a)[..., None], axis=2)
        return pas, M, Em

    # ---------------- energy landing by reconstruction ----------------
    def energy_matrix(self, G, Y, T=None):
        """Energy landing of each source bin k (edges a_k, b_k) after gaining G (m,): the bin's
        electrons are spread inside [a_k, b_k] with a reconstructed profile, the interval is shifted
        by G, and each target bin gets the part that falls inside it. Y (m, K): the crossing number per
        source bin, used for the profile slopes.  Profiles (per unit energy, content preserved):
          flat   : constant;
          linear : g0 + s (eps - mid), s from the neighbours (MC limiter), never negative;
          exp    : g0 exp(sig (eps - mid)), sig from the neighbours of log g (MC limiter);
          maxw   : the source cell's own Maxwellian shape p(eps)^2 exp(-eps/T) (flux per unit energy),
                   T (m,) = the source cell's temperature; a Maxwellian lands as a Maxwellian.
        Then an exact-energy tilt: w_m -> w_m (1 + lam (eps_m - <eps>_w)) keeps the number and
        makes the landed energy exactly eps_k + G; if that would go negative, the two-bin split."""
        g, ee, eps, K = self.g, self.ee, self.g.eps, self.g.nk
        a, b = ee[:-1], ee[1:]
        de, mid = b - a, 0.5 * (a + b)
        gb = np.maximum(Y, 0.0) / de                                    # mean density per unit energy
        dc = np.diff(mid)
        if self.remap == 'linear':
            d = np.diff(gb, axis=1) / dc
            s = np.zeros_like(gb); s[:, 1:-1] = _mc(d[:, :-1], d[:, 1:])
            s = np.clip(s, -2 * gb / de, 2 * gb / de)                   # profile >= 0 at both edges
        elif self.remap == 'exp':
            lg = np.log(np.maximum(gb, 1e-300))
            d = np.diff(lg, axis=1) / dc
            s = np.zeros_like(gb); s[:, 1:-1] = _mc(d[:, :-1], d[:, 1:])
            s = np.where(gb > 0, s, 0.0)
            s = np.clip(s, -40.0 / de, 40.0 / de)                        # at most e^40 across a bin (sharp edges)
        else:
            s = np.zeros_like(gb)
        # overlap of the shifted interval of source k with target bin m, in source coordinates
        x = np.maximum(a[None, :, None], (a[None, None, :] - G[:, None, None]))      # (m, k, target)
        y = np.minimum(b[None, :, None], (b[None, None, :] - G[:, None, None]))
        ok = y > x
        x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
        sk = s[:, :, None]; mk = mid[None, :, None]
        if self.remap == 'maxw':
            xq, wq = np.polynomial.legendre.leggauss(8)
            Tq = T[:, None, None, None]
            def integ(lo, hi, ref):                                     # int_lo^hi p^2 exp(-(e - ref)/T) de
                ev = lo[..., None] + (hi - lo)[..., None] * 0.5 * (xq + 1.0)
                return np.sum(0.5 * (hi - lo)[..., None] * wq * phat_of_kev(ev)**2 * np.exp(-(ev - ref[..., None]) / Tq), -1)
            ref = np.broadcast_to(a[None, :, None], x.shape)
            I = integ(x, y, ref)
            A0 = np.broadcast_to(a[None, :, None], (len(G), len(a), 1)); B0 = np.broadcast_to(b[None, :, None], A0.shape)
            Itot = integ(A0, B0, A0)[:, :, 0]
        elif self.remap == 'exp':
            ss = np.where(np.abs(sk) * de[None, :, None] < 1e-8, 1.0, sk)
            # int_x^y exp(s (e - mid)) de, normalised by its value over the whole source bin
            I = np.where(np.abs(sk) * de[None, :, None] < 1e-8, y - x,
                         np.exp(ss * (x - mk)) * np.expm1(ss * (y - x)) / ss)
            Itot = np.where(np.abs(s) * de < 1e-8, de, np.exp(np.where(s == 0, 1.0, s) * (a - mid)) * np.expm1(s * de) / np.where(s == 0, 1.0, s))
        elif self.remap == 'linear':
            I = (y - x) * (gb[:, :, None] + sk * (0.5 * (x + y) - mk))
            Itot = gb * de
        else:
            I = y - x
            Itot = np.broadcast_to(de, gb.shape)
        W = np.where(ok, I, 0.0) / np.where(Itot > 0, Itot, 1.0)[:, :, None]
        tot = W.sum(2)
        W = W / np.where(tot > 0, tot, 1.0)[:, :, None]                 # parts below 0 / above the top: renormalised
        # exact-energy tilt
        target = eps[None, :] + G[:, None]
        mean = np.einsum('fkm,m->fk', W, eps)
        var = np.einsum('fkm,fkm->fk', W, (eps[None, None, :] - mean[:, :, None])**2)
        lam = np.where(var > 0, (target - mean) / np.where(var > 0, var, 1.0), 0.0)
        Wt = W * (1.0 + lam[:, :, None] * (eps[None, None, :] - mean[:, :, None]))
        bad = (Wt.min(2) < 0) | ((var <= 0) & (np.abs(target - mean) > 1e-12 * np.abs(target))) | (tot <= 0)
        _, _, Ept = self.landing(G)                                     # two-bin split (exact) as the fallback
        self.tilt_fallback += int(np.sum(bad & (Y > 0) & (target > 0)))
        self.last_bad = bad & (target > 0)
        return np.where(bad[:, :, None], Ept, Wt)

    # ---------------- face states (everything that does not depend on U) ----------------
    def prepare(self, F, Us, dt, nuD):
        """Everything that does not depend on this step's U. MUSCL slopes compare neighbours at equal
        total energy with the previous step's field Us (exact in any steady state; the lag is
        forgotten within about one cell-crossing time of the electrons). Using the current U in the
        slopes would couple the faces and make the face flux non-monotone in U (the limiter
        switches to steep slopes), so it is not done."""
        cp, jp, jn = self.cp, self.jp, self.jn
        ns, mir = cp.ns, cp.mirror
        U_in = np.array(Us, float)                                      # linearisation point of the lean
        m = lambda X: X[..., mir]
        n = F.sum((1, 2))
        T = self.g.T_of(self.g.energy(F) / n)                          # each cell's own Maxwellian
        self.T = T
        self.Tg = np.concatenate([T[:1], T, T[-1:]])
        gh = getattr(self, 'ghosts', None)                             # open ends: (left, right) ghost contents (K, J)
        GL, GR = (m(F[:1]), m(F[-1:])) if gh is None else (gh[0][None], gh[1][None])
        self.open = gh is not None
        self.fs = slice(0, ns + 1) if self.open else slice(1, ns)        # faces that carry a field
        if gh is not None:
            Tgh = self.g.T_of(np.array([self.g.energy(gh[0]) / gh[0].sum(), self.g.energy(gh[1]) / gh[1].sum()]))
            self.Tg = np.concatenate([Tgh[:1], T, Tgh[1:]])
        if self.slope_U in ('estimate', 'hybrid'):
            Tf = 0.5 * (T[:-1] + T[1:])
            Ue = np.concatenate([[0.0], Tf * np.log(n[1:] / n[:-1]) + (T[1:] - T[:-1]), [0.0]])
            if self.slope_U == 'hybrid' and getattr(self, '_Ue_prev', None) is not None:
                # remainder used in the slopes relaxes toward the solved one: R <- R + theta (R_solved - R)
                Rs = Us - self._Ue_prev
                R = getattr(self, '_R', None)
                self._R = Rs if R is None else R + self.relax * (Rs - R)
                Us = Ue + self._R
            else:
                Us = Ue
            self._Ue_set = Ue
        if cp.order == 2:
            Fl_ = np.concatenate([GL, self.shift(F[:-1], -Us[1:-1], self.vol, T[:-1])])   # left nb at equal total energy
            Fr_ = np.concatenate([self.shift(F[1:], Us[1:-1], self.vol, T[1:]), GR])    # right nb
            sl = _mc(F - Fl_, Fr_ - F)
        else:
            sl = np.zeros_like(F)
        Fg = np.concatenate([GL, F, GR])                                # ghost-extended
        if gh is None:                                                  # walls: mirror images
            slg = np.concatenate([-m(sl[:1]), sl, -m(sl[-1:])])
            FRg = np.concatenate([m(F[:1] - 0.5 * sl[:1]), F + 0.5 * sl, m(F[-1:] - 0.5 * sl[-1:])])
            FLg = np.concatenate([m(F[:1] + 0.5 * sl[:1]), F - 0.5 * sl, m(F[-1:] + 0.5 * sl[-1:])])
        else:                                                           # open: flat ghost cells
            z = np.zeros_like(F[:1])
            slg = np.concatenate([z, sl, z])
            FRg = np.concatenate([GL, F + 0.5 * sl, GR])
            FLg = np.concatenate([GL, F - 0.5 * sl, GR])
        nug = np.concatenate([nuD[:1], nuD, nuD[-1:]])
        nuf = 0.5 * (nug[:-1] + nug[1:])
        A, C, E = cp.ugks_weights(nuf * dt, dt)
        P = np.exp(-nuf * dt)
        L, R = slice(0, ns + 1), slice(1, ns + 2)                      # face f: left cell f, right cell f+1 (ghost index)
        self.p = dict(
            dt=dt, A=A[..., None], C=C[..., None], E=E[..., None], P=P[..., None],
            NL=Fg[L].sum(2), NR=Fg[R].sum(2),                  # bin totals of the two cells
            Nl=FRg[L].sum(2), Nr=FLg[R].sum(2),                # bin totals of the two face states
            sNL=slg[L].sum(2), sNR=slg[R].sum(2),
            upP=FRg[L][:, :, jp], slP=slg[L][:, :, jp], srcP=Fg[L][:, :, jp],   # + movers, left labels
            upM=FLg[R][:, :, jn], slM=slg[R][:, :, jn], srcM=Fg[R][:, :, jn])   # - movers, right labels
        self.p['lean'] = None
        if getattr(self, 'lean', None) is not None:
            self.p['lean'] = self._lean(Fg, U_in, nuf, A, ds=cp.ds)

    def _lean(self, Fg, U0, nuf, A, ds):
        """Lean picked up during the step with the FULL collision operator (energy diffusion + pitch +
        e-e momentum return). With nu_D alone, the free-flight term (weight E = <t e^{-nu t}>) and the
        collided term (weight C) add up to  (E + C) = (1 - A)/nu_D:  lean = -(1 - A) S / nu_D,
        S = v xi d f0/ds (even-spread share). The full operator replaces -S/nu_D by its steady response
        L^{-1} S (Chapman-Enskog: L G = S), so the correction added in contents() is
            Delta(U) = (1 - A) [L^{-1} S + S / nu_D](U),   linear in U about U0:  Q0 + (U - U0) Q1.
        Exact for a pitch-only L at every dt (Delta = 0), exact for dt >> tau (A -> 0: lean = L^{-1} S
        plus the never-collided A F_up), and O(nu dt) on an O(nu dt) term for dt << tau.
        L is built from the face plasma (average of the two cells); d f0/ds is compared at equal total
        energy (both frames averaged), so it carries the field.
        self.lean = dict(col=Collisions, ni=(ns,) or None, nuD=None or 'face' (Lorentz test: L = pitch
        with this face's nu_D), energy=True)."""
        lp, g, ns = self.lean, self.g, self.cp.ns
        L, R = slice(0, ns + 1), slice(1, ns + 2)
        NL, NR = Fg[L].sum(2), Fg[R].sum(2)
        TL, TR = self.Tg[:-1], self.Tg[1:]
        sh = lambda N, u, T: self.shift(N[:, :, None], u, self.vol1, T)[:, :, 0]
        dNa = lambda U: 0.5 * ((sh(NR, U, TR) - NL) + (NR - sh(NL, -U, TL))) / ds
        e = 1e-4 * 0.5 * (TL + TR)
        d0, d1 = dNa(U0), (dNa(U0 + e) - dNa(U0 - e)) / (2 * e)[:, None]
        on = np.zeros(ns + 1, bool); on[self.fs] = True                 # faces that carry a flux
        d0[~on] = 0.0; d1[~on] = 0.0
        vw = (g.v[:, None] * g.xi1[None, :] * 0.5 * g.dxi[None, :])[None]   # v xi * even-spread share
        S = np.stack([vw * d0[:, :, None], vw * d1[:, :, None]], -1)      # (nf, K, J, 2)
        Fbar = 0.5 * (Fg[L] + Fg[R])
        ni = lp.get('ni')
        if ni is not None:
            nig = np.concatenate([ni[:1], ni, ni[-1:]])
            ni = 0.5 * (nig[:-1] + nig[1:])
        nuD = nuf if lp.get('nuD') == 'face' else None
        G = lp['col'].lean_solve(Fbar, S, ni=ni, nuD=nuD, energy=lp.get('energy', True), mirror=self.cp.mirror)
        D = (G + S / nuf[:, :, None, None]) * (1.0 - A)[:, :, None, None]
        return dict(U0=U0, Q0=D[..., 0], Q1=D[..., 1])

    def contents(self, U):
        """Number crossing (leaving the source cell) per bin during dt, at all faces 0..ns:
        Xp (ns+1, K, Jh) + movers from the left cell, Xm - movers from the right cell."""
        p, ds, w, vxi = self.p, self.cp.ds, self.w, self.vxi
        dt, A, C, E, P = p['dt'], p['A'], p['C'], p['E'], p['P']
        sh = lambda N, u, T: self.shift(N[:, :, None], u, self.vol1, T)[:, :, 0]
        TL, TR = self.Tg[:-1], self.Tg[1:]
        out = []
        for sgn in (+1, -1):
            if sgn > 0:      # + movers, in left-cell labels; the right cell seen at eps + U
                Nown, Noth, Nl_own, Nr_oth = p['NL'], sh(p['NR'], U, TR), p['Nl'], sh(p['Nr'], U, TR)
                dN = (Noth - Nown) / ds                           # d f0 / ds along +s
                sNo, up, sl, src = p['sNL'], p['upP'], p['slP'], p['srcP']
            else:            # - movers, in right-cell labels; the left cell seen at eps - U
                Nown, Noth, Nl_own, Nr_oth = p['NR'], sh(p['NL'], -U, TL), p['Nr'], sh(p['Nl'], -U, TL)
                dN = (Nown - Noth) / ds
                sNo, up, sl, src = p['sNR'], p['upM'], p['slM'], p['srcM']
            vx = sgn * vxi                                        # signed v xi
            Nf = 0.5 * (Nown + Noth)
            # survival correction (see Coupled._stream_rhs): continuous even-spread value and slope
            Fup = up - (1.0 - P) * (Nl_own - 0.5 * (Nl_own + Nr_oth))[:, :, None] * w
            slu = sl - (1.0 - P) * w * (sNo - dN * ds)[:, :, None]
            Ff = (A * Fup - vx * E * slu / ds
                  + (1.0 - A) * Nf[:, :, None] * w - vx * C * dN[:, :, None] * w)
            if p['lean'] is not None:                             # full-operator lean (see _lean)
                jj = self.jp if sgn > 0 else self.jn
                lq = p['lean']
                Ff = Ff + lq['Q0'][:, :, jj] + (U - lq['U0'])[:, None, None] * lq['Q1'][:, :, jj]
            Ff = np.maximum(Ff, 0.0)
            X = dt / ds * vxi * Ff
            X = np.where(X > src, src, X)                         # positivity: outflow <= content
            out.append(X)
        return out

    # ---------------- the field: one scalar root per interior face ----------------
    def solve(self, F, dt, nuD, Us=None, target=None, passes=1, **kw):
        """Returns dF (the streaming + field change of F over dt) and U (ns+1, walls 0).
        target: electron number flux at interior faces.  passes: the slopes compare neighbours at
        equal total energy with the field of the previous pass (first pass: Us, the previous step's)."""
        if Us is None:                  # no previous field: the isothermal (Boltzmann) estimate T ln(n_R/n_L)
            n = F.sum((1, 2)); T = 2.0 / 3.0 * self.g.energy(F) / n
            Us = np.concatenate([[0.0], 0.5 * (T[:-1] + T[1:]) * np.log(n[1:] / n[:-1]), [0.0]])
        for _ in range(passes):
            dF, Us = self._solve(F, dt, nuD, Us, target, **kw)
        self._Ue_prev = getattr(self, '_Ue_set', None)          # estimate that goes with this step's solved U
        return dF, Us

    def _solve(self, F, dt, nuD, Us=None, target=None, tol=1e-14, maxit=200):
        cp, g = self.cp, self.g
        ns, ds = cp.ns, cp.ds
        Us = np.zeros(ns + 1) if Us is None else Us
        self.prepare(F, Us, dt, nuD)
        # faces with a field: interior faces (walls), or all faces (open ends: the ghost cell is a
        # reservoir, and the end face's field makes its net electron flux equal the plasma's too)
        self.open = getattr(self, 'ghosts', None) is not None
        fs = slice(0, ns + 1) if self.open else slice(1, ns)
        nf = ns + 1 if self.open else ns - 1
        tgt = np.zeros(nf) if target is None else target
        full = (lambda u: u) if self.open else (lambda u: np.concatenate([[0.0], u, [0.0]]))
        self.fs = fs

        def resid(u):
            Xp, Xm = self.contents(full(u))
            Gam = self.exchange(u, Xp[fs], Xm[fs], flux_only=True)
            Gp = (Xp[fs] * self.crossing(u)[0]).sum((1, 2))
            Gm = (Xm[fs] * self.crossing(-u)[0]).sum((1, 2))
            return (Gam - tgt * dt / ds) / (dt / ds), (Gp + Gm) / (dt / ds) + 1e-300

        Tg = self.Tg
        h = self.hrel * 0.5 * (Tg[:-1] + Tg[1:])[fs]
        u0 = Us[fs]
        ua, ub = u0 - h, u0 + h
        ra, sc = resid(ua); rb, _ = resid(ub)
        for it in range(80):                                      # bracket: r increases with U
            bad_a, bad_b = ra > 0, rb < 0
            if not (bad_a.any() or bad_b.any()):
                break
            step = h * 4.0**(it + 1)
            if bad_a.any():                                       # re-evaluate only the side that failed;
                ub = np.where(bad_a, ua, ub); rb = np.where(bad_a, ra, rb)    # the failed end becomes the other end
                ua = np.where(bad_a, ua - step, ua)
                ra_n, _ = resid(ua); ra = np.where(bad_a, ra_n, ra)
            if bad_b.any():
                ua = np.where(bad_b, ub, ua); ra = np.where(bad_b, rb, ra)
                ub = np.where(bad_b, ub + step, ub)
                rb_n, _ = resid(ub); rb = np.where(bad_b, rb_n, rb)
        else:
            raise RuntimeError('E|| bracket failed')
        fa, fb, side = ra.copy(), rb.copy(), np.zeros(nf)
        for self.iters in range(maxit):                           # Illinois (safeguarded false position)
            # the final blend of the two bracket solutions makes the face flux = target exactly whatever
            # the width; the width only sets how well U itself is known (cf. Collisions._root_warm)
            done = (np.minimum(-ra, rb) <= tol * sc) | (ub - ua <= np.maximum(1e-15 * (np.abs(ua) + np.abs(ub) + h), self.utol * h / self.hrel))
            if done.all():
                break
            uc = np.where(fb != fa, ub - fb * (ub - ua) / np.where(fb != fa, fb - fa, 1.0), 0.5 * (ua + ub))
            uc = np.where((uc > ua) & (uc < ub), uc, 0.5 * (ua + ub))
            uc = np.where(done, ua, uc)
            rc, _ = resid(uc)
            left = (rc <= 0) & ~done
            right = (rc > 0) & ~done
            ua = np.where(left, uc, ua); ra = np.where(left, rc, ra); fa = np.where(left, rc, fa)
            ub = np.where(right, uc, ub); rb = np.where(right, rc, rb); fb = np.where(right, rc, fb)
            fb = np.where(left & (side < 0), 0.5 * fb, fb); fa = np.where(right & (side > 0), 0.5 * fa, fa)
            side = np.where(left, -1, np.where(right, 1, side))
        lam = np.where(rb > ra, -ra / np.where(rb > ra, rb - ra, 1.0), 0.0)    # (1-lam) r_a + lam r_b = 0
        # blend per face (transfer() returns the per-face pieces)
        dF = np.zeros_like(F); Wf = np.zeros(nf); self.bnd_in = self.bnd_out = 0.0
        for (dL, dR, wk), wt in ((self.transfer(F, full(ua)), 1.0 - lam), (self.transfer(F, full(ub)), lam)):
            dL, dR = wt[:, None, None] * dL, wt[:, None, None] * dR
            if self.open:              # face f: left cell f-1, right cell f; ghost sides are discarded
                dF += dL[1:]; dF += dR[:-1]
                self.bnd_in += float(np.einsum('kj,k->', dR[0], g.eps) + np.einsum('kj,k->', dL[-1], g.eps))
            else:
                dF[:-1] += dL; dF[1:] += dR
            Wf += wt * wk
        if self.open:
            self.end_work = Wf[[0, -1]]                           # field work at the two end faces
            Wf = Wf[1:-1]
        else:
            dF += self._walls()
        self.U = full((1.0 - lam) * ua + lam * ub)
        self.face_work = Wf                                       # keV/cm^3 gained at each interior face
        self.face_resid = (1.0 - lam) * ra + lam * rb
        return dF, self.U

    def transfer(self, F, U):
        Xp, Xm = self.contents(U)
        fs = self.fs
        return self.exchange(U[fs], Xp[fs], Xm[fs])

    def exchange(self, u, Xp, Xm, flux_only=False):
        """Electrons crossing the interior faces (gain u L->R).  Xp: + movers leaving the left cell,
        Xm: - movers leaving the right cell (own labels, before the pass/reflect split).

        Net crossing is counted on ONE set of phase-space elements for both directions, so that the
        two directions cancel element by element in an equilibrium (Liouville: f is the same along
        a trajectory, and the flux measure p_perp dp_perp deps is the same on both sides):
          half A, left-cell elements (k, q): out  P = Xp * pass,
                  back Q = meas(k,q) * sum_q' M[k,q,q'] * yR(eps_k + u, q'),  y = X / meas
          half B, right-cell elements: the mirror image.
        Each half conserves number and energy exactly; the face uses the average of the two.
        Reflections (cannot climb) stay in their own cell and labels.
        Returns the net number crossing L->R per face (flux_only) or (dL, dR, work)."""
        g, jp, jn = self.g, self.jp, self.jn
        meas = g.v[:, None] * g.Vp[:, None] * g.xi1[None, jp] * g.dxi[None, jp]   # flux measure of (k, |xi| cell)
        one = np.ones((g.nk, 1))
        pp, Mp, Ep = self.landing(u)
        pm, Mm, Em = self.landing(-u)
        TL, TR = self.Tg[:-1][self.fs], self.Tg[1:][self.fs]
        yR = self.shift(Xm / meas, u, one, TR)                    # right cell's - movers, at eps_k + u
        yL = self.shift(Xp / meas, -u, one, TL)                   # left cell's + movers, at eps_m - u
        # half A (left elements): back-flow from each right |xi| cell q' into left element (k, q)
        backA = meas[None, :, :, None] * Mp * yR[:, :, None, :]   # (f, k, q, q')
        # half B (right elements)
        backB = meas[None, :, :, None] * Mm * yL[:, :, None, :]   # (f, m, q', q)
        split = lambda Y, Emat: np.einsum('fkr,fkm->fmr', Y, Emat)  # energy landing (number and energy exact)
        if self.remap != 'point':      # profile from the electrons crossing in each direction (both halves)
            Ep = self.energy_matrix(u, 0.5 * ((Xp * pp).sum(2) + backA.sum((2, 3))), TL)
            Em = self.energy_matrix(-u, 0.5 * ((Xm * pm).sum(2) + backB.sum((2, 3))), TR)
        # Positivity of the back-flows: they are read from the other cell at shifted energies and taken
        # from its bins through the energy split, so at a sharp edge (e.g. the top of a beam) they can
        # ask more of a bin than it holds. Each bin can give at most what is left after its own outflow;
        # a back-flow element is scaled by the smallest such factor among the bins it draws from (its
        # arrival is scaled with it: number and energy stay exact). theta = 1 in any smooth state.
        def limit(back, X, pas, src, Emat, Mmat):
            take = 0.5 * split(back.sum(2), Emat)                     # (f, bin, |xi| cell) asked of the other cell
            avail = np.maximum(src - X * (1.0 - pas) - 0.5 * X * pas, 0.0)   # minus what leaves in its own labels
            th = np.where(take > avail, avail / np.where(take > avail, take, 1.0), 1.0)   # no divide where unused
            Bq = np.min(np.where(Emat[..., None] > 0, th[:, None, :, :], 1.0), axis=2)   # (f, k, q'): over bins m
            return np.min(np.where(Mmat > 0, Bq[:, :, None, :], 1.0), axis=3)            # (f, k, q): over q'
        fs = self.fs
        thA = limit(backA, Xm, pm, self.p['srcM'][fs], Ep, Mp)
        thB = limit(backB, Xp, pp, self.p['srcP'][fs], Em, Mm)
        backA = backA * thA[..., None]; backB = backB * thB[..., None]
        self.theta_min = min(float(thA.min()), float(thB.min()))
        if flux_only:
            return 0.5 * ((Xp * pp).sum((1, 2)) - backA.sum((1, 2, 3))) + 0.5 * (backB.sum((1, 2, 3)) - (Xm * pm).sum((1, 2)))
        nf = len(u)
        dL = np.zeros((nf, g.nk, g.nxi)); dR = np.zeros_like(dL)
        # reflections (own cell, own labels)
        dL[:, :, jp] -= Xp * (1.0 - pp); dL[:, :, jn] += Xp * (1.0 - pp)
        dR[:, :, jn] -= Xm * (1.0 - pm); dR[:, :, jp] += Xm * (1.0 - pm)
        # half A: left labels; the right cell is reached at eps_k + u
        dL[:, :, jp] -= 0.5 * Xp * pp
        dL[:, :, jn] += 0.5 * backA.sum(3)
        dR[:, :, jp] += 0.5 * split(np.einsum('fkq,fkqr->fkr', Xp, Mp), Ep)
        dR[:, :, jn] -= 0.5 * split(backA.sum(2), Ep)
        # half B: right labels; the left cell is reached at eps_m - u
        dR[:, :, jn] -= 0.5 * Xm * pm
        dR[:, :, jp] += 0.5 * backB.sum(3)
        dL[:, :, jn] += 0.5 * split(np.einsum('fkq,fkqr->fkr', Xm, Mm), Em)
        dL[:, :, jp] -= 0.5 * split(backB.sum(2), Em)
        work = np.einsum('fkj,k->f', dL + dR, g.eps)
        return dL, dR, work

    def _walls(self):
        """End faces (no field). Walls: what leaves comes back mirrored. Open (self.ghosts set): what
        leaves is gone, and the ghost cells' electrons come in. Energy in/out (keV/cm^3 of the end
        cell) kept in self.bnd_in / self.bnd_out."""
        cp, g = self.cp, self.g
        Xp, Xm = self.contents(np.zeros(cp.ns + 1))
        d = np.zeros((cp.ns, g.nk, g.nxi))
        d[0][:, self.jn] -= Xm[0]; d[-1][:, self.jp] -= Xp[-1]
        if getattr(self, 'ghosts', None) is None:
            d[0][:, self.jp] += Xm[0]; d[-1][:, self.jn] += Xp[-1]
            self.bnd_in = self.bnd_out = 0.0
        else:
            d[0][:, self.jp] += Xp[0]; d[-1][:, self.jn] += Xm[-1]
            e = g.eps[:, None]
            self.bnd_in = float(np.sum(e * Xp[0]) + np.sum(e * Xm[-1]))
            self.bnd_out = float(np.sum(e * Xm[0]) + np.sum(e * Xp[-1]))
            self.bnd_nin = float(Xp[0].sum() + Xm[-1].sum()); self.bnd_nout = float(Xm[0].sum() + Xp[-1].sum())
        return d
