"""
Parallel streaming of tier-2 electrons along a 1D field line s, with the mirror force.

Geometry: a flux tube with cross-section A(s) ∝ 1/B(s).  State N[i, k, j] = number of
electrons in spatial cell i (tube segment volume V_i = A_i ds_i) and momentum cell (k, j).

Two treatments of the mirror force (static B, no E∥ here; p is unchanged by both):

  'remap' : mirror force applied AT FACES.  At fixed p, mu conservation gives
            1 - xi'^2 = (1 - xi^2) * B_dst / B_src  (sign of xi kept), or reflection if that
            would exceed 1.  Each face carries a precomputed matrix (independent of p) that
            distributes the outflow of every source xi cell over destination xi cells, plus a
            reflected fraction that returns to the mirror-image xi cell of the source.
  'plain' : particles keep xi when crossing faces; the mirror force is a xi-advection flux
            xi_dot = -v (1 - xi^2)/2 * d ln B/ds inside each cell (first-order upwind).

Both are first-order upwind in space; number and energy (bin labels) are exactly conserved,
except for what leaves through absorbing ends.
"""
import numpy as np


class FieldLine:
    def __init__(self, s_edges, Bfun, g):
        self.g = g
        self.se = s_edges
        self.sc = 0.5 * (s_edges[1:] + s_edges[:-1])
        self.ds = np.diff(s_edges)
        self.Bc = Bfun(self.sc)
        self.Bf = Bfun(s_edges)
        self.Af = 1.0 / self.Bf                     # face areas (flux tube)
        self.V = self.ds / self.Bc                  # cell volumes (A_c ds)
        self.ns = len(self.sc)
        J = g.nxi
        self.mirror_idx = np.arange(J)[::-1]        # xi -> -xi on the symmetric grid
        # remap matrices for every interior face, for + movers (L->R) and - movers (R->L)
        self.Mp, self.Rp = [], []
        self.Mm, self.Rm = [], []
        for f in range(1, self.ns):
            BL, BR = self.Bc[f - 1], self.Bc[f]
            M, R = self._remap_matrix(BR / BL, sign=+1)
            self.Mp.append(M); self.Rp.append(R)
            M, R = self._remap_matrix(BL / BR, sign=-1)
            self.Mm.append(M); self.Rm.append(R)
        self.Mp, self.Rp = np.array(self.Mp), np.array(self.Rp)
        self.Mm, self.Rm = np.array(self.Mm), np.array(self.Rm)

    def _remap_matrix(self, ratio, sign):
        """Fractions of the outflow of source xi-cell j (moving with given sign) landing in
        destination xi-cell m, assuming content uniform in xi inside the source cell.
        Works on |xi|; returns M[j, m] and reflected fraction R[j]."""
        g = self.g
        xe = g.xe
        J = g.nxi
        M = np.zeros((J, J))
        R = np.zeros(J)
        # |xi| map:  u' = sqrt(1 - (1-u^2) r) , defined for u >= uc = sqrt(max(0, 1 - 1/r))
        uc = np.sqrt(max(0.0, 1.0 - 1.0 / ratio))

        def preimage(up):   # |xi| in source that maps to destination |xi| = up
            return np.sqrt(np.clip(1.0 - (1.0 - up**2) / ratio, 0.0, 1.0))

        for j in range(J):
            a, b = xe[j], xe[j + 1]
            if sign * 0.5 * (a + b) <= 0:
                continue                             # not moving toward this face
            ua, ub = sorted((abs(a), abs(b)))        # source |xi| interval
            w = ub - ua
            # reflected part: |xi| < uc
            R[j] = max(0.0, min(ub, uc) - ua) / w
            lo = max(ua, uc)
            if lo >= ub:
                continue
            # destination cells: same sign as source
            for m in range(J):
                c, d = xe[m], xe[m + 1]
                if sign * 0.5 * (c + d) <= 0:
                    continue
                uc_lo, uc_hi = sorted((abs(c), abs(d)))
                pa, pb = preimage(uc_lo), preimage(uc_hi)  # source |xi| range mapping into m
                ov = max(0.0, min(ub, pb) - max(lo, pa))
                if ov > 0:
                    M[j, m] = ov / w
        return M, R

    # ------------------------------------------------------------------
    def max_dt(self, cfl=0.5):
        return cfl * np.min(self.ds) / np.max(self.g.v)

    def step2(self, N, dt, method='remap'):
        """Second order in s: MUSCL (MC limiter) + SSP-RK2."""
        N1, l1 = self.step(N, dt, method, order=2)
        N2, l2 = self.step(N1, dt, method, order=2)
        return 0.5 * (N + N2), 0.5 * (l1 + l2)

    def step(self, N, dt, method='remap', absorb=True, order=1):
        """Upwind streaming step. N[i, k, j] is modified and returned; also returns the number
        absorbed at the two ends."""
        g = self.g
        v = g.v[None, :, None]
        xi = g.xi1[None, None, :]
        F = N / self.V[:, None, None]                         # content per volume
        pos = (g.xi1 > 0)[None, None, :]
        FR = FL = F
        if order == 2:                                        # MC-limited slopes along s
            dlt = np.diff(F, axis=0)
            a, b = dlt[:-1], dlt[1:]
            sl = np.zeros_like(F)
            sl[1:-1] = np.where(a * b > 0, np.sign(a) * np.minimum(np.minimum(2 * abs(a), 2 * abs(b)), 0.5 * abs(a + b)), 0.0)
            FR, FL = F + 0.5 * sl, F - 0.5 * sl
        # outflow through the right face of each cell (+ movers) and left face (- movers).
        # Area: with the remap, xi is the SOURCE-cell xi, so the consistent flux uses the
        # source-cell area A_c = 1/B_c (mu conservation: xi_f dxi_f A_f = xi_c dxi_c A_c).
        # Plain advection keeps xi across the face and uses the face area.
        if method == 'remap':
            AR = AL = (1.0 / self.Bc)[:, None, None]
        else:
            AR, AL = self.Af[1:, None, None], self.Af[:-1, None, None]
        outR = np.where(pos, dt * v * xi * FR * AR, 0.0)
        outL = np.where(~pos, -dt * v * xi * FL * AL, 0.0)
        Nn = N - outR - outL
        lost = outR[-1].sum() + outL[0].sum()
        if method == 'remap':
            # interior faces f = 1..ns-1 between cells f-1 and f
            oR = outR[:-1]                                    # from cell f-1 moving right
            oL = outL[1:]                                     # from cell f moving left
            Nn[1:] += np.einsum('fkj,fjm->fkm', oR, self.Mp)
            Nn[:-1] += np.einsum('fkj,fj->fkj', oR, self.Rp)[:, :, self.mirror_idx]
            Nn[:-1] += np.einsum('fkj,fjm->fkm', oL, self.Mm)
            Nn[1:] += np.einsum('fkj,fj->fkj', oL, self.Rm)[:, :, self.mirror_idx]
        else:
            Nn[1:] += outR[:-1]
            Nn[:-1] += outL[1:]
            Nn = self._mirror_advect(Nn, dt)
        if not absorb:
            raise NotImplementedError
        return Nn, lost

    def _mirror_advect(self, N, dt):
        """xi-advection by the mirror force inside each cell (first-order upwind in xi)."""
        g = self.g
        lnB = np.log(self.Bc)
        dlnB = np.gradient(lnB, self.sc)                       # per cell
        xf = g.xe[1:-1]
        xidot = -0.5 * g.v[None, :, None] * (1.0 - xf[None, None, :]**2) * dlnB[:, None, None]  # (i,k,faces)
        G = N / g.dxi[None, None, :]                           # content per unit xi
        up = np.where(xidot > 0, G[:, :, :-1], G[:, :, 1:])
        Phi = dt * xidot * up
        Nn = N.copy()
        Nn[:, :, :-1] -= Phi
        Nn[:, :, 1:] += Phi
        return Nn
