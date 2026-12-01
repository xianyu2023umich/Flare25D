"""
Test 19: beam + self-consistent return current with E|| as potential steps at faces (FaceField),
the analogue of Test 3 with the new scheme.

Uniform 10 Mm field line, ions at rest (n0 uniform): the net electron flux must be zero through
every interior face, and E|| at each face is set to make it so. Power-law beam (20-100 keV,
delta = 4, field-aligned) injected at s = 0. Open ends: at s = 0 the ghost is a fixed
reservoir (Maxwellian n0, T0 at rest) plus the prescribed beam in place of its > 10 keV + movers; at
s = L the ghost copies the end cell. (A copy-ghost at s = 0 flickered every step at n0 = 1e9 and lost
~20% of the injected beam flux; see diag_beam_swing.py.)
Collisions: e-e energy relaxation + pitch-angle scattering off electrons AND ions (physical
rates); the UGKS face flux uses the same deflection rate.
Grid: from p = 0, tail-refined (dlnp 0.025 over 0.2-4 keV = 1-20 T0).

Checks
  * current: max |net face flux| / beam flux at interior faces (exact root)
  * charge:  max |n_e/n0 - 1|
  * energy:  per step, W_after - W_before = boundary in - out + field work  (all electrons)
  * Ohm:     E||(s) vs e Gamma_beam(s) / sigma, sigma measured with the SAME code
             (uniform plasma, an imposed small current at every face, E|| from the face solve)
  * beam:    energy lost to E|| over the loop, background heating
Cases: n0 = 1e10 (thermal mean free path / cell = 0.3) and n0 = 1e9 (2.7), beam flux / n0 equal.
Usage: python test_beam_face.py [outdir]   (env SLOPE_U=hybrid|lag|estimate, ONLY=1e10|1e9,
       LEGACY=1: the Test 19 physics (split collisions, fixed momentum-return shape, nu_D-only face lean);
       default since Test 27: combined implicit collision step with the field-particle kernel + full face lean)
"""
import os
import sys
import time
import numpy as np
from grid import MomentumGrid, QE, KEV, eps_kev
from coupled import Coupled
from efield_face import FaceField

outdir = sys.argv[1] if len(sys.argv) > 1 else 'out'
L, ns, T0 = 1e9, 50, 0.2
delta, E1, E2 = 4.0, 20.0, 100.0
g = MomentumGrid(Emin_kev=3e-3, Emax_kev=150.0, dlnp=0.1, nxi=16, from_zero=True, fine=(0.2, 4.0, 0.025))
cp = Coupled(ns, L, g, order=2)
col = cp.col
ds = cp.ds
dt = 0.4 * ds / g.v.max()
pos = g.xi1 > 0
hi = g.eps > 10.0
print(f'grid {g.nk} x {g.nxi}, {ns} cells, dt = {dt:.2e} s')


LEGACY = os.environ.get('LEGACY') == '1'
if LEGACY:
    cp.legacy()


def collide(F, ni):
    if not LEGACY:
        return col.step_implicit_b(F, dt, ni=ni)                         # ions at rest: deflection only
    F, T = col.energy_step_b(F, dt)
    return col.pitch_step_b(F, dt, T, ni=ni), T


def face_field(ni, **kw):
    ff = FaceField(cp, **kw)
    ff.lean = None if LEGACY else dict(col=col, ni=ni)
    return ff


def beam_content(Fb):
    """Ghost content whose + mover flux v xi1 F is the prescribed beam flux (cm^-2 s^-1)."""
    de = eps_kev(g.pe[1:]) - eps_kev(g.pe[:-1])
    wk = np.where((g.eps >= E1) & (g.eps <= E2), g.eps**-delta * de, 0.0)
    uj = np.zeros(g.nxi); uj[-2:] = g.dxi[-2:]
    Gb = Fb * np.outer(wk / wk.sum(), uj / uj.sum())
    return np.where(pos[None, :], Gb / (g.v[:, None] * g.xi1[None, :]), 0.0)


def reservoir(n0):
    R = n0 * g.maxwellian_content(1.0, T0)
    R[hi[:, None] & pos[None, :]] = 0.0
    return R


def ghosts(F, Bc, R=None):
    """(left, right) ghosts; left = reservoir R + beam, or (R None) a copy of cell 0 + beam."""
    GL = F[0].copy() if R is None else R.copy()
    GL[hi[:, None] & pos[None, :]] = 0.0
    return GL + Bc, F[-1].copy()


def conductivity(n0, G0=None, tend=None):
    """sigma (s^-1, Gaussian) of this code: uniform plasma, imposed electron flux G0 at every face."""
    G0 = 0.01 * n0 * np.sqrt(2 * T0 / 511.0) * 3e10 if G0 is None else G0
    if tend is None:                                   # 30 thermal collision times (the current rings for ~12 tau with momentum-conserving e-e)
        tend = 30.0 / (2.91e-6 * n0 * col.lnL * (1e3 * T0)**-1.5)
    F = n0 * np.ones(ns)[:, None, None] * g.maxwellian_content(1.0, T0)[None]
    ni = n0 * np.ones(ns)
    ff, U = face_field(ni), None
    for _ in range(int(tend / dt)):
        ff.ghosts = (F[0].copy(), F[-1].copy())
        dF, U = ff.solve(F, dt, col.nuD_cells(F, None, ni), Us=U, target=np.full(ns + 1, G0))
        F = F + dF
        F, T = collide(F, ni)
    Ef = -U[1:-1] * KEV / (QE * ds)                                    # statV/cm, + along +s
    inner = slice(ns // 4, 3 * ns // 4)
    # electrons drifting along +s (flux G0) carry current -e G0: sigma E = -e G0
    return -QE * G0 / Ef[inner].mean(), T[inner].mean()


def spitzer_sigma(n0, T):
    tau = 3 * np.sqrt(9.109e-28) * (T * KEV)**1.5 / (4 * np.sqrt(2 * np.pi) * n0 * QE**4 * col.lnL)
    return 1.96 * n0 * QE**2 * tau / 9.109e-28


results = {}
CASES = [(1e10, 3e17, 0.25), (1e9, 3e16, 0.75)]
if os.environ.get('ONLY'): CASES = [c for c in CASES if c[0] == float(os.environ['ONLY'])]
for n0, Fb, tend in CASES:
    t0 = time.time()
    sig, Tsig = conductivity(n0)
    print(f'\nn0 = {n0:.0e}: sigma(code) = {sig:.3e} s^-1 at T = {Tsig:.3f} keV;  Spitzer (Z=1) {spitzer_sigma(n0, Tsig):.3e}'
          f'  (ratio {sig / spitzer_sigma(n0, Tsig):.2f})   [{time.time() - t0:.0f} s]', flush=True)
    F = n0 * np.ones(ns)[:, None, None] * g.maxwellian_content(1.0, T0)[None]
    ni = n0 * np.ones(ns)
    Bc = beam_content(Fb)
    Res = reservoir(n0)
    ff, U = face_field(ni, slope_U=os.environ.get('SLOPE_U', 'hybrid')), None
    nst = int(round(tend / dt))
    res_cur = res_E = dn = 0.0
    work = 0.0
    W0 = g.energy(F).sum()
    for it in range(nst):
        ff.ghosts = ghosts(F, Bc, Res)
        Wb = g.energy(F).sum()
        dF, U = ff.solve(F, dt, col.nuD_cells(F, None, ni), Us=U)
        F = F + dF
        dW_expect = ff.bnd_in - ff.bnd_out + ff.face_work.sum()
        res_E = max(res_E, abs(g.energy(F).sum() - Wb - dW_expect) / Wb)
        work += ff.face_work.sum()
        res_cur = max(res_cur, np.max(np.abs(ff.face_resid)) / Fb)
        Wc = g.energy(F)
        F, T = collide(F, ni)
        res_E = max(res_E, np.max(abs(g.energy(F) - Wc) / Wc))          # collisions: exact per cell
        dn = max(dn, np.max(abs(F.sum((1, 2)) / n0 - 1)))
        if (it + 1) % (nst // 5) == 0:
            print(f'  t = {(it + 1) * dt:.3f} s  max E = {np.max(abs(U)) * KEV / (QE * ds):.3e} statV/cm  '
                  f'energy closure {res_E:.1e}  current {res_cur:.1e}  charge {dn:.1e}   [{time.time() - t0:.0f} s]', flush=True)
    Ef = -U[1:-1] * KEV / (QE * ds)
    vxi = g.v[:, None] * g.xi1[None, :]
    Gb = np.einsum('ikj,kj->i', F[:, hi], vxi[hi]); Gr = np.einsum('ikj,kj->i', F[:, ~hi], vxi[~hi])
    Gbf = 0.5 * (Gb[:-1] + Gb[1:])
    Epred = QE * Gbf / sig          # return electrons drift along -s: current +e Gbf along +s = sigma E
    inner = slice(5, ns - 5)
    ratio = Ef[inner] / Epred[inner]
    Ebm = np.einsum('ikj,k->i', F[:, hi], g.eps[hi]) / F[:, hi].sum((1, 2))
    drop = np.sum(Ef * ds) * QE / KEV
    print(f'  beam flux in cell 0 / injected: {Gb[0] / Fb:.3f}')
    print(f'  current residual {res_cur:.1e}, charge {dn:.1e}, energy closure {res_E:.1e} (field work {work / W0:+.2e} of W0)')
    print(f'  E|| / (e Gamma_beam / sigma) in the interior: mean {ratio.mean():.3f}, range {ratio.min():.3f}-{ratio.max():.3f}')
    print(f'  potential drop along the loop: {drop:.2f} kV;  beam mean energy {Ebm[0]:.2f} -> {Ebm[-1]:.2f} keV;  '
          f'T {T.min():.4f}-{T.max():.4f} keV')
    results[n0] = dict(s=cp.sc, sf=cp.sc[:-1] + 0.5 * ds, Ef=Ef, Epred=Epred, Gb=Gb, Gr=Gr, T=T, ne=F.sum((1, 2)) / n0, sig=sig)
np.savez(f'{outdir}/beam_face.npz', **{f'{k:.0e}_{kk}': v for k, d in results.items() for kk, v in d.items()})
