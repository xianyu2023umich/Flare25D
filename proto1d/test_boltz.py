"""
Test 16: E|| as a potential step at faces (efield_face.FaceField) - isothermal plasma in a potential.

Fixed ions n_i(s) = n0 exp(-3 s/L) (a factor 20 across the box), electrons start as the exact
Boltzmann state: n_e = n_i, the same discrete Maxwellian (T = 1 keV) everywhere. No fluid, no
plasma flow: the field at each face is set so that the electron flux through it is zero.
Exact answer: nothing changes, and the potential step per face is  U = T ln(n_R / n_L).

Each step: UGKS streaming with the face field (one root per face), then e-e collisions
(energy + pitch, physical rates). Regimes from collisionless to strongly collisional (Kn = mean
free path of a thermal electron / cell size).
Measured after nsteps:
  dn     max |n_e - n_i| / n_i          (exact by construction: face fluxes = 0)
  U/U_B  max |U / (T ln(n_R/n_L)) - 1|   (the field vs Boltzmann)
  dF     max |F / F0 - 1| over bins with eps < 8 T   (the shape)
  dT     max |T_e / T_e(t=0) - 1|   (the discrete Maxwellian has 2W/3n = 1.00245 T on this grid)
  minF   min F / max F0
'wb = no': neighbours compared at equal KINETIC energy (the remap still has the step) - control.
Usage: python test_boltz.py [nsteps]
"""
import sys
import time
import numpy as np
from grid import MomentumGrid
from coupled import Coupled
from efield_face import FaceField

nsteps = int(sys.argv[1]) if len(sys.argv) > 1 else 400
L, ns, T = 1e9, 32, 1.0
g = MomentumGrid(Emin_kev=0.01, Emax_kev=20.0, dlnp=0.1, nxi=16, from_zero=True)
cp = Coupled(ns, L, g, order=2)
col = cp.col
fM = g.maxwellian_content(1.0, T)
UB = T * np.log(np.exp(-3.0 * cp.ds / L))                  # Boltzmann step per face (all faces equal)
dt = 0.4 * cp.ds / g.v.max()
kT = np.argmin(abs(g.eps - T))
sel = g.eps < 8 * T
print(f'{g.nk} speed bins x {g.nxi} xi bins, {ns} cells; dt = {dt:.2e} s, {nsteps} steps '
      f'= {nsteps * dt * g.v[kT] / L:.1f} box crossings at v(T);  Boltzmann U = {UB:.5f} keV per face')
print(f"{'case':>14} {'Kn(T)':>8} {'wb':>3} {'dn':>8} {'U/U_B':>8} {'dF':>8} {'dT':>8} {'minF':>9} {'iters':>5} {'s':>5}")


def run(n0, coll, wb):
    ni = n0 * np.exp(-3.0 * cp.sc / L)
    F0 = ni[:, None, None] * fM[None]
    F, U = F0.copy(), None
    ff = FaceField(cp, well_balanced=wb, remap='point')   # as logged; see Test 17 for the landing methods
    nuD = col.nuD_cells(F) if coll else np.zeros((ns, g.nk))
    Kn = g.v[kT] / nuD[ns // 2, kT] / cp.ds if coll else np.inf
    t0 = time.time(); it = 0
    for _ in range(nsteps):
        nuD = col.nuD_cells(F) if coll else np.zeros((ns, g.nk))
        dF, U = ff.solve(F, dt, nuD, Us=U)
        it = max(it, ff.iters)
        F = F + dF
        if coll:
            F, _ = col.step_b(F, dt)
    n = F.sum((1, 2))
    Te = 2.0 / 3.0 * g.energy(F) / n
    dn = np.max(abs(n / ni - 1))
    dU = np.max(abs(U[1:-1] / UB - 1))
    r = F[:, sel] / F0[:, sel]
    dFm = np.max(abs(r - 1))
    Te0 = 2.0 / 3.0 * g.energy(F0) / F0.sum((1, 2))
    return Kn, dn, dU, dFm, np.max(abs(Te / Te0 - 1)), it, time.time() - t0, F.min() / F0.max(), F0


cases = [('collisionless', 1e9, False), ('weak', 1e9, True), ('moderate', 1e11, True),
         ('strong', 1e13, True), ('very strong', 1e15, True)]
for name, n0, coll in cases:
    for wb in [True]:
        Kn, dn, dU, dFm, dT, it, sec, fmin, F0 = run(n0, coll, wb)
        print(f"{name:>14} {Kn:8.1e} {'yes' if wb else 'no':>3} {dn:8.1e} {dU:8.1e} {dFm:8.1e} {dT:8.1e} {fmin:+9.1e} {it:5d} {sec:5.0f}", flush=True)
