"""
Test 17: how electrons land in energy after a potential step (FaceField(remap=...)).

Two states that the exact physics leaves unchanged, potential step U = -0.094 keV per face
(32 cells, eφ drops by 3 keV across the box):
  B : Boltzmann - one Maxwellian (T = 1 keV) times exp(eφ/T); runs collisionless, weak, moderate.
  2T: a non-Maxwellian state that depends only on total energy - Maxwellians at 1 keV and 3 keV,
      each times its own exp(eφ/T_j) (hot = 20% at s = 0); collisionless only (collisions
      would relax it toward one Maxwellian, so it is fixed only without them).
Ions are set to n_e(s) of the state; the field makes the electron flux zero at every face.
Landing methods: point (all at the bin label, two-bin split), flat, linear (in f), exp (linear in
log f); all exact in number and energy per crossing (energy-exact tilt, two-bin fallback).
Measured after nsteps:
  U err  max |U / U_exact - 1|
  L1     sum |F - F0| / sum F0          (all electrons)
  max    max |F / F0 - 1| over bins with eps < 8 keV
  W>1keV relative change of the energy above 1 keV per cell (max)  (smearing heats the tail)
  minF   min F / max F0;  work  max |field work per face| / max W
Usage: python test_remap.py [nsteps]
"""
import sys
import time
import numpy as np
from grid import MomentumGrid
from coupled import Coupled
from efield_face import FaceField

nsteps = int(sys.argv[1]) if len(sys.argv) > 1 else 400
L, ns = 1e9, 32
g = MomentumGrid(Emin_kev=0.01, Emax_kev=20.0, dlnp=0.1, nxi=16, from_zero=True)
cp = Coupled(ns, L, g, order=2)
col = cp.col
dt = 0.4 * cp.ds / g.v.max()
Uex = -3.0 * cp.ds / L                                   # potential step per face (keV)
ephi = -3.0 * cp.sc / L                                  # e*phi in keV (cell centres)
sel = g.eps < 8.0
hot = g.eps > 1.0


def state(kind):
    if kind == 'B':
        return (1e9 * np.exp(ephi / 1.0))[:, None, None] * g.maxwellian_content(1.0, 1.0)[None]
    c = (0.8e9 * np.exp(ephi / 1.0))[:, None, None] * g.maxwellian_content(1.0, 1.0)[None]
    h = (0.2e9 * np.exp(ephi / 3.0))[:, None, None] * g.maxwellian_content(1.0, 3.0)[None]
    return c + h


def run(kind, n0scale, coll, remap):
    F0 = state(kind) * n0scale
    F, U = F0.copy(), None
    ff = FaceField(cp, remap=remap)
    W0 = g.energy(F0); Wh0 = np.einsum('ikj,k->i', F0[:, hot], g.eps[hot])
    work = 0.0; t0 = time.time()
    for _ in range(nsteps):
        nuD = col.nuD_cells(F) if coll else np.zeros((ns, g.nk))
        dF, U = ff.solve(F, dt, nuD, Us=U)
        work = max(work, np.max(abs(ff.face_work)) / W0.max())
        F = F + dF
        if coll:
            F, _ = col.step_b(F, dt)
    Wh = np.einsum('ikj,k->i', F[:, hot], g.eps[hot])
    return dict(U=np.max(abs(U[1:-1] / Uex - 1)), L1=np.sum(abs(F - F0)) / F0.sum(),
                mx=np.max(abs(F[:, sel] / F0[:, sel] - 1)), Wh=np.max(abs(Wh / Wh0 - 1)),
                fmin=F.min() / F0.max(), work=work, dn=np.max(abs(F.sum((1, 2)) / F0.sum((1, 2)) - 1)),
                s=time.time() - t0)


print(f'{nsteps} steps = {nsteps * dt * g.v[np.argmin(abs(g.eps - 1))] / L:.1f} box crossings at 1 keV;  U = {Uex:.4f} keV per face')
print(f"{'state':>5} {'collisions':>12} {'remap':>7} {'U err':>8} {'L1':>8} {'max':>8} {'W>1keV':>8} {'minF':>9} {'work':>8} {'dn':>8} {'s':>4}")
cases = [('B', 1.0, False, 'none'), ('B', 1.0, True, 'weak'), ('B', 100.0, True, 'moderate'), ('2T', 1.0, False, 'none')]
for kind, sc, coll, name in cases:
    for remap in ['point', 'flat', 'linear', 'exp']:
        r = run(kind, sc, coll, remap)
        print(f"{kind:>5} {name:>12} {remap:>7} {r['U']:8.1e} {r['L1']:8.1e} {r['mx']:8.1e} {r['Wh']:8.1e} {r['fmin']:+9.1e} {r['work']:8.1e} {r['dn']:8.1e} {r['s']:4.0f}", flush=True)
