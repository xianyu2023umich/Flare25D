"""
Test 18: finer energy bins in the thermal tail (MomentumGrid(fine=(E1, E2, dlnp_fine))).
Same fixed states as Test 17 (Boltzmann T = 1 keV; two-temperature 1 + 3 keV f(H)), collisionless,
U = -0.094 keV per face, 32 cells, exp landing, 400 steps. Three energy grids:
  coarse : dlnp = 0.1 everywhere
  tail   : dlnp = 0.1, refined to 0.025 between 1 and 20 keV (smooth ramps)
  fine   : dlnp = 0.025 everywhere
Measured: worst cell |N/N0 - 1| (summed over direction) by energy band, all-electron L1, bins, time.
Usage: python test_tailgrid.py [nsteps]
"""
import sys
import time
import numpy as np
from grid import MomentumGrid
from coupled import Coupled
from efield_face import FaceField

nsteps = int(sys.argv[1]) if len(sys.argv) > 1 else 400
L, ns = 1e9, 32
bands = [(0, 0.3), (0.3, 1), (1, 3), (3, 8)]
grids = {'coarse': dict(dlnp=0.1), 'tail': dict(dlnp=0.1, fine=(1.0, 20.0, 0.025)), 'fine': dict(dlnp=0.025)}
print(f"{'state':>5} {'grid':>7} {'bins':>5} " + ' '.join(f'{f"[{a},{b}) keV":>12}' for a, b in bands) + f" {'L1':>8} {'s':>5}")
for kind in ['B', '2T']:
    for name, kw in grids.items():
        g = MomentumGrid(Emin_kev=0.01, Emax_kev=20.0, nxi=16, from_zero=True, **kw)
        cp = Coupled(ns, L, g, order=2)
        dt = 0.4 * cp.ds / g.v.max()
        nst = nsteps                       # same top energy on every grid -> same dt
        ephi = -3.0 * cp.sc / L
        if kind == 'B':
            F0 = (1e9 * np.exp(ephi))[:, None, None] * g.maxwellian_content(1.0, 1.0)[None]
        else:
            F0 = ((0.8e9 * np.exp(ephi))[:, None, None] * g.maxwellian_content(1.0, 1.0)[None]
                  + (0.2e9 * np.exp(ephi / 3.0))[:, None, None] * g.maxwellian_content(1.0, 3.0)[None])
        F, U, ff = F0.copy(), None, FaceField(cp)
        t0 = time.time()
        for _ in range(nst):
            dF, U = ff.solve(F, dt, np.zeros((ns, g.nk)), Us=U)
            F = F + dF
        r = np.abs(F.sum(2) / F0.sum(2) - 1)
        print(f"{kind:>5} {name:>7} {g.nk:5d} " + ' '.join(f'{np.max(r[:, (g.eps >= a) & (g.eps < b)]):12.1e}' for a, b in bands)
              + f" {np.sum(abs(F - F0)) / F0.sum():8.1e} {time.time() - t0:5.0f}", flush=True)
