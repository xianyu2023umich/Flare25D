"""
Diagnostic for Test 19, n0 = 1e9: the peak E|| alternated 1.05 <-> 1.68e-9 statV/cm between 0.15 s samples.
Same run as test_beam_face.py (n0 = 1e9, beam 3e16), sigma from that log (1.218e16), but E|| is recorded
at EVERY face and EVERY step, plus beam / return flux and T profiles every 5 steps.
Usage: python diag_beam_swing.py [tend] [copy|reservoir]  -> out/beam_swing[_reservoir].npz
  copy      : the s = 0 ghost copies cell 0 (as in Test 19)
  reservoir : the s = 0 ghost is a fixed Maxwellian (n0, T0) at rest; the beam replaces its > 10 keV + movers
"""
import sys
import time
import numpy as np
from test_beam_face_setup import g, cp, col, ds, dt, hi, ns, collide, beam_content, ghosts, QE, KEV
from efield_face import FaceField

n0, Fb, sig = 1e9, 3e16, 1.218e16
tend = float(sys.argv[1]) if len(sys.argv) > 1 else 0.75
mode = sys.argv[2] if len(sys.argv) > 2 else 'copy'
tag = '' if mode == 'copy' else '_' + mode
F = n0 * np.ones(ns)[:, None, None] * g.maxwellian_content(1.0, 0.2)[None]
ni = n0 * np.ones(ns)
Bc = beam_content(Fb)
Res = n0 * g.maxwellian_content(1.0, 0.2)
Res[hi[:, None] & (g.xi1 > 0)[None, :]] = 0.0
ff, U = FaceField(cp), None
nst = int(round(tend / dt))
vxi = g.v[:, None] * g.xi1[None, :]
Erec, tE, Gbr, Grr, Tr, tP = [], [], [], [], [], []
t0 = time.time()
for it in range(nst):
    ff.ghosts = ghosts(F, Bc) if mode == 'copy' else (Res + Bc, F[-1].copy())
    dF, U = ff.solve(F, dt, col.nuD_cells(F, None, ni), Us=U)
    F = F + dF
    F, T = collide(F, ni)
    Erec.append(-U * KEV / (QE * ds)); tE.append((it + 1) * dt)
    if it % 5 == 4:
        Gbr.append(np.einsum('ikj,kj->i', F[:, hi], vxi[hi])); Grr.append(np.einsum('ikj,kj->i', F[:, ~hi], vxi[~hi]))
        Tr.append(T.copy()); tP.append((it + 1) * dt)
    if (it + 1) % 200 == 0:
        print(f'step {it + 1}/{nst}  t = {(it + 1) * dt:.3f} s  max E {np.max(abs(Erec[-1])):.3e}  [{time.time() - t0:.0f} s]', flush=True)
np.savez(f'out/beam_swing{tag}.npz', E=np.array(Erec), t=np.array(tE), Gb=np.array(Gbr), Gr=np.array(Grr), T=np.array(Tr),
         tP=np.array(tP), sig=sig, dt=dt, ds=ds, Fb=Fb, n0=n0)
print(f'saved out/beam_swing{tag}.npz')
