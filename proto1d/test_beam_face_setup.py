Usage: python test_beam_face.py [outdir]
"""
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


def collide(F, ni):
    F, T = col.energy_step_b(F, dt)
    return col.pitch_step_b(F, dt, T, ni=ni), T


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

