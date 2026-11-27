"""
Test 13: physical pitch-angle scattering (e-e Chandrasekhar + e-i Lorentz), Collisions.pitch_step_b(..., ni).
A Maxwellian (n = 1e10, T = 1 keV) with a small P1 anisotropy  F_kj = M_k dxi_j (1 + a <xi>_j).
Pure deflection makes the l = 1 Legendre moment decay at exactly nu_D(p) (eigenvalue l(l+1)/2 = 1).
Checks: the measured decay rate per p row vs nuD_phys (xi-grid convergence), number and energy
exact, an isotropic F unchanged; and how the new rate compares with the old electron-only model.
Usage: python test_pitch.py
"""
import numpy as np
from grid import MomentumGrid, KEV, ME, C
from collisions import Collisions

n, T, lnL, a = 1e10, 1.0, 20.0, 0.1
print(f"{'nxi':>4} {'E range':>14} {'max|rate/nu_D - 1|':>20} {'dN/N':>9} {'dW/W':>9} {'iso change':>10}")
for nxi in [8, 16, 32, 64]:
    g = MomentumGrid(Emin_kev=1e-2, Emax_kev=1e3, dlnp=0.1, nxi=nxi)
    col = Collisions(g, lnL)
    M = g.maxwellian_content(n, T)
    F = (M * (1 + a * g.xi1[None, :]))[None]
    ni = np.array([n])
    dt = 1e-8                                     # rate measurement: nu_D dt << 1 everywhere
    Fn = col.pitch_step_b(F, dt, np.array([T]), ni)
    P1 = lambda F: np.einsum('kj,j->k', F[0], g.xi1)
    rate = -(P1(Fn) - P1(F)) / dt / np.where(P1(F) != 0, P1(F), 1.0)
    Te = 2 / 3 * g.energy(F[0]) / n
    nuD = col.nuD_phys(n, Te, n, g.pc, g.v)
    sel = (g.eps > 0.05) & (g.eps < 500)
    err = np.max(np.abs(rate[sel] / nuD[sel] - 1))
    dN = abs(Fn.sum() - F.sum()) / F.sum(); dW = abs(g.energy(Fn[0]) - g.energy(F[0])) / g.energy(F[0])
    Fi = col.pitch_step_b(M[None], 10.0, np.array([T]), ni)
    print(f'{nxi:4d} {"0.05-500 keV":>14} {err:20.2e} {dN:9.1e} {dW:9.1e} {np.max(np.abs(Fi[0] - M)) / M.max():10.1e}')
print('\nrate comparison at n = 1e10, T = 1 keV:  E [keV], nu_D phys [1/s], ei share, phys / old model')
for E in [0.3, 1, 3, 10, 30, 100, 300]:
    k = np.argmin(abs(g.eps - E))
    nuD = col.nuD_phys(n, Te, n, g.pc[k], g.v[k]); nui = col.nuD_phys(0.0, Te, n, g.pc[k], g.v[k])
    print(f'  {g.eps[k]:8.2f} {nuD:11.3e} {nui / nuD:8.2f} {nuD / col.nu(n, Te, g.v[k]):8.2f}')
