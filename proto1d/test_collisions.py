"""
Test 1: homogeneous collisional relaxation.
  (a) a discrete Maxwellian must stay EXACTLY in equilibrium
  (b) a Maxwellian core + field-aligned power-law beam must relax to an isotropic discrete
      Maxwellian, conserving number and energy to round-off, with F >= 0 throughout.
"""
import sys
import numpy as np
from grid import MomentumGrid
from collisions import Collisions

outdir = sys.argv[1] if len(sys.argv) > 1 else '.'
g = MomentumGrid(Emin_kev=1e-3, Emax_kev=3e4, dlnp=0.1, nxi=32)
col = Collisions(g)
print(f'grid: {g.nk} p cells x {g.nxi} xi cells')

# (a) equilibrium
n0, T0 = 1e10, 1.0
F = g.maxwellian_content(n0, T0)
F1, T = col.step(F, dt=1.0)
print(f'(a) Maxwellian after one big step: max|dF|/max F = {np.max(np.abs(F1 - F)) / F.max():.2e}, '
      f'operator T = {T:.15f} keV (set {T0})')

# (b) beam relaxation
Fb = np.zeros_like(F)
E = g.eps
sel = (E > 20) & (E < 300)
spec = (g.Vp * E**-4.5 * (E / g.eps * 0 + 1))           # shape ~ E^-4.5 per p^2 dp-weighted cell
for j in range(g.nxi):
    if g.xc[j] > 0.8:
        Fb[sel, j] = spec[sel] * g.dxi[j]
nb = 2e8
Fb *= nb / Fb.sum()
F = g.maxwellian_content(n0, T0) + Fb
N0, W0 = g.density(F), g.energy(F)
print(f'(b) beam: n_b/n = {nb / n0:.2%}, beam energy fraction = {g.energy(Fb) / W0:.2%}')

dt, tend = 0.1, 200.0
times, hist = [0.0], [F.sum(axis=1).copy()]
xi_mean = [np.einsum('kj,j->k', F, g.xi1) / np.maximum(F.sum(axis=1), 1e-300)]
errN, errW, minF = [], [], []
t = 0.0
snaps = [1.0, 10.0, 50.0, 200.0]
while t < tend - 1e-12:
    F, T = col.step(F, dt)
    t += dt
    errN.append(abs(g.density(F) - N0) / N0)
    errW.append(abs(g.energy(F) - W0) / W0)
    minF.append(F.min())
    if any(abs(t - s) < 1e-9 for s in snaps):
        times.append(t); hist.append(F.sum(axis=1).copy())
        xi_mean.append(np.einsum('kj,j->k', F, g.xi1) / np.maximum(F.sum(axis=1), 1e-300))

Tf = T
Feq = g.maxwellian_content(N0, Tf)
Ppar, Pperp = g.pressures(F)
print(f'    max relative number error over run = {max(errN):.2e}')
print(f'    max relative energy error over run = {max(errW):.2e}')
print(f'    min F over run = {min(minF):.3e}  (must be >= 0)')
print(f'    final operator T = {Tf:.6f} keV;  L1 |F - discrete Maxwellian(T)| / n = {np.abs(F - Feq).sum() / N0:.2e}')
print(f'    final anisotropy P_perp/P_par = {Pperp / Ppar:.6f},  parallel flux / (n v_th) = '
      f'{g.par_flux(F) / (N0 * 1.87e9):.2e}')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
cols = ['k', '#08306b', '#2171b5', '#6baed6', '#c6dbef']
for c, tt, h in zip(cols, times, hist):
    ax[0].loglog(g.eps, h / g.Vp, color=c, label=f't = {tt:g} s')
ax[0].loglog(g.eps, Feq.sum(axis=1) / g.Vp, 'r--', lw=1, label=f'discrete Maxwellian, T = {Tf:.3f} keV')
ax[0].set_xlim(0.05, 1e3); ax[0].set_ylim(1e-12, 1e16)
ax[0].set_xlabel('E (keV)'); ax[0].set_ylabel('angle-integrated F / Vp  (∝ f)')
ax[0].legend(fontsize=8); ax[0].set_title('energy spectrum')
for c, tt, xm, h in zip(cols, times, xi_mean, hist):
    ax[1].semilogx(g.eps, np.where(h > 1e-20 * h.max(), xm, np.nan), color=c, label=f't = {tt:g} s')
ax[1].set_xlim(0.05, 1e3); ax[1].set_xlabel('E (keV)'); ax[1].set_ylabel('<ξ> per energy bin')
ax[1].set_title('beam isotropisation'); ax[1].legend(fontsize=8)
fig.suptitle('Test 1: collisional relaxation of a Maxwellian core + field-aligned beam (n = 1e10 cm⁻³)')
fig.tight_layout()
fig.savefig(f'{outdir}/test1_collisions.png', dpi=130)
print('saved', f'{outdir}/test1_collisions.png')
