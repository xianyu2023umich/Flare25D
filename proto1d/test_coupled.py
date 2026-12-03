"""
Test 5: coupled fluid + kinetic electrons.  Closed 20 Mm tube (reflecting walls), uniform
n0 = 1e10, T_i = 0.2 keV, electron hot spot T_e = 0.2 + 0.8 exp(-(s-L/2)^2/w^2) keV, w = 1 Mm.
Electron pressure drives the plasma outward via the ambipolar E||; kinetic conduction spreads
the heat (lambda_mfp ~ hot-spot size: nonlocal regime).

Checks: total energy (fluid + electrons - booked field work) and mass to round-off;
quasi-neutrality n_e vs rho/m with and without phi; E|| vs the ambipolar (Ohm) estimate;
ion entropy p_i/rho^gamma as a probe of partition errors (ions have no heating source here
except shocks: there is no e-i energy exchange in the model operator).
Usage: python test_coupled.py <outdir> [phi|nophi|B|paired|paired2|face] [order] [ns] [tend] [nxi]
  paired: phi + paired electron-pressure exchange (force / compression / energy flux share faces)
  paired2: paired + second-order fluid (step2)
  face: step2 with streaming + E|| through FaceField (potential steps at faces, no phi; Test 21);
        grid from p = 0 (needed by the face field)
"""
import os
import sys, time
import numpy as np
from grid import MomentumGrid, KEV, QE
from coupled import Coupled, CoupledB, MTOT, GAM

outdir = sys.argv[1] if len(sys.argv) > 1 else '.'
mode = sys.argv[2] if len(sys.argv) > 2 else 'phi'
use_phi = mode in ('phi', 'paired', 'paired2')
step2_modes = ('paired2', 'face')
order = int(sys.argv[3]) if len(sys.argv) > 3 else 1
tag = mode + (f'_o{order}' if order != 1 else '')
L, n0, Ti0 = 2e9, float(os.environ.get('N0', 1e10)), 0.2     # env N0: density (default 1e10)
ns = int(sys.argv[4]) if len(sys.argv) > 4 else 200
if ns != 200: tag += f'_n{ns}'
if n0 != 1e10: tag += f'_N{n0:.0e}'
w, Th = 1e8, 0.8
tend = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
nxi = int(sys.argv[6]) if len(sys.argv) > 6 else 32
if tend != 1.0: tag += f'_t{tend:g}'
if nxi != 32: tag += f'_x{nxi}'

g = MomentumGrid(Emin_kev=3e-4, Emax_kev=50.0, dlnp=0.1, nxi=nxi, from_zero=(mode == 'face'))
cp = CoupledB(ns, L, g) if mode == 'B' else Coupled(ns, L, g, order=order)
cp.paired = mode in ('paired', 'paired2', 'face')
cp.face = mode == 'face'
if os.environ.get('LEGACY') == '1' and mode != 'B':      # pre-Test-27 physics (split e-e collisions, no ions, nu_D face lean)
    cp.legacy()
stepper = cp.step2 if mode in step2_modes else cp.step
maxdef = 0.0
maxres, maxflip = 0.0, 0
Te = 0.2 + Th * np.exp(-((cp.sc - L / 2) / w)**2)
F = np.stack([g.maxwellian_content(n0, T) for T in Te])
rho = np.full(ns, n0 * MTOT)
m = np.zeros(ns)
We = np.einsum('ikj,k->i', F, g.eps) * KEV
Et = 1.5 * n0 * Ti0 * KEV + We
st = dict(rho=rho, m=m, Et=Et, F=F)
lnsi0 = np.log((GAM - 1) * (Et - We) / rho**GAM)
E0, M0 = Et.sum() * cp.ds, rho.sum() * cp.ds

vmax = g.v.max()
t, it, t0 = 0.0, 0, time.time()
snaps, out = [x for x in [0.05, 0.1, 0.25, 0.5, 1.0] if x <= tend], {}
maxfr = 0.0
maxqn, maxent = 0.0, 0.0
while t < tend - 1e-12:
    dt = min(0.4 * cp.ds / (vmax + st.get('amax', 0.0)), tend - t)
    st = stepper(st, dt, use_phi=use_phi)
    if mode in step2_modes:
        maxdef = max(maxdef, (cp.rk_defect / st['Et']).max())
    t += dt; it += 1
    ne = st['F'].sum(axis=(1, 2))
    maxqn = max(maxqn, np.max(np.abs(ne - st['rho'] / MTOT)) / n0)
    if cp.face:
        maxfr = max(maxfr, cp.face_resid / (n0 * np.sqrt(2 * 0.2 / 511.0) * 3e10))
    if cp.paired:
        maxres = max(maxres, np.abs(cp.exch_res).max()); maxflip = max(maxflip, cp.nflip)
    if any(abs(t - s) < 0.5 * dt for s in snaps) or t >= tend - 1e-12:
        F = st['F']
        We = np.einsum('ikj,k->i', F, g.eps) * KEV
        Ppar = g.pressures(F)[0] * KEV
        u = st['m'] / st['rho']
        pi = (GAM - 1) * (st['Et'] - 0.5 * st['rho'] * u**2 - We)
        dlns = np.log(pi / st['rho']**GAM) - lnsi0
        Etot = st['Et'].sum() * cp.ds - st['Ework']
        Eamb = -np.gradient(Ppar, cp.sc) / (QE * ne)
        out[round(t, 3)] = dict(rho=st['rho'].copy(), u=u, Te=2 * We / (3 * ne) / KEV, Ti=pi / (st['rho'] / MTOT) / KEV,
                                E=st['E'].copy(), Eamb=Eamb, dlns=dlns, qn=(ne - st['rho'] / MTOT) / n0)
        print(f't={t:.3f}s  steps={it}  energy err={(Etot - E0)/E0:.2e}  mass err={(st["rho"].sum()*cp.ds - M0)/M0:.2e}'
              f'  max|ne-ni|/n0 (run)={maxqn:.2e}  dln s_i in [{dlns.min():.2e}, {dlns.max():.2e}]'
              f'{f"  face flux resid/(n0 vT)={maxfr:.1e}" if cp.face else ""}  exch res={maxres:.1e} flips={maxflip} rk-defect/Et={maxdef:.1e}  max|u|={np.abs(u).max():.2e} cm/s'
              f'  ({time.time()-t0:.0f}s)', flush=True)

np.savez(f'{outdir}/coupled_{tag}.npz', s=cp.sc, **{f'{k}_{t}': v for t, d in out.items() for k, v in d.items()})

try:
    import matplotlib
except ImportError:
    sys.exit(0)
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
x = cp.sc / 1e8
cols = {0.05: '#c6dbef', 0.1: '#9ecae1', 0.25: '#6baed6', 0.5: '#2171b5', 1.0: '#08306b'}
for tt, d in out.items():
    c = cols.get(tt, 'k')
    ax[0, 0].plot(x, d['Te'], color=c, label=f'T_e t={tt}'); ax[0, 0].plot(x, d['Ti'], '--', color=c)
    ax[0, 1].plot(x, d['rho'] / (n0 * MTOT), color=c, label=f't={tt}')
    ax[0, 2].plot(x, d['u'] / 1e5, color=c, label=f't={tt}')
    ax[1, 0].plot(x, d['E'], color=c, label=f'E∥ t={tt}'); ax[1, 0].plot(x, d['Eamb'], ':', color=c)
    ax[1, 1].plot(x, d['dlns'], color=c, label=f't={tt}')
    ax[1, 2].plot(x, d['qn'], color=c, label=f't={tt}')
ax[0, 0].set_title('T_e (solid), T_i (dashed)  [keV]'); ax[0, 1].set_title('ρ / ρ0'); ax[0, 2].set_title('u (km/s)')
ax[1, 0].set_title('E∥ (solid) vs −∂P_e∥/∂s /(e n) (dotted)'); ax[1, 1].set_title('ion entropy change Δ ln(p_i/ρ^γ)')
ax[1, 2].set_title('(n_e − n_i)/n0')
for a in ax.flat:
    a.set_xlabel('s (Mm)'); a.legend(fontsize=7)
fig.suptitle(f'Test 5: coupled fluid + kinetic electrons, electron hot spot, closed tube ({tag})')
fig.tight_layout(); fig.savefig(f'{outdir}/test5_coupled_{tag}.png', dpi=120)
print('saved', f'{outdir}/test5_coupled_{tag}.png')
