"""
Test 3: electron beam + self-consistent return current with E∥ as the current-constraint
multiplier.

1D uniform field line (no mirror), ions at rest, so the total electron parallel flux must
vanish in every cell (J∥ = 0 = (c/4pi)(curl B)∥).  A field-aligned power-law beam
(20-100 keV, delta = 4) is injected at s = 0; thermal reservoirs (n0, T0) feed both ends.
Each step:  streaming (+ boundary inflow) -> collisions (implicit, exact) -> E∥ solve
(electron flux after the E step = 0, exactly) -> E∥ step (energy-consistent p-flux).

Checks:
  * current constraint residual
  * E∥(s) vs  e * Gamma_beam(s) / sigma  (sigma measured for the model operator)
  * beam deceleration by E∥, Joule heating of the background
  * electron energy budget: W(t) - W(0) = (boundary in - out) + E-work   (closure residual)
  * electron density drift n_e - n0 (cell-current vs face-flux consistency)
"""
import sys, time
import numpy as np
from grid import MomentumGrid, QE, KEV, eps_kev
from collisions import Collisions
from efield import EField
from streaming import FieldLine

outdir = sys.argv[1] if len(sys.argv) > 1 else '.'
BC = sys.argv[2] if len(sys.argv) > 2 else 'reservoir'
PHI = len(sys.argv) > 3 and sys.argv[3] == 'phi'
from phi import phi_correct
L, ns = 1e9, 100
n0, T0 = 1e10, 0.2
Fb, delta, E1, E2 = 3e17, 4.0, 20.0, 100.0
tend = 0.5
sigma_model = 3.44e16                     # measured (homogeneous test) at T0 = 0.2 keV

g = MomentumGrid(Emin_kev=3e-4, Emax_kev=300, dlnp=0.1, nxi=32)
col, ef = Collisions(g), EField(g)
fl = FieldLine(np.linspace(0, L, ns + 1), lambda s: np.ones_like(s), g)

Fres = g.maxwellian_content(n0, T0)                                  # reservoir content
N = np.stack([Fres] * ns) * fl.V[:, None, None]
pos = g.xi1 > 0
# inflow number fluxes (per cm^2 per s) per (k, j)
G_left = np.where(pos[None, :], g.v[:, None] * g.xi1[None, :] * Fres, 0.0)
G_right = np.where(~pos[None, :], -g.v[:, None] * g.xi1[None, :] * Fres, 0.0)
dE_cell = eps_kev(g.pe[1:]) - eps_kev(g.pe[:-1])
wk = np.where((g.eps >= E1) & (g.eps <= E2), g.eps**-delta * dE_cell, 0.0)
uj = np.zeros(g.nxi); uj[-2:] = g.dxi[-2:]
Gb = Fb * np.outer(wk / wk.sum(), uj / uj.sum())                      # beam inflow at s = 0

dt = fl.max_dt(0.5)
nstep = int(np.ceil(tend / dt)); dt = tend / nstep
W0 = np.einsum('ikj,k->', N, g.eps)
inE = outE = workE = 0.0
maxres, hist = 0.0, []
maxres_phi = maxdn = 0.0
t0 = time.time()
for it in range(nstep):
    # streaming with absorbing ends; then boundary inflow
    Wb = np.einsum('ikj,k->', N, g.eps)
    # number leaving through each end face this step (upwind, same as the streaming update)
    F_ = N / fl.V[:, None, None]
    outL_n = np.sum(np.where(~pos[None, :], -dt * g.v[:, None] * g.xi1[None, :] * F_[0], 0.0)) * fl.Af[0]
    outR_n = np.sum(np.where(pos[None, :], dt * g.v[:, None] * g.xi1[None, :] * F_[-1], 0.0)) * fl.Af[-1]
    N, _ = fl.step(N, dt, method='remap')
    outE += Wb - np.einsum('ikj,k->', N, g.eps)                       # energy that left
    inflow_L = dt * (G_left + Gb) * fl.Af[0]
    inflow_R = dt * G_right * fl.Af[-1]
    if BC == 'open':
        # open boundary: incoming electrons are copies of the end cell's distribution
        # (zero-gradient extrapolation, drift included).  At s = 0 the beam band (>10 keV,
        # moving in) is replaced by the prescribed beam so it is not double counted.
        hiE = (g.eps > 10.0)[:, None]
        ghostL = np.where(hiE, 0.0, F_[0])
        ghostR = F_[-1]
        inflow_L = dt * (np.where(pos[None, :], g.v[:, None] * g.xi1[None, :] * ghostL, 0.0) + Gb) * fl.Af[0]
        inflow_R = dt * np.where(~pos[None, :], -g.v[:, None] * g.xi1[None, :] * ghostR, 0.0) * fl.Af[-1]
    if BC == 'zero-net':
        # reservoirs supply whatever keeps the net electron flux through each end face zero
        # (consistent with J∥ = 0): thermal inflow shape kept, amplitude adjusted
        beamL = dt * Gb.sum() * fl.Af[0]
        thL = dt * G_left.sum() * fl.Af[0]
        thR = inflow_R.sum()
        inflow_L = dt * Gb * fl.Af[0] + dt * G_left * fl.Af[0] * max(outL_n - beamL, 0.0) / thL
        inflow_R = inflow_R * outR_n / thR
    N[0] += inflow_L; N[-1] += inflow_R
    inE += np.einsum('kj,k->', inflow_L + inflow_R, g.eps)
    # collisions (exact number & energy per cell)
    F = N / fl.V[:, None, None]
    F, T = col.step_b(F, dt)
    # E∥: zero electron flux after the step
    E = ef.solve(F, np.zeros(ns), dt)
    F, dW = ef.apply(F, E, dt)
    workE += np.sum(dW * fl.V)
    maxres = max(maxres, np.max(np.abs(ef.flux(F))) / Fb)
    N = F * fl.V[:, None, None]
    if PHI:
        ne_ = N.sum(axis=(1, 2)) / fl.V
        nu_th = 2.91e-6 * ne_ * col.lnL * (1e3 * T)**-1.5
        N, out = phi_correct(N, fl, n0, dt, nu_th)
        outE += np.einsum('kj,k->', out, g.eps)
        maxres_phi = max(maxres_phi, np.max(np.abs(ef.flux(N / fl.V[:, None, None]))) / Fb)
    maxdn = max(maxdn, np.max(np.abs(N.sum(axis=(1, 2)) / fl.V - n0)) / n0)
    if (it + 1) % (nstep // 10) == 0:
        W = np.einsum('ikj,k->', N, g.eps)
        hist.append(((it + 1) * dt, W - W0 - (inE - outE + workE)))
        print(f't={(it+1)*dt:.3f}s  max|E|={np.abs(E).max():.3e}  energy-budget residual / W0 = {hist[-1][1]/W0:.2e}'
              f'   ({time.time()-t0:.0f}s)', flush=True)

# ---------------- diagnostics ----------------
F = N / fl.V[:, None, None]
hi = g.eps > 10
Gbeam = np.einsum('ikj,k,j->i', F[:, hi], g.v[hi], g.xi1)
Gret = np.einsum('ikj,k,j->i', F[:, ~hi], g.v[~hi], g.xi1)
ne = F.sum(axis=(1, 2))
Ebeam_mean = np.einsum('ikj,k->i', F[:, hi], g.eps[hi]) / F[:, hi].sum(axis=(1, 2))
E_pred = QE * Gbeam / sigma_model
print(f'\ncurrent-constraint residual (max |Gamma_e| / Fb over run) = {maxres:.2e}')
print(f'electron energy-budget closure: {hist[-1][1]/W0:.2e} of W0   (E-work total = {workE/W0:.2e} of W0)')
print(f'density drift max |n_e - n0|/n0: final {np.abs(ne - n0).max()/n0:.2e}, max over run {maxdn:.2e}')
if PHI: print(f'cell current after phi (max over run) / Fb = {maxres_phi:.2e}')
print('s (Mm)   Gamma_beam   Gamma_return   E∥ (statV/cm)   e*Gb/sigma    T (keV)   <E_beam> (keV)')
for i in range(0, ns, 10):
    print(f'{fl.sc[i]/1e8:6.1f}  {Gbeam[i]:10.3e}  {Gret[i]:11.3e}   {E[i]:12.3e}   {E_pred[i]:10.3e}   {T[i]:.4f}   {Ebeam_mean[i]:.2f}')
dEacc = -QE * np.cumsum(E * fl.ds) / KEV
print(f'energy an electron loses to E∥ over the loop: {-dEacc[-1]:.2f} keV  (sign: + means decelerated)')
np.savez(f'{outdir}/return_current_{BC}{"_phi" if PHI else ""}.npz', s=fl.sc, E=E, Epred=E_pred, Gbeam=Gbeam, Gret=Gret, T=T, ne=ne,
         Ebeam=Ebeam_mean, hist=np.array(hist))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(fl.sc / 1e8, Gbeam, label='beam (>10 keV)'); ax[0].plot(fl.sc / 1e8, -Gret, label='−return (<10 keV)')
ax[0].set_xlabel('s (Mm)'); ax[0].set_ylabel('electron flux (cm⁻² s⁻¹)'); ax[0].legend(); ax[0].set_title('beam and return current')
ax[1].plot(fl.sc / 1e8, E, label='E∥ (constraint)'); ax[1].plot(fl.sc / 1e8, E_pred, '--', label='e Γ_beam / σ_model')
ax[1].set_xlabel('s (Mm)'); ax[1].set_ylabel('E∥ (statV/cm)'); ax[1].legend(); ax[1].set_title('return-current field')
ax[2].plot(fl.sc / 1e8, T, label='operator T (keV)'); ax[2].plot(fl.sc / 1e8, ne / n0, label='n_e / n0')
ax[2].set_xlabel('s (Mm)'); ax[2].legend(); ax[2].set_title('background')
fig.suptitle(f'Test 3: beam (F_b = {Fb:.0e} cm⁻²s⁻¹, 20–100 keV, δ={delta:g}) + return current, n0 = {n0:.0e}, T0 = {T0} keV, t = {tend} s, BC = {BC}')
fig.tight_layout(); tag = BC + ('_phi' if PHI else '')
fig.savefig(f'{outdir}/test3_return_current_{tag}.png', dpi=130)
print('saved', f'{outdir}/test3_return_current_{tag}.png')
