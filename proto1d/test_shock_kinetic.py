"""
Test 11: reflected shock with kinetic electrons (tier 2, Coupled.step2, paired exchange, phi).
Uniform plasma n0 = 1e10, T_e = T_i = 0.2 keV flowing at -U0 into the wall at s = 0 -> reflected
shock with u = 0 behind it; the right wall makes a rarefaction (stopped before it reaches the shock).

Same measure as the fluid test (shock2t.py): in the downstream plateau,
  Q_s = e_s - e_s,ad,  e_s,ad = e_s0 (rho/rho0)^gamma  (gamma = 5/3; collisions keep f near-isotropic)
  W_eff = Q_e / (Q_e + Q_i): the electron share of the non-adiabatic (shock) heat.
There is no W split in the kinetic code yet, so W_eff is what the discretization gives.
  stream=0: electron streaming off (no heat conduction) -> directly comparable with the fluid
            test's 'none' mode (W_eff = 0.10-0.11) and with Rankine-Hugoniot.
  stream=1: physical case (conduction spreads electron heat; no clean target).
Usage: python test_shock_kinetic.py <outdir> <ns> <dlnp> <stream 0|1> [tend] [lnL] [ei 0|1] [ugks 0|1]  (lnL scales the collision rate;
  ei = 1 adds electron-ion energy exchange: then W_eff and Te/Ti also contain the e-i relaxation behind the shock)
"""
import sys, time
import numpy as np
from grid import MomentumGrid, KEV
from coupled import Coupled, MTOT, GAM
from shock2t import analytic

outdir = sys.argv[1]; ns = int(sys.argv[2]); dlnp = float(sys.argv[3]); stream = sys.argv[4] == '1'
tend = float(sys.argv[5]) if len(sys.argv) > 5 else 4.0
lnL = float(sys.argv[6]) if len(sys.argv) > 6 else 20.0
ei_on = len(sys.argv) > 7 and sys.argv[7] == '1'
ugks_on = len(sys.argv) > 8 and sys.argv[8] == '1'
L, n0, T0, U0 = 5e8, 1e10, 0.2, 4e7
g = MomentumGrid(Emin_kev=3e-4, Emax_kev=5.0, dlnp=dlnp, nxi=16)
cp = Coupled(ns, L, g, lnL=lnL, order=2); cp.paired = True; cp.no_stream = not stream; cp.ei = ei_on; cp.ugks = ugks_on
F = np.stack([g.maxwellian_content(n0, T0)] * ns)
rho0 = n0 * MTOT
rho = np.full(ns, rho0); m = -U0 * rho
We0 = np.einsum('kj,k->', F[0], g.eps) * KEV
pi0 = n0 * T0 * KEV
Et = 0.5 * m**2 / rho + pi0 / (GAM - 1) + We0
st = dict(rho=rho, m=m, Et=Et, F=F)
E0 = Et.sum() * cp.ds
an = analytic(rho0, pi0, (GAM - 1) * We0, U0, 0.0)
vmax = g.v.max()
t, it, t0 = 0.0, 0, time.time()
def diag():
    u = st['m'] / st['rho']
    We = np.einsum('ikj,k->i', st['F'], g.eps) * KEV
    ei = st['Et'] - 0.5 * st['rho'] * u**2 - We
    ad = (st['rho'] / rho0)**GAM
    return u, We, ei, We - We0 * ad, ei - pi0 / (GAM - 1) * ad
while t < tend - 1e-12:
    cs = np.sqrt(GAM * 2 * pi0 / rho0) * 2
    vsig = (vmax if stream else 0.0) + U0 + cs
    dt = min(0.4 * cp.ds / vsig, tend - t)
    st = cp.step2(st, dt)
    t += dt; it += 1
    if it % 500 == 0 or t >= tend - 1e-12:
        u, We, ei, Qe, Qi = diag()
        xs = an['Vs'] * t
        plat = (cp.sc > 0.2 * xs) & (cp.sc < 0.7 * xs)
        Etot = st['Et'].sum() * cp.ds - st['Ework']
        print(f't={t:.3f}  steps={it}  E err={(Etot-E0)/E0:.1e}  plateau cells={plat.sum()}  r={np.mean(st["rho"][plat])/rho0:.4f} (RH {an["r"]:.4f})'
              f'  Te/Ti={np.mean(We[plat]/ei[plat]):.4f}  W_eff={np.mean(Qe[plat]/(Qe[plat]+Qi[plat])):.4f}  ({time.time()-t0:.0f}s)', flush=True)
ne = st['F'].sum(axis=(1, 2))
Ppar, Pperp = g.pressures(st['F'])
np.savez(f'{outdir}/shock_kin_n{ns}_p{dlnp}_s{int(stream)}_lnL{lnL:g}{"_ei" if ei_on else ""}{"_ugks" if ugks_on else ""}.npz', s=cp.sc, rho=st['rho'], u=u, Te=2 * We / (3 * ne) / KEV,
         Ti=ei / (1.5 * st['rho'] / MTOT) / KEV, Ppar=Ppar, Pperp=Pperp, ne=ne, E=st['E'], Qe=Qe, Qi=Qi)
print(f"collision max |dW|/W over run = {getattr(cp, 'coll_dw', 0):.2e}"); print(f'FINAL ns={ns} dlnp={dlnp} stream={int(stream)} lnL={lnL:g} ei={int(ei_on)} ugks={int(ugks_on)}: Mach {an["M"]:.3f}  Te/Ti={np.mean(We[plat]/ei[plat]):.4f}  W_eff={np.mean(Qe[plat]/(Qe[plat]+Qi[plat])):.4f}'
      f'  r={np.mean(st["rho"][plat])/rho0:.4f} (RH {an["r"]:.4f})  Ppar/Pperp={np.mean(Ppar[plat]/Pperp[plat]):.4f}')
