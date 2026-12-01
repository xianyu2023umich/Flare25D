"""
Test 12: electron-ion energy exchange (Collisions.ei_step_b), homogeneous two-temperature relaxation.
One cell, n = 1e10, T_e0 = 1 keV, T_i0 = 0.2 keV, lnL = 20, no flow. eps_i = E_total - W_e
(subtraction, as in the coupled code). Two schemes:
  combined : e-e + e-i in one implicit solve (Collisions.energy_ei_step_b), the adopted one;
  split    : e-e step, then a separate e-i step (Collisions.ei_step_b), for comparison;
  implicit : the whole operator (e-e energy + pitch + momentum + e-i exchange) in one implicit solve
             (Collisions.step_implicit_b with eps_i), the default since Test 27.
Checks:
  (a) T_e(t), T_i(t) against Braginskii  dT_e/dt = -2 (m_e/m_p)(T_e - T_i)/tau_e(T_e),
      tau_e = 3 sqrt(m_e) T^1.5 / (4 sqrt(2 pi) n e^4 lnL)   -> first order in dt;
  (b) exactness: total energy per step to round-off; T_i(after) = operator T* (backward Euler);
  (c) stiff limit: one step with dt = 1e5 tau_eq lands on the common T (no overshoot);
  (d) a beam tail: e-i exchange removes ~nothing from 20-300 keV electrons (m_e/m_p suppression).
Usage: python test_ei.py
"""
import numpy as np
from scipy.integrate import solve_ivp
from grid import MomentumGrid, KEV, ME, QE
from collisions import Collisions, MP

n, Te0, Ti0, lnL = 1e10, 1.0, 0.2, 20.0
g = MomentumGrid(Emin_kev=1e-3, Emax_kev=100.0, dlnp=0.05, nxi=4)
col = Collisions(g, lnL)
ni = np.array([n])


def tau_e(T_kev):
    T = T_kev * KEV
    return 3 * np.sqrt(ME) * T**1.5 / (4 * np.sqrt(2 * np.pi) * n * QE**4 * lnL)


def rhs(t, y):
    Te, Ti = y
    r = 2 * (ME / MP) * (Te - Ti) / tau_e(Te)
    return [-r, r]


tau_eq = 1.0 / (2 * (ME / MP) / tau_e(Te0) * 2)       # e-folding time of Te - Ti at t = 0
print(f'grid {g.nk} p x {g.nxi} xi;  tau_e(1 keV) = {tau_e(Te0):.3e} s,  e-folding of T_e - T_i ~ {tau_eq:.1f} s')
tend = 3 * tau_eq
ode = solve_ivp(rhs, (0, tend), [Te0, Ti0], rtol=1e-12, atol=1e-14, dense_output=True)


def run(dt, tend, F=None, scheme='combined'):
    F = g.maxwellian_content(n, Te0)[None] if F is None else F
    Etot = np.einsum('ikj,k->i', F, g.eps) * KEV + 1.5 * n * Ti0 * KEV
    t, maxE, maxT, hist = 0.0, 0.0, 0.0, []
    while t < tend - 1e-9:
        h = min(dt, tend - t)
        eps_i = Etot - np.einsum('ikj,k->i', F, g.eps) * KEV
        if scheme == 'implicit':
            F, _, Ts = col.step_implicit_b(F, h, ni=ni, eps_i=eps_i)
        elif scheme == 'split':
            F, _ = col.step_b(F, h)
            F, Ts = col.ei_step_b(F, Etot - np.einsum('ikj,k->i', F, g.eps) * KEV, ni, h)
        else:
            F, _, Ts = col.step_ei_b(F, Etot - np.einsum('ikj,k->i', F, g.eps) * KEV, ni, h)
        W = np.einsum('ikj,k->i', F, g.eps) * KEV
        eps_i_new = Etot - W
        Ti = eps_i_new / (1.5 * n * KEV)
        maxT = max(maxT, abs(Ti[0] - Ts[0]) / Ts[0])
        maxE = max(maxE, abs((W + eps_i_new - Etot) / Etot)[0])
        t += h
        Te = W[0] / (1.5 * F.sum() * KEV)
        hist.append((t, Te, Ti[0]))
    return np.array(hist), F, maxE, maxT


print('\n(a) relaxation vs Braginskii (errors in T_e - T_i relative to the initial 0.8 keV)')
print(f"{'scheme':>8} {'dt [s]':>8} {'steps':>6} {'max|dTe|':>10} {'max|dTi|':>10} {'T* vs T_i':>10} {'E err':>9}")
for lab in ['implicit', 'combined', 'split']:
  for dt in [20.0, 10.0, 5.0, 2.5, 1.25]:
    h, F, maxE, maxT = run(dt, tend, scheme=lab)
    Te_a, Ti_a = ode.sol(h[:, 0])
    print(f"{lab:>8} {dt:8.2f} {len(h):6d} {np.max(np.abs(h[:, 1] - Te_a)) / 0.8:10.2e} {np.max(np.abs(h[:, 2] - Ti_a)) / 0.8:10.2e}"
          f" {maxT:10.1e} {maxE:9.1e}", flush=True)
  print(f'   end (t = {tend:.0f} s): kinetic T_e = {h[-1,1]:.5f}, T_i = {h[-1,2]:.5f};  Braginskii {Te_a[-1]:.5f}, {Ti_a[-1]:.5f}')

print('\n(c) stiff limit: one step, dt = 1e5 x e-folding time')
for lab in ['implicit', 'combined']:
  h, F, maxE, maxT = run(1e5 * tau_eq, 1e5 * tau_eq, scheme=lab)
  print(f'   {lab}:')
  print(f'   T_e = {h[-1,1]:.6f}, T_i = {h[-1,2]:.6f} (common T = {0.5*(Te0+Ti0):.6f} in the continuum);  E err = {maxE:.1e}')
  Fm = g.maxwellian_content(n, h[-1, 2])
  print(f'   electrons = discrete Maxwellian at T_i: max|F - F_M|/max F = {np.max(np.abs(F[0].sum(1) - Fm.sum(1))) / Fm.max():.1e}')

print('\n(d) beam 20-300 keV (2% of n) on a 1 keV core: energy lost by the beam to ions vs to electrons')
gb = MomentumGrid(Emin_kev=1e-3, Emax_kev=1e3, dlnp=0.1, nxi=8)
cb = Collisions(gb, lnL)
sel = (gb.eps > 20) & (gb.eps < 300)
Fb = np.zeros((gb.nk, gb.nxi)); Fb[sel, -1] = gb.Vp[sel] * gb.eps[sel]**-4.5
Fb *= 0.02 * n / Fb.sum()
F0 = (gb.maxwellian_content(n, 1.0) + Fb)[None]
dt = 0.05
Fee, _ = cb.step_b(F0, dt)
eps_i = np.array([1.5 * n * 1.0 * KEV])
Fei, _ = cb.ei_step_b(F0, eps_i, ni, dt)                  # the e-i operator alone (tail: not stiff)
tail = gb.eps > 20
dWee = np.einsum('kj,k->', (Fee[0] - F0[0])[tail], gb.eps[tail])
dWei = np.einsum('kj,k->', (Fei[0] - F0[0])[tail], gb.eps[tail])
print(f'   one {dt} s step, energy change of the >20 keV part: e-e {dWee:.3e}, e-i {dWei:.3e} keV/cm^3  (ratio {dWei/dWee:.1e}; m_e/m_p = {ME/MP:.1e})')
