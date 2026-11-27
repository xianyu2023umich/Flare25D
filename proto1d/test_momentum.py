"""
Test 20: momentum-conserving e-e collisions (Collisions(momentum=True), item 6 in collisions.py).
  A  one cell, electrons only, drifting Maxwellian (drift 0.1 v_T), 40 steps of dt = tau_ee:
     momentum, number and energy must be unchanged by e-e collisions (all exact).
  B  same with protons at rest (n_i = n_e): the momentum must now decay, at the e-i rate only.
  C  conductivity: uniform plasma, imposed small electron flux at every face, E|| from the face solve
     (as in Test 19), 30 collision times (with momentum conserved the current rings for ~12 tau); sigma vs Spitzer (Z = 1, 1.96 n e^2 tau_e / m).
     Restoring shape nu_D^ee and nu_s^ee; momentum=False for reference.
Usage: python test_momentum.py [ncells for C, default 25]
"""
import time
import numpy as np
from grid import MomentumGrid, QE, KEV
from coupled import Coupled
from efield_face import FaceField

g = MomentumGrid(Emin_kev=3e-3, Emax_kev=150.0, dlnp=0.1, nxi=16, from_zero=True, fine=(0.2, 4.0, 0.025))
T0, n0 = 0.2, 1e10


def drifting(n, T, beta):
    """Maxwellian content times (1 + beta p xi / <p>): a small drift, exact number and energy."""
    F = n * g.maxwellian_content(1.0, T)
    from grid import phat_of_kev
    pk = phat_of_kev(g.eps)
    return F * (1.0 + beta * pk[:, None] * g.xi1[None, :] / np.sum(F.sum(1) * pk) * n)


NSC = int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 25
cp = Coupled(NSC, 1e9, g, order=2)
col = cp.col
tau = 1.0 / (2.91e-6 * n0 * col.lnL * (1e3 * T0)**-1.5)
vT = np.sqrt(2 * T0 / 511.0)
print(f'grid {g.nk} x {g.nxi};  T = {T0} keV, n = {n0:.0e}, tau_ee = {tau:.2e} s')
for label, ni in [('A  electrons only', None), ('B  with protons  ', np.array([n0]))]:
    for mom in [False, True]:
        col.momentum = mom
        F = drifting(n0, T0, 0.1 * vT * 3)[None]
        P0, N0, W0 = col.momentum_of(F)[0], F.sum(), g.energy(F).sum()
        Pt = []
        for _ in range(40):
            if ni is None:
                F, T = col.step_b(F, tau)
            else:
                F, T = col.energy_step_b(F, tau)
                F = col.pitch_step_b(F, tau, T, ni=ni)
            Pt.append(col.momentum_of(F)[0] / P0)
        print(f'{label} momentum={str(mom):5}: P/P0 after 1, 10, 40 tau = {Pt[0]:.6f} {Pt[9]:.6f} {Pt[39]:.3e}   '
              f'|dN|/N {abs(F.sum() / N0 - 1):.1e}  |dW|/W {abs(g.energy(F).sum() / W0 - 1):.1e}  minF/maxF {F.min() / F.max():+.1e}')
        if ni is not None and mom:
            rate = -np.log(Pt[9] / Pt[0]) / (9 * tau)
            print(f'    momentum decay rate {rate * tau:.3f} / tau_ee')


def spitzer_sigma(n, T):
    t = 3 * np.sqrt(9.109e-28) * (T * KEV)**1.5 / (4 * np.sqrt(2 * np.pi) * n * QE**4 * col.lnL)
    return 1.96 * n * QE**2 * t / 9.109e-28


ns = NSC
ds = cp.ds
import os
dt = 0.4 * ds / g.v.max() / float(os.environ.get('DTDIV', '1'))
print(f'\nC  conductivity, {ns} cells (lambda_T/ds = {np.sqrt(2 * T0 / 511.0) * 3e10 * tau / ds:.2f}), dt = {dt:.2e} s = {dt / tau:.3f} tau, {float(os.environ.get("TEND", "30")):.0f} tau')
for mom, shape in [(False, 'nuD'), (True, 'nuD'), (True, 'nus')]:
    col.momentum, col.mshape = mom, shape
    t0 = time.time()
    G0 = 0.01 * n0 * vT * 3e10
    F = n0 * np.ones(ns)[:, None, None] * g.maxwellian_content(1.0, T0)[None]
    ni = n0 * np.ones(ns)
    ff, U = FaceField(cp), None
    TEND = float(os.environ.get('TEND', '30')); nst = int(round(TEND * tau / dt)); Eacc = []
    for it in range(nst):
        ff.ghosts = (F[0].copy(), F[-1].copy())
        dF, U = ff.solve(F, dt, col.nuD_cells(F, None, ni), Us=U, target=np.full(ns + 1, G0))
        F = F + dF
        F, T = col.energy_step_b(F, dt)
        F = col.pitch_step_b(F, dt, T, ni=ni)
        Eacc.append((-U[1:-1] * KEV / (QE * ds))[2:-2].mean())         # interior mean E||, every step
    Eacc = np.array(Eacc); t = (np.arange(nst) + 1) * dt
    sa = lambda a, b: -QE * G0 / Eacc[(t > a * tau) & (t <= b * tau)].mean()   # sigma from E averaged over [a, b] tau
    s_fin = sa(0.7 * TEND, TEND)
    Tm = T[2:-2].mean()
    print(f'   momentum={str(mom):5} shape={shape}: sigma = {s_fin:.3e} s^-1 (E averaged over the last 30%)  ratio to Spitzer {s_fin / spitzer_sigma(n0, Tm):.3f}'
          f'   [40-70%: {sa(0.4 * TEND, 0.7 * TEND) / s_fin:.3f} of that;  step-to-step E scatter {np.std(Eacc[t > 0.7 * TEND * tau]) / abs(Eacc[t > 0.7 * TEND * tau].mean()):.1e}]  [{time.time() - t0:.0f} s]', flush=True)
