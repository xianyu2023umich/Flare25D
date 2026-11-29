"""
Test 23: the Spitzer problem in one uniform cell - transport coefficients of the collision operator alone.

A fixed drive stands in for a gradient and a field (uniform density, Maxwellian f0 at T0):
    dF/dt = C(F) - v xi f0 [ (x^2 - 3/2) g + a ],    x^2 = eps/T0,  g = dlnT/ds,  a = eE/T0
(the first-order Chapman-Enskog problem). The drive is odd in xi, so f0 keeps its number and energy;
the steady state of  F <- C_dt(F + dt S)  solves C(F) = S exactly whatever dt (implicit collisions).
Two runs (g only; a only) give the linear response; zero electron flux sets the field:
    a* = -Gamma_g / Gamma_a  ->  eE = -(1 + beta) grad T,   kappa = -(q_g + a* q_a) / (T0 g),
    sigma = e^2 Gamma_a / (T0 a) / ... (electrons drift against E).
Reference (Z = 1): Spitzer-Harm / Epperlein-Haines: sigma = 1.96 n e^2 tau / m, beta = 0.71, kappa = 3.20 n T tau / m.
Lorentz gas (e-i deflection only, exact): sigma = 3.39 (32/(3 pi)), beta = 1.5, kappa = 13.58 (128/(3 pi)).
Second table: the same at dt = 0.5, 5, 50 tau, split steps (energy_step_b + pitch_step_b, momentum
returned after each) vs the combined implicit step (Collisions.step_implicit_b, Test 24), with the fixed
return shape ('nus') and with the exact field-particle kernel ('kernel', Test 26).
Usage: python test_spitzer0d.py
"""
import numpy as np
from grid import MomentumGrid, QE, KEV, ME, C
from collisions import Collisions

T0, n0, lnL = 1.0, 1e10, 20.0
Te = T0 * KEV
tau = 3 * np.sqrt(ME) * Te**1.5 / (4 * np.sqrt(2 * np.pi) * n0 * QE**4 * lnL)
lam = np.sqrt(Te / ME) * tau


def run(g, model, dt_tau=0.5, ntau=600, **colkw):
    col = Collisions(g, lnL=lnL, **(dict(momentum=False) if model == 'lorentz' else colkw))   # Lorentz: no e-e momentum to give back
    f0 = g.maxwellian_content(n0, T0)[None]                        # (1, K, J)
    vxi = (g.v[:, None] * g.xi1[None, :])[None]
    x2 = (g.eps / T0)[None, :, None]
    ni = np.array([n0])
    nuD_ei = (4 * np.pi * QE**4 * lnL / ((g.pc * ME * C)**2 * g.v))[None, :] * n0
    dt = dt_tau * tau
    eps_drive = 1e-3 / lam                                           # small drive (per cm)
    out = {}
    for name, S in (('g', -vxi * f0 * (x2 - 1.5) * eps_drive), ('a', -vxi * f0 * eps_drive)):
        F = f0.copy()
        hist = []
        for it in range(int(ntau / dt_tau)):
            F = F + dt * S
            if model == 'lorentz':
                F = col.pitch_step_b(F, dt, None, nuD=nuD_ei)
            elif model == 'implicit':
                F, T = col.step_implicit_b(F, dt, ni=ni)
            else:
                F, T = col.energy_step_b(F, dt)
                F = col.pitch_step_b(F, dt, T, ni=ni)
            Gam = np.einsum('ikj,kj->', F, vxi[0])
            hist.append(Gam)
        q = np.einsum('ikj,kj,k->', F, vxi[0], g.eps) * KEV            # erg / cm^2 / s
        conv = abs(hist[-1] / hist[int(0.8 * len(hist))] - 1)
        out[name] = (Gam / eps_drive, q / eps_drive, conv)
    (Gg, qg, cg), (Ga, qa, ca) = out['g'], out['a']
    a_star = -Gg / Ga                                                # eE/T per unit g
    beta = -a_star - 1.0
    kappa = -(qg + a_star * qa) / Te / (n0 * Te * tau / ME)          # in n T tau / m
    # E run: drive a = eE/T; electrons drift -> flux Gamma_a a; current j = -e Gamma, E = a T / e
    sigma = -QE * (Ga) / (Te / QE) / (n0 * QE**2 * tau / ME)          # sign: flux along -E for electrons
    return sigma, beta, kappa, max(cg, ca)


g = MomentumGrid(Emin_kev=3e-3, Emax_kev=30 * T0, dlnp=0.1, nxi=16, from_zero=True, fine=(T0, 20 * T0, 0.025))
print(f'grid {g.nk} x {g.nxi};  reference Z=1: sigma 1.96, beta 0.71, kappa 3.20;  Lorentz: 3.39, 1.50, 13.58')
print(f"{'operator':>34} {'sigma':>7} {'beta':>7} {'kappa':>7} {'conv':>8}")
for label, model, kw in [('Lorentz (e-i deflection only)', 'lorentz', {}),
                         ('e-e + e-i, momentum restore nus', 'full', dict(momentum=True, mshape='nus')),
                         ('e-e + e-i, momentum restore nuD', 'full', dict(momentum=True, mshape='nuD')),
                         ('e-e + e-i, field-particle kernel', 'implicit', dict(momentum=True, mshape='kernel')),
                         ('e-e + e-i, no momentum restore', 'full', dict(momentum=False))]:
    s, b, k, c = run(g, model, **kw)
    print(f'{label:>34} {s:7.3f} {b:7.3f} {k:7.3f} {c:8.1e}', flush=True)
print(f"\n{'operator':>34} {'dt/tau':>7} {'sigma':>7} {'beta':>7} {'kappa':>7} {'conv':>8}")
for label, model, ms in [('split steps, nus shape', 'full', 'nus'), ('combined implicit, nus shape', 'implicit', 'nus'),
                         ('combined implicit, kernel', 'implicit', 'kernel')]:
    for dtt, nt in [(0.5, 600), (5.0, 3000), (50.0, 20000)]:
        s, b, k, c = run(g, model, dt_tau=dtt, ntau=nt, momentum=True, mshape=ms)
        print(f'{label:>34} {dtt:7.1f} {s:7.3f} {b:7.3f} {k:7.3f} {c:8.1e}', flush=True)
