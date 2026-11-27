"""
Test 15: UGKS face flux for streaming (Coupled._stream_rhs with nuD), step 1 of the plan (no E||).

Lorentz gas: electrons streaming along s and pitch-angle scattered at a fixed rate nu (off fixed
ions; no energy change, no E||, no fluid). Each speed bin is independent; nu_k is set so that every
bin has the same Knudsen number Kn = lambda/dx = (v_k/nu_k)/dx.

(a) nu = 0: the UGKS flux must equal the upwind flux to round-off.
(b) Decay of a density mode N = N0 (1 + eps cos(k s)), k = pi/L (walls: mirror), isotropic at t = 0.
    Exact reference: the SAME discrete-xi equation (our xi cells and our discrete scattering matrix),
    exact in s and t for one Fourier mode:  da_j/dt = -i k v xi_j a_j + nu (S a)_j  (matrix exponential).
    It covers every regime: phase mixing (Kn >> 1) to diffusion (Kn << 1, D = v^2 <xi^2>/nu).
    Measure: the decay 1 - amp(t)/amp(0) of the scheme vs the reference, Kn = 1e-4 ... 1e2,
    upwind vs UGKS, ns = 32 and 64. (Long diffusive decays are capped at nsteps_max steps; the
    comparison is of the decay amount, which is what an excess numerical diffusion inflates.)
(c) Exactness and positivity: number per bin to round-off; min F >= 0 for a steep isotropic top-hat
    (strong collisions: the tilt term at a jump) and a forward beam blob (weak collisions).
Usage: python test_ugks.py
"""
import numpy as np
from scipy.linalg import expm
from grid import MomentumGrid
from coupled import Coupled
from collisions import Collisions

L, nxi = 1e9, 16
g = MomentumGrid(Emin_kev=0.9, Emax_kev=1.2, dlnp=0.1, nxi=nxi)
col = Collisions(g)
K = g.nk
print(f'{K} speed bins x {nxi} xi bins;  <xi^2> discrete = {np.sum(g.xi1**2 * g.dxi / 2):.5f}')


def scatter_matrix():
    """Our discrete pitch-angle operator per unit nu, acting on contents F_j (same as pitch_step_b)."""
    c = 0.5 * col.xfac
    a, b = c / g.dxi[:-1], c / g.dxi[1:]
    S = np.zeros((nxi, nxi))
    for j in range(nxi - 1):                        # flux j -> j+1 = a_j F_j - b_j F_{j+1}
        S[j, j] -= a[j]; S[j, j + 1] += b[j]
        S[j + 1, j] += a[j]; S[j + 1, j + 1] -= b[j]
    return S


S = scatter_matrix()


def reference_decay(k, v, nu, t):
    M = -1j * k * v * np.diag(g.xi1) + nu * S
    a0 = 0.5 * g.dxi.astype(complex)
    return 1.0 - np.real(np.sum(expm(M * t) @ a0)) / np.sum(a0.real)


def run(ns, Kn, ugks, F0, nsteps_max=4000, tend=None, slow=1.0, surv=True):
    cp = Coupled(ns, L, g, order=2); cp.ugks_survival = surv
    dx = cp.ds
    nu = (g.v / (Kn * dx))[None, :] * np.ones((ns, 1))         # (ns, K)
    dt = 0.4 * dx / (slow * g.v.max())          # slow > 1: the bin moves slowly compared with the fastest electrons
    if tend is None:
        k = np.pi / L
        D = g.v.min()**2 * np.sum(g.xi1**2 * g.dxi / 2) / nu.min()
        tend = min(0.5 / (D * k * k), 3.0 / (k * g.v.min()), nsteps_max * dt)
    nst = int(np.ceil(tend / dt)); dt = tend / nst
    F = F0.copy(); N0 = F.sum(axis=(0, 2)); fmin = fmid = F.min()
    for _ in range(nst):
        if ugks:                        # one time-integrated UGKS flux per step (as in Coupled.step2)
            F = F + dt * cp._stream_rhs(F, 2, dt, nu)
        else:                           # current scheme: MUSCL upwind, Heun
            F1 = F + dt * cp._stream_rhs(F, 2)
            F2 = F1 + dt * cp._stream_rhs(F1, 2)
            F = 0.5 * (F + F2)
        fmid = min(fmid, F.min())                      # after streaming, before scattering (transient)
        F = col.pitch_step_b(F, dt, None, nuD=nu)
        fmin = min(fmin, F.min())                      # the state
    dN = np.max(np.abs(F.sum(axis=(0, 2)) - N0) / N0)
    run.fmid = fmid
    return F, tend, cp, dN, fmin


# (a) nu = 0: the UGKS flux must reduce to MUSCL-Hancock (one-step second-order upwind) exactly
ns = 32
cp = Coupled(ns, L, g, order=2)
rng = np.random.default_rng(1)
Fr = rng.random((ns, K, nxi)); h = 0.3 * cp.ds / g.v.max()
R0 = cp._stream_rhs(Fr, 2, h, np.zeros((ns, K)))
# independent MUSCL-Hancock: face value = upwind face state - v xi (h/2) slope/ds  (mirror walls)
vxi = g.v[:, None] * g.xi1[None, :]
Fg_ = np.concatenate([Fr[:1][:, :, cp.mirror], Fr, Fr[-1:][:, :, cp.mirror]], axis=0)
a_, b_ = Fr - Fg_[:-2], Fg_[2:] - Fr
sl = np.where(a_ * b_ > 0, np.sign(a_) * np.minimum(np.minimum(2 * abs(a_), 2 * abs(b_)), 0.5 * abs(a_ + b_)), 0.0)
slg = np.concatenate([-sl[:1][:, :, cp.mirror], sl, -sl[-1:][:, :, cp.mirror]], axis=0)
Fgh = np.concatenate([Fr[:1][:, :, cp.mirror], Fr, Fr[-1:][:, :, cp.mirror]], axis=0)
fl = Fgh[:-1] + 0.5 * slg[:-1] - vxi * (h / 2) * slg[:-1] / cp.ds         # from the left cell
fr = Fgh[1:] - 0.5 * slg[1:] - vxi * (h / 2) * slg[1:] / cp.ds           # from the right cell
Phi = vxi * np.maximum(np.where(cp.pos[None, None, :], fl, fr), 0.0)
d = np.max(np.abs(R0 + (Phi[1:] - Phi[:-1]) / cp.ds)) / np.max(np.abs(R0))
print(f'(a) nu = 0: UGKS vs independent MUSCL-Hancock, max rel diff = {d:.1e}')

# (b) mode decay
eps = 0.1
print('\n(b) decay of cos(pi s/L): scheme decay / exact decay   (1 = exact; >1 = too much diffusion)')
print('    upwind = current scheme (MUSCL + Heun); UGKS = one time-integrated flux per step.')
print('    v dt/dx = 0.4/slow: slow = 1 is a bin at the fastest speed, slow = 30 a slow (collisional) bin in a real run')
print(f"{'Kn':>8} {'slow':>5} {'ns':>4} {'exact decay':>12} {'upwind':>10} {'UGKS no P':>10} {'UGKS':>9} {'dN/N':>8}")
for slow in [1.0, 30.0]:
  for Kn in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]:
    for ns in ([32, 64] if slow == 1.0 else [32]):
        cpx = Coupled(ns, L, g, order=2)
        F0 = (1 + eps * np.cos(np.pi * cpx.sc / L))[:, None, None] * (0.5 * g.dxi)[None, None, :] * np.ones((1, K, 1))
        Fu, tend, _, _, _ = run(ns, Kn, False, F0, slow=slow)
        F1, _, _, _, _ = run(ns, Kn, True, F0, tend=tend, slow=slow, surv=False)
        Fg, _, _, dN, _ = run(ns, Kn, True, F0, tend=tend, slow=slow)
        kk = np.pi / L
        proj = lambda F: (2.0 / ns) * np.sum(F.sum(axis=2) * np.cos(kk * cpx.sc)[:, None], axis=0) / eps   # per bin
        k0 = K // 2
        v = g.v[k0]; nu = v / (Kn * cpx.ds)
        ref = reference_decay(kk, v, nu, tend)
        amp0 = proj(F0)[k0]
        d = lambda F: (1 - proj(F)[k0] / amp0) / ref
        print(f'{Kn:8.0e} {slow:5.0f} {ns:4d} {ref:12.4e} {d(Fu):10.3f} {d(F1):10.3f} {d(Fg):9.3f} {dN:8.1e}', flush=True)

# (c) positivity
print('\n(c) positivity with steep initial data: min F / max F0 of the state (after scattering), and the')
print('    transient min after streaming before scattering refills the direction bins; current scheme for reference')
ns = 64
cpx = Coupled(ns, L, g, order=2)
hat = ((cpx.sc > 0.3 * L) & (cpx.sc < 0.5 * L)).astype(float)
for name, F0 in [('isotropic top-hat', (1e-3 + hat)[:, None, None] * (0.5 * g.dxi)[None, None, :] * np.ones((1, K, 1))),
                 ('forward beam blob', (1e-3 + hat)[:, None, None] * np.where(g.xc > 0.8, 1.0, 1e-6)[None, None, :] * np.ones((1, K, 1)))]:
    for Kn in [1e-3, 1e-1, 10.0, 1e6]:
        for slow in [1.0, 30.0]:
            F, tend, _, dN, fmin = run(ns, Kn, True, F0, nsteps_max=400, slow=slow); fmid = run.fmid
            _, _, _, _, fu = run(ns, Kn, False, F0, tend=tend, slow=slow)
            print(f'  {name:18s} Kn = {Kn:6.0e} slow = {slow:3.0f}: state {fmin / F0.max():+.1e}  transient {fmid / F0.max():+.1e}'
                  f'   (current scheme state {fu / F0.max():+.1e})   dN/N = {dN:.1e}')
