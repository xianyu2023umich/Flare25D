"""
Test 22: heat conduction vs Spitzer-Harm, from collisional to nonlocal.

Setup: a small temperature ripple T(s) = T0 + dT cos(pi s / L) between two mirror walls (the same as a
periodic box of length 2L, wavenumber k = pi / L), uniform density, ions at rest (n_i = n0, Z = 1).
The face field keeps the net electron flux zero at every face (no current), so the only transport
is heat. Collisions: physical e-e energy relaxation and e-e + e-i pitch-angle scattering, with
momentum-conserving e-e. No fluid; the electrons alone.

Measured (amplitudes of the sin(pi s/L) part, time-averaged over the last 30% of the run):
  q / q_SH   heat flux / ( kappa_SH k dT ),  kappa_SH = 3.20 n T tau_e / m_e  (Z = 1)
  E / E_Br   E|| / ( (1 + 0.71) k dT / e ),  the zero-current field (pressure + thermal force), Z = 1
vs the Knudsen number k lambda_e, lambda_e = sqrt(T/m) tau_e (Braginskii tau_e).
Spitzer-Harm/Braginskii hold for k lambda_e -> 0; the heat flux falls below them as k lambda_e grows.

Heat flux: the energy that actually crosses each face in the face step (the transported flux);
the cell moment sum(F v xi eps) is also printed (with dt >> tau it is not the transported flux).
Usage: python test_conduction.py klam [ns] [outdir]   (env NXI, DLNP, TMAX = max run in tau_e, DTDIV = dt divider,
 defaults since Test 27: COLL=implicit (combined implicit collision step, Test 24), MSHAPE=kernel (exact
 field-particle e-e kernel, Test 26), FACE=full (UGKS collided lean from the full operator, Test 25);
 COLL=split, MSHAPE=nus, FACE=nu: the earlier choices; LEGACY=1 sets all three,
 LORENTZ=1: e-i deflection only, exact answers E = 2.5 dT/ds / e (1.462 E_Br), kappa = 128/(3 pi) = 13.58 n T tau/m (4.24 kappa_SH))
"""
import os
import sys
import time
import numpy as np
from grid import MomentumGrid, QE, KEV, ME
from coupled import Coupled
from efield_face import FaceField

klam = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-2
ns = int(sys.argv[2]) if len(sys.argv) > 2 else 32
outdir = sys.argv[3] if len(sys.argv) > 3 else 'out'
nxi = int(os.environ.get('NXI', 16))
dlnp = float(os.environ.get('DLNP', 0.1))
T0, dTr, n0, lnL = 1.0, 0.05, 1e10, 20.0                 # keV, dT/T0, cm^-3

Te_erg = T0 * KEV
tau = 3 * np.sqrt(ME) * Te_erg**1.5 / (4 * np.sqrt(2 * np.pi) * n0 * QE**4 * lnL)
lam = np.sqrt(Te_erg / ME) * tau
L = np.pi * lam / klam
fine = (T0, 20 * T0, dlnp / 4)
g = MomentumGrid(Emin_kev=3e-3, Emax_kev=30 * T0, dlnp=dlnp, nxi=nxi, from_zero=True, fine=fine)
cp = Coupled(ns, L, g, order=2)
col = cp.col
col.mshape = os.environ.get('MSHAPE', 'nus' if os.environ.get('LEGACY') == '1' else col.mshape)   # e-e momentum return (Test 26)
assert abs(col.lnL - lnL) < 1e-12
ds = cp.ds
dt = 0.4 * ds / g.v.max() / float(os.environ.get('DTDIV', 1))
k = np.pi / L
sc = cp.sc
sf = np.arange(1, ns) * ds                               # interior faces
tend = min(float(os.environ.get('TMAX', 200)), 30.0 / klam) * tau
nst = max(int(np.ceil(tend / dt)), 20)
kappa = 3.20 * n0 * Te_erg * tau / ME                    # erg / (cm s K-in-erg)
vxe = (g.v[:, None] * g.xi1[None, :]) * g.eps[:, None]   # keV cm / s per electron
print(f'k lambda = {klam:g}: L = {L:.3e} cm, lambda/ds = {lam / ds:.2f}, tau = {tau:.2e} s, '
      f'dt = {dt / tau:.3g} tau, {nst} steps to {nst * dt / tau:.0f} tau;  grid {g.nk} x {g.nxi}, {ns} cells', flush=True)

F = np.stack([g.maxwellian_content(n0, T0 * (1 + dTr * np.cos(k * s))) for s in sc])
ni = n0 * np.ones(ns)
N0, W0 = F.sum(), g.energy(F).sum()
cosc, sinc, sinf = np.cos(k * sc), np.sin(k * sc), np.sin(k * sf)


def face_heat_flux(dF, work):
    """Heat flux actually carried through each interior face this step (erg cm^-2 s^-1), from the
    energy the face step moved: dW_i - (half the field work of each adjacent face) = x_i - x_{i+1},
    x = Q dt / ds, with x = 0 at the two walls."""
    wf = np.concatenate([[0.0], work, [0.0]])
    net = g.energy(dF) - 0.5 * (wf[:-1] + wf[1:])
    return -np.cumsum(net)[:-1] * ds / dt * KEV


def amps(F, U, dF, work):
    T = g.T_of(g.energy(F) / F.sum((1, 2)))
    dT = 2 * np.mean((T - T.mean()) * cosc)              # keV
    q = np.einsum('ikj,kj->i', F, vxe) * KEV             # erg / cm^2 / s, cell moment (after collisions)
    qc = 2 * np.mean(q * sinc)
    qf = face_heat_flux(dF, work)
    qa = np.sum(qf * sinf) / np.sum(sinf**2)
    Ef = -U[1:-1] * KEV / (QE * ds)                      # statV/cm along +s
    Ea = np.sum(Ef * sinf) / np.sum(sinf**2)
    qSH = kappa * k * dT * KEV
    EBr = 1.71 * k * dT * KEV / QE
    return qa / qSH, Ea / EBr, dT, T, qc / qSH


ff, U = FaceField(cp), None
t0 = time.time()
hist = []
LEGACY = os.environ.get('LEGACY') == '1'
IMPL = os.environ.get('COLL', 'split' if LEGACY else 'implicit') == 'implicit'   # combined implicit collision step (Test 24)
LORENTZ = os.environ.get('LORENTZ') == '1'      # e-i deflection only (no e-e): exact Lorentz-gas answers
col_L = type(col)(g, lnL=lnL, momentum=False)      # no e-e momentum restore (there is no e-e)
nuD_ei = (4 * np.pi * QE**4 * lnL / ((g.pc * ME * 2.99792458e10)**2 * g.v))[None, :] * ni[:, None]
FULL = os.environ.get('FACE', 'nu' if LEGACY else 'full') == 'full'   # face lean from the full collision operator (Test 25)
if FULL:
    ff.lean = dict(col=col_L, nuD='face', energy=False) if LORENTZ else dict(col=col, ni=ni)
for it in range(nst):
    nuD = nuD_ei if LORENTZ else col.nuD_cells(F, None, ni)
    dF, U = ff.solve(F, dt, nuD, Us=U)
    F = F + dF
    if LORENTZ:
        F = col_L.pitch_step_b(F, dt, None, nuD=nuD)
    elif IMPL:
        F, _ = col.step_implicit_b(F, dt, ni=ni)
    else:
        F, _ = col.energy_step_b(F, dt)
        F = col.pitch_step_b(F, dt, None, ni=ni)
    rq, rE, dT, T, rc = amps(F, U, dF, ff.face_work)
    hist += [(it + 1) * dt / tau, rq, rE, dT, rc]
    if (it + 1) % max(nst // 10, 1) == 0:
        print(f'  t = {(it + 1) * dt / tau:7.1f} tau  q/q_SH = {rq:.4f} (cell moment {rc:.4f})  E/E_Br = {rE:.4f}  dT/dT0 = {dT / (dTr * T0):.4f}  '
              f'mass {F.sum() / N0 - 1:+.1e}  energy {g.energy(F).sum() / W0 - 1:+.1e}  '
              f'max|net flux|/(n vT) {np.max(abs(ff.face_resid)) / (n0 * np.sqrt(Te_erg / ME)):.1e}   [{time.time() - t0:.0f} s]', flush=True)
h = np.array(hist).reshape(-1, 5)
last = h[h[:, 0] >= 0.7 * h[-1, 0]]
rq, rE, rc = last[:, 1].mean(), last[:, 2].mean(), last[:, 4].mean()
print(f'RESULT{" LORENTZ" if LORENTZ else ""}{" IMPLICIT" if IMPL else ""}{" FACEFULL" if FULL else ""}{" KERNEL" if IMPL and col.mshape == "kernel" else ""} klam {klam:g} ns {ns} nxi {nxi} dlnp {dlnp:g} dt {dt / tau:.3g} tau: q/q_SH = {rq:.4f} (spread {np.ptp(last[:, 1]):.1e}, cell moment {rc:.4f})  '
      f'E/E_Br = {rE:.4f} (spread {np.ptp(last[:, 2]):.1e})   [{time.time() - t0:.0f} s]', flush=True)
tag = f'{klam:g}_n{ns}_x{nxi}_p{dlnp:g}_d' + os.environ.get('DTDIV', '1') + ('_lorentz' if LORENTZ else '') + ('_impl' if IMPL else '') + ('_ff' if FULL else '') + ('_kern' if IMPL and col.mshape == 'kernel' else '')
np.savez(f'{outdir}/conduction_{tag}.npz', hist=h, sc=sc, T=T, F_sum=F.sum(2), klam=klam, rq=rq, rE=rE)
