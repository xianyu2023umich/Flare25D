"""
Ohm-consistency check (design_notes §1.5, item 4): does the tier-1 Ohm's law give the same face
potential step U as the tier-2 face solve, in collisional states from Test 21 (hot spot) and Test 19
(beam + return current)? Reads out/ohm/cap_*.pkl from ohm_capture.py.

For each captured face problem:
  U_true : the U the run solved (real f)                                  [re-solved here as a pipeline check]
  U_G    : the same face solve with every cell's f replaced by the tier-1 reconstruction f_G
  U_mix  : alternate cells real / f_G (both orientations): each face is a tier-2 | tier-1 interface
  U_ohm  : the tier-1 Ohm's law at the face,  U = [ (P∥R - P∥L) - R∥ ds ] / n_f
           R∥ in the q-form (friction from the electron flux Γ, thermal force from the energy flux Q),
           coefficients calibrated from THIS grid's collision operator (0D drive runs, as test_spitzer0d)
  U_ohmT : the same with the thermal force from ∇T (Braginskii form), for reference

f_G (equations.md §3c, Grad-type): bi-Maxwellian x (even: 1, x∥², x⊥²; odd: x∥, x∥³, x∥x⊥²), the six
coefficients from two 3x3 solves so the discrete n, W, P⊥/P∥, Γ, q∥, q⊥ are exact. Tier-1 P∥ = W/(1/2 + R).
Test 19: only the thermal part (E < 10 keV) is replaced; the beam stays kinetic.

Usage: python ohm_check.py [capdir] [labels...]
"""
import sys
import glob
import pickle
import numpy as np
from grid import MomentumGrid, KEV, QE, ME
from coupled import Coupled
from collisions import Collisions
from efield_face import FaceField

capdir = sys.argv[1] if len(sys.argv) > 1 else 'out/ohm'
only = sys.argv[2:]


def setup(case):
    if case == 't21':
        g = MomentumGrid(Emin_kev=3e-4, Emax_kev=50.0, dlnp=0.1, nxi=16, from_zero=True)
        return g, Coupled(100, 2e9, g, order=2), None
    g = MomentumGrid(Emin_kev=3e-3, Emax_kev=150.0, dlnp=0.1, nxi=16, from_zero=True, fine=(0.2, 4.0, 0.025))
    return g, Coupled(50, 1e9, g, order=2), g.eps < 10.0          # Test 19: thermal = below 10 keV (the replaced part)


# ---------------- moments (cgs: erg, cm, s) ----------------
def xi3(g):
    return (g.xe[1:]**4 - g.xe[:-1]**4) / 4 / g.dxi


def moments(g, F):
    x3 = xi3(g)
    vpv = (g.pv * g.v)[:, None]                                    # p v * v  (keV cm/s)
    n = F.sum((-1, -2))
    W = np.einsum('...kj,k->...', F, g.eps) * KEV
    Pp, Pt = [P * KEV for P in g.pressures(F)]
    Gam = np.einsum('...kj,k,j->...', F, g.v, g.xi1)
    qpar = np.einsum('...kj,kj->...', F, vpv * x3[None, :]) * KEV          # m ∫ v∥^3 f
    qperp = np.einsum('...kj,kj->...', F, vpv * 0.5 * (g.xi1 - x3)[None, :]) * KEV   # (m/2) ∫ v∥ v⊥^2 f
    Q = np.einsum('...kj,k,j->...', F, g.eps * g.v, g.xi1) * KEV          # energy flux (relativistic eps)
    return dict(n=n, W=W, Pp=Pp, Pt=Pt, G=Gam, qpar=qpar, qperp=qperp, Q=Q)


def fG(g, F, mask=None):
    """Tier-1 reconstruction of each cell (ns, K, J); mask (K,): only those speed bins are replaced."""
    if mask is not None:
        Fm = np.where(mask[None, :, None], F, 0.0)
        return np.where(mask[None, :, None], fG(g, Fm), F)
    m = moments(g, F)
    R = m['Pt'] / m['Pp']
    Ppar = m['W'] / (0.5 + R)                                     # tier 1: pressures from W (non-relativistic)
    Tpar, Tperp = Ppar / m['n'] / KEV, R * Ppar / m['n'] / KEV     # keV
    x3 = xi3(g)
    out = np.empty_like(F)
    for i in range(F.shape[0]):
        a2 = g.eps[:, None] * g.xi2[None, :] / Tpar[i]             # x∥^2  (bin averages)
        b2 = g.eps[:, None] * (1 - g.xi2[None, :]) / Tperp[i]      # x⊥^2
        lm = -(a2 + b2)
        M = g.Vp[:, None] * g.dxi[None, :] * np.exp(lm - lm.max())
        sx = np.sqrt(g.eps / Tpar[i])[:, None]                     # |x∥| / |xi|
        x1 = sx * g.xi1[None, :]
        x3c = sx**3 * x3[None, :]
        xpe = sx * np.sqrt(g.eps / Tperp[i])[:, None]**2 * (g.xi1 - x3)[None, :]   # x∥ x⊥^2
        E = [M, M * a2, M * b2]
        O = [M * x1, M * x3c, M * xpe]
        mom_e = lambda B: np.array([B.sum(), (B * g.eps[:, None]).sum() * KEV,
                                    ((g.pv[:, None] * 0.5 * (1 - g.xi2[None, :]) - R[i] * g.pv[:, None] * g.xi2[None, :]) * B).sum()])
        mom_o = lambda B: np.array([(B * (g.v[:, None] * g.xi1[None, :])).sum(),
                                    (B * (g.pv * g.v)[:, None] * x3[None, :]).sum() * KEV,
                                    (B * (g.pv * g.v)[:, None] * 0.5 * (g.xi1 - x3)[None, :]).sum() * KEV])
        Ae = np.array([mom_e(B) for B in E]).T
        Ao = np.array([mom_o(B) for B in O]).T
        ce = np.linalg.solve(Ae, [m['n'][i], m['W'][i], 0.0])
        co = np.linalg.solve(Ao, [m['G'][i], m['qpar'][i], m['qperp'][i]])
        out[i] = sum(c * B for c, B in zip(ce, E)) + sum(c * B for c, B in zip(co, O))
    return out


# ---------------- operator calibration (0D drive runs on this grid, as test_spitzer0d) ----------------
def calibrate(g, T0, n0=1e10, lnL=20.0, dt_tau=0.5, ntau=400):
    """Normalised linear response of this grid's collision operator (kernel, implicit, ions at rest):
    drive  S = -v xi f0 [a + (x^2 - 3/2) g],  a = d ln n + eE/T,  g = d ln T
    Gamma = (n T tau/m) [Ga a + Gg g],   Q = (n T^2 tau/m) [Qa a + Qg g]."""
    Te = T0 * KEV
    tau = 3 * np.sqrt(ME) * Te**1.5 / (4 * np.sqrt(2 * np.pi) * n0 * QE**4 * lnL)
    lam = np.sqrt(Te / ME) * tau
    col = Collisions(g, lnL=lnL)
    f0 = g.maxwellian_content(n0, T0)[None]
    vxi = (g.v[:, None] * g.xi1[None, :])[None]
    x2 = (g.eps / T0)[None, :, None]
    ni = np.array([n0])
    d = 1e-3 / lam
    out = {}
    for name, S in (('g', -vxi * f0 * (x2 - 1.5) * d), ('a', -vxi * f0 * d)):
        F = f0.copy()
        dt = dt_tau * tau
        for _ in range(int(ntau / dt_tau)):
            F = F + dt * S
            F, T = col.step_implicit_b(F, dt, ni=ni)
        Gam = np.einsum('ikj,kj->', F, vxi[0])
        Q = np.einsum('ikj,kj,k->', F, vxi[0], g.eps) * KEV
        out[name] = (Gam / d / (n0 * Te * tau / ME), Q / d / (n0 * Te**2 * tau / ME))
    (Gg, Qg), (Ga, Qa) = out['g'], out['a']
    M = np.array([[Ga, Gg], [Qa, Qg]])
    Mi = np.linalg.inv(M)
    # R/n = eE + dP/n = T (a + g):   q-form  R/n = (m/(n tau)) [ cG Gamma + cQ Q/T ]
    cG, cQ = Mi[0, 0] + Mi[1, 0], Mi[0, 1] + Mi[1, 1]
    beta = Gg / Ga - 1.0
    return dict(Ga=Ga, Gg=Gg, Qa=Qa, Qg=Qg, cG=cG, cQ=cQ, sigma=-Ga, beta=beta,
                kappa=-(Qg - Gg / Ga * Qa), lnL=lnL)


def tau_e(n, T_erg, lnL):
    return 3 * np.sqrt(ME) * T_erg**1.5 / (4 * np.sqrt(2 * np.pi) * n * QE**4 * lnL)


def ohm_U(g, F, ds, cal, mask=None):
    """Tier-1 Ohm's law face steps U (keV) at interior faces, from the cells' moments (thermal part if mask)."""
    Fm = F if mask is None else np.where(mask[None, :, None], F, 0.0)
    m = moments(g, Fm)
    R = m['Pt'] / m['Pp']
    Ppar = m['W'] / (0.5 + R)                                       # tier-1 P∥
    n, T = m['n'], (Ppar + 2 * R * Ppar) / 3 / m['n']               # scalar T (erg)
    av = lambda x: 0.5 * (x[:-1] + x[1:])
    nf, Tf, Gf, Qf = av(n), av(T), av(m['G']), av(m['Q'])
    tf = tau_e(nf, Tf, cal['lnL'])
    dP = np.diff(Ppar)
    Rq = ME / tf * (cal['cG'] * Gf + cal['cQ'] * Qf / Tf)          # erg/cm^4 ... R∥ (force density) = n * (R/n)
    Rq = Rq                                                         # already per electron x n? -> see below
    # R/n = (m/(n tau)) [cG Γ + cQ Q/T]  =>  R = (m/tau) [cG Γ + cQ Q/T]
    U_q = (dP - Rq * ds) / nf / KEV
    # ∇T form: R/n = T [Γ̂/Ga + g (1 - Gg/Ga)],  Γ̂ = Γ/(n T tau/m), g = d ln T / ds
    gT = np.diff(np.log(T)) / ds
    RnT = Tf * (Gf / (nf * Tf * tf / ME) / cal['Ga'] + gT * (1 - cal['Gg'] / cal['Ga']))
    U_T = (dP / nf - RnT * ds) / KEV
    return U_q, U_T, dict(dP=dP / nf / KEV, Rq=-Rq * ds / nf / KEV, RT=-RnT * ds / KEV)


# ---------------- the face solve ----------------
def face_solve(cp, rec, F):
    ff = FaceField(cp, slope_U=rec['slope_U'], remap=rec['remap'], relax=rec['relax'])
    ni = rec['lean_ni']
    ff.lean = dict(col=cp.col, ni=ni) if rec["lean"] else None
    ff.utol = 0.0                                                     # full-precision root (pipeline check exact)
    if rec['ghosts'] is not None:
        ff.ghosts = rec['ghosts']
    ff._Ue_prev = None if rec['Ue_prev'] is None else np.array(rec['Ue_prev'])
    ff._R = None if rec['R'] is None else np.array(rec['R'])
    nuD = cp.col.nuD_cells(F, None, ni)
    _, U = ff.solve(F, rec['dt'], nuD, Us=rec['Us'], target=rec['target'])
    return U


def run(fn):
    rec = pickle.load(open(fn, 'rb'))
    case = 't21' if '_t21' in fn else 't19'
    g, cp, mask = setup(case)
    F = rec['F']
    ns, ds = cp.ns, cp.ds
    inner = slice(1, ns) if rec['ghosts'] is None else slice(1, ns)   # interior faces (U index)
    m = moments(g, F if mask is None else np.where(mask[None, :, None], F, 0.0))
    T = (m['Pp'] + 2 * m['Pt']) / 3 / m['n'] / KEV
    key = (case, round(float(np.median(T)), 2))
    if key not in CAL:
        CAL[key] = calibrate(g, key[1])
    cal = CAL[key]

    U0 = face_solve(cp, rec, F)
    FG = fG(g, F, mask)
    UG = face_solve(cp, rec, FG)
    alt = (np.arange(ns) % 2 == 0)[:, None, None]
    UA = face_solve(cp, rec, np.where(alt, F, FG))                 # even cells real
    UB = face_solve(cp, rec, np.where(alt, FG, F))                 # odd cells real
    Uq, UT, parts = ohm_U(g, F, ds, cal, mask)
    Ut = rec['U'][inner]
    sc = np.max(np.abs(Ut))
    r = lambda X: np.max(np.abs(X - Ut)) / sc
    # q-hat (heat-flux / free-streaming) as the 'how collisional' measure
    qs = m['Q'] - 2.5 * T * KEV * m['G']
    qhat = np.abs(qs) / (m['n'] * T * KEV * np.sqrt(2 * T * KEV / ME))
    fGmin = (FG / np.maximum(np.abs(FG).max((1, 2), keepdims=True), 1e-300)).min()
    print(f'\n== {fn.split("/")[-1]}   T {T.min():.3f}-{T.max():.3f} keV   max q̂ {qhat.max():.3f}   min f_G/max {fGmin:.1e}')
    print(f'   calibration (this grid, T={key[1]} keV): σ {cal["sigma"]:.3f}  β {cal["beta"]:.3f}  κ {cal["kappa"]:.3f}  '
          f'cΓ {cal["cG"]:.3f}  cQ {cal["cQ"]:.3f}')
    print(f'   max|U| {sc:.3e} keV   (pressure part {np.max(np.abs(parts["dP"])):.2e}, friction+thermal q-form {np.max(np.abs(parts["Rq"])):.2e})')
    print(f'   pipeline: re-solve with real f vs run      {r(U0[inner]):.1e}')
    print(f'   kinetic, all cells f_G   vs U_true          {r(UG[inner]):.2e}')
    print(f'   kinetic, interface faces vs U_true          {max(r(UA[inner]), r(UB[inner])):.2e}')
    print(f'   Ohm q-form               vs U_true          {r(Uq):.2e}')
    print(f'   Ohm ∇T-form              vs U_true          {r(UT):.2e}')
    jumpA = np.max(np.abs(UA[inner] - Uq)) / sc
    jumpB = np.max(np.abs(UB[inner] - Uq)) / sc
    print(f'   JUMP interface(kinetic) - Ohm(q-form)       {max(jumpA, jumpB):.2e}   (all-f_G kinetic - Ohm {np.max(np.abs(UG[inner] - Uq)) / sc:.2e})')
    res = dict(s=(np.arange(1, ns) * ds), Ut=Ut, UG=UG[inner], UA=UA[inner], UB=UB[inner], Uq=Uq, UT=UT,
               qhat=qhat, T=T, **{k: v for k, v in parts.items()})
    np.savez(fn.replace('.pkl', '_check.npz'), **res)
    return res


CAL = {}
files = sorted(glob.glob(f'{capdir}/cap_*.pkl'))
if only:
    files = [f for f in files if any(o in f for o in only)]
for fn in files:
    run(fn)
