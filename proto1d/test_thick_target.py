"""
Test 28: collisional thick target - beam electrons stopping in a stratified loop, and their HXR.

Setup. Half loop s in [0, L] (s = 0 loop top, s = L footpoint), uniform B, fixed background plasma
(n(s): corona n_c to s_tr, then exponential rise with scale H; uniform T; ions n_i = n at rest).
A power-law beam F0(E0) ~ E0^-delta (E1..E2, cm^-2 s^-1 per keV) enters at s = 0 in the most
field-aligned xi cell. Both ends reflect (a symmetric loop), so every electron stays in the target.
Test-particle form: the background content Fb (discrete Maxwellian per cell) is held fixed in space;
only G = F - Fb streams (MUSCL-MC + SSP-RK2, exact reflection at the ends); collisions act on Fb + G
(energy, pitch, momentum, as the code does). The beam is weak (linear regime: Fb not heated noticeably).

Checks (steady state):
 (1) target-integrated mean electron flux spectrum (Brown 1971; independent of pitch scattering,
     geometry and density profile, as long as all electrons stop):
        <nVF>(E) = int n v f(E) ds = Ndot(>E) / |dE/dN|,   |dE/dN| = A / (m v^2),  A = 4 pi e^4 lnL
     (the e-e cold-target loss; v relativistic; warm-target factor erf x - 4x e^-x^2/sqrt(pi) included)
 (2) thick-target HXR spectrum  I(eps) = int Q(eps, E) <nVF>(E) dE  (photons s^-1 keV^-1 per cm^2 of
     footpoint; Bethe-Heitler (non-relativistic, Z = 1) and Kramers cross sections). Kramers + cold
     non-relativistic target gives exactly I ~ eps^-(delta-1) above E1.
 (3) without pitch scattering (SCATTER=0): beam energy flux vs column depth N against the cold-target
     solution E(N)^2 = E0^2 - 2 A N / (m mu0) (relativistic: tau(E0) - tau(E) = N / mu0).

Usage: python test_thick_target.py [outdir] [tend_s]
  env: SCATTER=0|1 (default 1), LEGACY=1 (split collisions, nus shape), NS (cells, 200), NXI (16),
       DLNP (0.1), DELTA (4), TB (background T keV, 0.1)
"""
import os
import sys
import time
import numpy as np
from scipy.special import erf
from grid import MomentumGrid, QE, KEV, ME, C, MEC2_KEV, vel, eps_kev
from collisions import Collisions

outdir = sys.argv[1] if len(sys.argv) > 1 else 'out/thick'
tend = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
os.makedirs(outdir, exist_ok=True)
SCATTER = os.environ.get('SCATTER', '1') == '1'
LEGACY = os.environ.get('LEGACY') == '1'
ns = int(os.environ.get('NS', 200))
nxi = int(os.environ.get('NXI', 16))
dlnp = float(os.environ.get('DLNP', 0.1))
delta = float(os.environ.get('DELTA', 4.0))
TB = float(os.environ.get('TB', 0.1))
lnL = 20.0
E1, E2 = 20.0, 400.0
Fbeam = 1e15                                    # electrons cm^-2 s^-1 above E1 (weak: linear regime)
L, s_tr, H, n_c = 2e9, 1e9, 1e8, 1e10           # n = n_c exp((s - s_tr)/H) below s_tr: 2.2e14 at s = L

tag = f"{'sc' if SCATTER else 'nosc'}{'_legacy' if LEGACY else ''}_n{ns}_x{nxi}_p{dlnp:g}_d{delta:g}"
g = MomentumGrid(Emin_kev=1e-3, Emax_kev=600.0, dlnp=dlnp, nxi=nxi, fine=(TB, 20 * TB, 0.025))
col = Collisions(g, lnL=lnL, mshape='nus' if LEGACY else 'kernel')
se = np.linspace(0.0, L, ns + 1)
sc = 0.5 * (se[1:] + se[:-1])
ds = se[1] - se[0]
n = n_c * np.exp(np.maximum(sc - s_tr, 0.0) / H)
ni = n.copy()
Ncol = np.cumsum(n * ds) - 0.5 * n * ds          # column depth at cell centres (cm^-2)
Fb = n[:, None, None] * g.maxwellian_content(1.0, TB)[None]
K, J = g.nk, g.nxi
v = g.v
xi = g.xi1
pos = xi > 0
mir = np.arange(J)[::-1]
dt = 0.4 * ds / v.max()

# injected flux per bin (cm^-2 s^-1), most field-aligned xi cell: Ndot_k ~ int_bin E^-delta dE
Ee = eps_kev(g.pe)
lo_, hi_ = np.clip(Ee[:-1], E1, E2), np.clip(Ee[1:], E1, E2)
wk = np.where(hi_ > lo_, (lo_**(1 - delta) - hi_**(1 - delta)) / (delta - 1), 0.0)
Ndot = Fbeam * wk / wk.sum()
A_ = Fbeam * (delta - 1) / (E1**(1 - delta) - E2**(1 - delta))      # F0(E0) = A_ E0^-delta per keV
mu0 = xi[-1]


def mc(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(np.minimum(2 * abs(a), 2 * abs(b)), 0.5 * abs(a + b)), 0.0)


def rhs(G):
    """dG/dt from streaming: MUSCL-MC faces, exact reflection at both ends, beam at s = 0."""
    ext = np.concatenate([G[1::-1][:, :, mir], G, G[:-3:-1][:, :, mir]])   # mirrored ghosts (2 each side)
    d = np.diff(ext, axis=0)
    sl = mc(d[:-1], d[1:])[1:-1]                                         # slopes of the ns real cells
    fp = v[None, :, None] * xi[None, None, :] * (G + 0.5 * sl)           # + movers: right-face value
    fm = v[None, :, None] * xi[None, None, :] * (G - 0.5 * sl)           # - movers: left-face value
    flux = np.zeros((ns + 1, K, J))
    flux[1:-1] = np.where(pos, fp[:-1], fm[1:])
    flux[0] = np.where(pos, -fm[0][:, mir], fm[0])                      # wall at s = 0: what leaves comes back
    flux[0][:, -1] += Ndot                                              # beam in, field-aligned cell
    flux[-1] = np.where(pos, fp[-1], -fp[-1][:, mir])                    # wall at s = L
    return -(flux[1:] - flux[:-1]) / ds


def collide(G):
    F = Fb + G
    if LEGACY or not SCATTER:
        F, T = col.energy_step_b(F, dt)
        if SCATTER:
            F = col.pitch_step_b(F, dt, T, ni=ni)
    else:
        F, T = col.step_implicit_b(F, dt, ni=ni)
    return F - Fb


def mean_flux(G):
    """<nVF>_k = sum_i ds n_i v_k N_ik / dE_k  (cm^-4 s^-1 keV^-1)"""
    Nk = G.sum(2)
    return np.einsum('i,ik->k', n * ds, Nk) * v / np.diff(Ee)


# ---- analytic references ----
A = 4 * np.pi * QE**4 * lnL


def dEdN(E):
    """|dE/dN| (keV cm^2) of the e-e cold-target loss with the warm-target factor of the background."""
    ph = np.sqrt((E / MEC2_KEV + 1)**2 - 1)
    vv = vel(ph)
    x = np.sqrt(ME * vv**2 / (2 * TB * KEV))
    return A / (ME * vv**2) * (erf(x) - 4 * x / np.sqrt(np.pi) * np.exp(-x * x)) / KEV**2 * KEV   # erg cm^2 -> keV cm^2


def Ngt(E):
    """injected flux above E (continuous power law), cm^-2 s^-1"""
    E = np.clip(E, E1, E2)
    return A_ * (E**(1 - delta) - E2**(1 - delta)) / (delta - 1)


def nvf_exact(E):
    return Ngt(E) / dEdN(E)


ALPHA, RE = 1 / 137.036, 2.8179403e-13


def Q_bh(eps, E):
    """non-relativistic Bethe-Heitler (Koch & Motz 3BN), cm^2 keV^-1, Z = 1"""
    r = np.clip(1 - eps / E, 0, None)
    sq = np.sqrt(r)
    return np.where(E > eps, 8 / 3 * ALPHA * RE**2 * MEC2_KEV / (eps * E) * np.log((1 + sq) / np.maximum(1 - sq, 1e-300)), 0.0)


def Q_kr(eps, E):
    return np.where(E > eps, 8 / 3 * ALPHA * RE**2 * MEC2_KEV / (eps * E), 0.0)


xq, wq = np.polynomial.legendre.leggauss(8)
Eq = 0.5 * np.diff(Ee)[:, None] * xq[None] + 0.5 * (Ee[1:] + Ee[:-1])[:, None]   # (K, 8) inside each bin
wqE = 0.5 * np.diff(Ee)[:, None] * wq[None]
epsv = np.geomspace(10.0, 300.0, 40)


def photons(nvf_bins, Q):
    """I(eps) = sum_k <nVF>_k int_bin Q dE  (flat per keV inside a bin), times n_i/n_e = 1"""
    return np.array([np.sum(nvf_bins * np.sum(Q(e, Eq) * wqE, 1)) for e in epsv])


def photons_exact(Q):
    Ef = np.geomspace(1.0, E2, 20000)
    f = nvf_exact(Ef)
    return np.array([np.trapezoid(Q(e, Ef) * f, Ef) for e in epsv])


nvf_bin_exact = np.array([np.sum(nvf_exact(Eq[k]) * wqE[k]) for k in range(K)]) / np.diff(Ee)


def cold_target_eflux(Ecut=2.0):
    """no scattering: energy and number flux (E > Ecut) vs column at cell centres, from the injected bins"""
    Ef = np.geomspace(1e-3, 1e3, 4000)
    phf = np.sqrt((Ef / MEC2_KEV + 1)**2 - 1)
    tau = np.concatenate([[0], np.cumsum(np.diff(Ef) * 0.5 * (1 / dEdN(Ef[1:]) + 1 / dEdN(Ef[:-1])))])  # int dE/|dE/dN|
    tau0 = np.interp(g.eps, Ef, tau)
    QE_ = np.zeros(ns); QN = np.zeros(ns)
    for k in np.nonzero(Ndot)[0]:
        tN = tau0[k] - Ncol / mu0
        E = np.interp(tN, tau, Ef, left=0.0)
        ok = E > Ecut
        QE_ += np.where(ok, Ndot[k] * E, 0.0)
        QN += np.where(ok, Ndot[k], 0.0)
    return QE_, QN


# ---- run ----
print(f'Test 28 thick target [{tag}]: grid {K} x {J}, {ns} cells, ds = {ds:.1e} cm, dt = {dt:.2e} s, '
      f'n {n.min():.1e}-{n.max():.1e}, column {Ncol[-1]:.2e} cm^-2, T = {TB} keV, delta = {delta}, '
      f'{"scattering" if SCATTER else "no scattering"}, {"legacy split" if LEGACY else "implicit kernel"}', flush=True)
print(f'  stopping column of E2 = {E2:.0f} keV (mu0 = {mu0:.3f}): '
      f'{np.trapezoid(1 / dEdN(np.linspace(1, E2, 4000)), np.linspace(1, E2, 4000)) * mu0:.2e} cm^-2', flush=True)
G = np.zeros((ns, K, J))
t, it, t0 = 0.0, 0, time.time()
nst = int(round(tend / dt))
inj = 0.0
hist = []
sel = (g.eps > 1.2 * E1) & (g.eps < 0.8 * E2)
for it in range(1, nst + 1):
    G1 = G + dt * rhs(G)
    G2 = G1 + dt * rhs(G1)
    G = 0.5 * (G + G2)
    G = collide(G)
    inj += dt * Ndot.sum()
    if it % max(1, nst // 10) == 0 or it == nst:
        t = it * dt
        r = mean_flux(G)[sel] / nvf_bin_exact[sel]
        num = (G.sum((1, 2)) * ds).sum() / inj - 1
        hist.append((t, np.median(r)))
        print(f'  t = {t:.3f} s  <nVF> / Brown (bins {1.2 * E1:.0f}-{0.8 * E2:.0f} keV): median {np.median(r):.4f}, '
              f'range {r.min():.4f}-{r.max():.4f};  electrons in target / injected - 1 = {num:.1e};  '
              f'min F / n {np.min((Fb + G) / n[:, None, None]):.1e}   [{time.time() - t0:.0f} s]', flush=True)

nvf = mean_flux(G)
I_bh, I_kr = photons(nvf, Q_bh), photons(nvf, Q_kr)
I_bh_b, I_kr_b = photons(nvf_bin_exact, Q_bh), photons(nvf_bin_exact, Q_kr)
I_bh_x, I_kr_x = photons_exact(Q_bh), photons_exact(Q_kr)
m = (epsv >= 25) & (epsv <= 150)
gam = lambda I: -np.polyfit(np.log(epsv[m]), np.log(I[m]), 1)[0]
print(f'\nHXR (25-150 keV): code / Brown, Bethe-Heitler: median {np.median((I_bh / I_bh_x)[m]):.4f} '
      f'(range {(I_bh / I_bh_x)[m].min():.4f}-{(I_bh / I_bh_x)[m].max():.4f});  vs Brown on the same bins: '
      f'{np.median((I_bh / I_bh_b)[m]):.4f}')
print(f'  photon index gamma: code {gam(I_bh):.3f}, Brown {gam(I_bh_x):.3f} (Bethe-Heitler);  '
      f'Kramers: code {gam(I_kr):.3f}, Brown {gam(I_kr_x):.3f}, delta - 1 = {delta - 1:.3f}')
vxe = v[:, None] * xi[None, :]
Ecut = 2.0
hiE = g.eps > Ecut
EF = np.einsum('ikj,kj,k->i', G[:, hiE], vxe[hiE], g.eps[hiE])           # keV cm^-2 s^-1
NF = np.einsum('ikj,kj->i', G[:, hiE], vxe[hiE])
EF_a, NF_a = cold_target_eflux(Ecut)
E_in = (Ndot * g.eps).sum()
half_code = np.interp(0.5, (EF / E_in)[::-1], Ncol[::-1])
half_a = np.interp(0.5, (EF_a / E_in)[::-1], Ncol[::-1])
print(f'  energy flux > {Ecut} keV falls to half the injected at N = {half_code:.3e} cm^-2 (cold target, no scattering: {half_a:.3e})')
print(f'RESULT {tag}: <nVF>/Brown median {np.median((nvf / nvf_bin_exact)[sel]):.4f}; HXR(BH) / Brown {np.median((I_bh / I_bh_x)[m]):.4f}; '
      f'gamma {gam(I_bh):.3f} vs {gam(I_bh_x):.3f}; N_half {half_code:.3e} vs {half_a:.3e}')
np.savez(f'{outdir}/thick_{tag}.npz', eps=g.eps, Ee=Ee, nvf=nvf, nvf_bin_exact=nvf_bin_exact, epsv=epsv,
         I_bh=I_bh, I_kr=I_kr, I_bh_x=I_bh_x, I_kr_x=I_kr_x, I_bh_b=I_bh_b, Ncol=Ncol, n=n, sc=sc, EF=EF, NF=NF,
         EF_a=EF_a, NF_a=NF_a, E_in=E_in, Ninj=Ndot.sum(), hist=np.array(hist), delta=delta)
