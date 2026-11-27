"""
1D anisotropic (CGL-type) MHD shock test: how does the downstream P_perp/P_par split
depend on the evolved anisotropy variable and on resolution?

All methods conserve mass, momentum, B and TOTAL energy identically (flux form).
They differ only in the extra, non-conservative anisotropy variable A:

  'ppar'  : A = P_par               dA/dt-form source  -2 P_par S          (SWMF/BATS-R-US style)
  'delta' : A = P_par - P_perp      source            -2 P_par S + P_perp (D - S)
  'chi'   : A = rho * chi,  chi = ln(P_perp rho^2 / (P_par B^3))   source 0 (passive in CGL)

D = du_x/dx, S = b b : grad u.  No heat flux, no collisions, no instability limiters
(raw shock behaviour).  Units: magnetic pressure = B^2/2.

Setup: uniform plasma flowing into a reflecting wall at x = 0 (u_x = -U), which
launches a fast shock (and a slower wave) moving to +x.  B = B0 (cos th, sin th).
"""
import sys
import numpy as np

NG = 2


def to_prim(U, method, Bx):
    rho, mx, my, By, E, A = U
    ux, uy = mx / rho, my / rho
    B2 = Bx**2 + By**2
    W = E - 0.5 * rho * (ux**2 + uy**2) - 0.5 * B2          # thermal = Ppar/2 + Pperp
    if method == 'ppar':
        Ppar = A
        Pperp = W - 0.5 * Ppar
    elif method == 'delta':
        Pperp = (2 * W - A) / 3.0
        Ppar = (2 * W + 2 * A) / 3.0
    else:  # chi
        R = np.exp(A / rho) * np.sqrt(B2)**3 / rho**2      # Pperp/Ppar
        Ppar = W / (0.5 + R)
        Pperp = R * Ppar
    return rho, ux, uy, By, Ppar, Pperp


def to_cons(rho, ux, uy, By, Ppar, Pperp, method, Bx):
    B2 = Bx**2 + By**2
    E = 0.5 * rho * (ux**2 + uy**2) + 0.5 * Ppar + Pperp + 0.5 * B2
    if method == 'ppar':
        A = Ppar
    elif method == 'delta':
        A = Ppar - Pperp
    else:
        A = rho * np.log(Pperp * rho**2 / (Ppar * np.sqrt(B2)**3))
    return np.array([rho, rho * ux, rho * uy, By, E, A])


def flux(rho, ux, uy, By, Ppar, Pperp, A, E, Bx):
    B2 = Bx**2 + By**2
    Bm = np.sqrt(B2)
    bx, by = Bx / Bm, By / Bm
    dP = Ppar - Pperp
    F = np.empty((6,) + np.shape(rho))
    F[0] = rho * ux
    F[1] = rho * ux**2 + Pperp + dP * bx**2 + 0.5 * B2 - Bx**2
    F[2] = rho * ux * uy + dP * bx * by - Bx * By
    F[3] = By * ux - Bx * uy
    F[4] = (E + Pperp + 0.5 * B2) * ux + dP * bx * (bx * ux + by * uy) - Bx * (Bx * ux + By * uy)
    F[5] = A * ux
    return F


def minmod(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)


def fill_ghosts(P, inflow):
    # P: list of primitive arrays with ghost cells. left: reflecting wall, right: fixed inflow
    rho, ux, uy, By, Ppar, Pperp = P
    for g in range(NG):
        for q in (rho, uy, By, Ppar, Pperp):
            q[NG - 1 - g] = q[NG + g]
        ux[NG - 1 - g] = -ux[NG + g]
        for q, v in zip(P, inflow):
            q[-NG + g] = v


def rhs(U, method, Bx, dx, inflow):
    N = U.shape[1]
    rho, ux, uy, By, Ppar, Pperp = [np.empty(N + 2 * NG) for _ in range(6)]
    P = [rho, ux, uy, By, Ppar, Pperp]
    pr = to_prim(U, method, Bx)
    for q, v in zip(P, pr):
        q[NG:-NG] = v
    fill_ghosts(P, inflow)

    # MUSCL (minmod) on primitives
    Lf, Rf = [], []
    for q in P:
        s = minmod(q[1:-1] - q[:-2], q[2:] - q[1:-1])      # slopes on cells 1..N+2NG-2
        qc = q[1:-1]
        Lf.append((qc + 0.5 * s)[:-1])                    # left state at face i+1/2
        Rf.append((qc - 0.5 * s)[1:])                     # right state at face i+1/2
    # faces between cells NG-1..N+NG  -> take N+1 faces around interior
    sl = slice(NG - 2, NG - 2 + N + 1)
    WL = [x[sl] for x in Lf]
    WR = [x[sl] for x in Rf]
    for W in (WL, WR):                                    # positivity fallback
        bad = (W[0] <= 0) | (W[4] <= 0) | (W[5] <= 0)
        if np.any(bad):
            raise RuntimeError('negative reconstructed state')

    def state(W):
        r, u, v, b, pp, pt = W
        Uc = to_cons(r, u, v, b, pp, pt, method, Bx)
        F = flux(r, u, v, b, pp, pt, Uc[5], Uc[4], Bx)
        c = np.sqrt((Bx**2 + b**2 + 3.0 * (pp + pt)) / r)  # safe fast-speed bound
        return Uc, F, u, c

    UL, FL, uL, cL = state(WL)
    UR, FR, uR, cR = state(WR)
    SL = np.minimum(uL - cL, uR - cR)
    SR = np.maximum(uL + cL, uR + cR)
    Fh = np.where(SL >= 0, FL,
         np.where(SR <= 0, FR,
                  (SR * FL - SL * FR + SL * SR * (UR - UL)) / (SR - SL)))
    dU = -(Fh[:, 1:] - Fh[:, :-1]) / dx

    # anisotropy source (cell-centred velocity gradients)
    dux = (ux[NG + 1:N + NG + 1] - ux[NG - 1:N + NG - 1]) / (2 * dx)
    duy = (uy[NG + 1:N + NG + 1] - uy[NG - 1:N + NG - 1]) / (2 * dx)
    r, u, v, b, pp, pt = pr
    Bm = np.sqrt(Bx**2 + b**2)
    bx, by = Bx / Bm, b / Bm
    Dd = dux
    S = bx * (bx * dux + by * duy)
    if method == 'ppar':
        dU[5] += -2 * pp * S
    elif method == 'delta':
        dU[5] += -2 * pp * S + pt * (Dd - S)
    amax = np.max(np.maximum(abs(uL) + cL, abs(uR) + cR))
    return dU, amax


def run(method, N, theta_deg, U0=3.0, rho0=1.0, p0=1.0, B0=1.0, tend=0.25, cfl=0.4, limiter=False):
    th = np.radians(theta_deg)
    Bx, By0 = B0 * np.cos(th), B0 * np.sin(th)
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    one = np.ones(N)
    U = to_cons(rho0 * one, -U0 * one, 0 * one, By0 * one, p0 * one, p0 * one, method, Bx)
    inflow = (rho0, -U0, 0.0, By0, p0, p0)
    t = 0.0
    while t < tend:
        _, amax = rhs(U, method, Bx, dx, inflow)
        dt = min(cfl * dx / amax, tend - t)
        k1, _ = rhs(U, method, Bx, dx, inflow)
        U1 = U + dt * k1
        if limiter:
            U1 = limit(U1, method, Bx)
        k2, _ = rhs(U1, method, Bx, dx, inflow)
        U = 0.5 * (U + U1 + dt * k2)
        if limiter:
            U = limit(U, method, Bx)
        t += dt
    return x, to_prim(U, method, Bx)


def limit(U, method, Bx):
    """Energy-neutral firehose/mirror limiter: relax (Ppar, Pperp) to the marginal threshold
    with W = Ppar/2 + Pperp fixed (units: magnetic pressure B^2/2).
    firehose: Ppar - Pperp <= B^2 ;  mirror: Pperp (Pperp/Ppar - 1) <= B^2/2"""
    rho, ux, uy, By, Ppar, Pperp = to_prim(U, method, Bx)
    B2 = Bx**2 + By**2
    W = 0.5 * Ppar + Pperp
    fh = (Ppar - Pperp) > B2
    Pt_fh = (2 * W - B2) / 3.0
    Pperp = np.where(fh, Pt_fh, Pperp)
    Ppar = np.where(fh, Pt_fh + B2, Ppar)
    mi = Pperp * (Pperp / Ppar - 1) > 0.5 * B2
    a = 2 * W - B2
    Pt_mi = (a + np.sqrt(a**2 + 12 * W * B2)) / 6.0
    Pperp = np.where(mi, Pt_mi, Pperp)
    Ppar = np.where(mi, 2 * (W - Pt_mi), Ppar)
    return to_cons(rho, ux, uy, By, Ppar, Pperp, method, Bx)


def plateau_ratio(x, pr, lo, hi):
    rho, ux, uy, By, Ppar, Pperp = pr
    m = (x > lo) & (x < hi)
    return np.median(Pperp[m] / Ppar[m]), np.median(rho[m]), np.median(0.5 * Ppar[m] + Pperp[m])


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    outdir = sys.argv[1] if len(sys.argv) > 1 else '.'
    lim = len(sys.argv) > 2 and sys.argv[2] == 'limiter'
    P0 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    B0 = 1.0
    tag = ('_limited' if lim else '') + (f'_beta{2*P0/B0**2:g}' if len(sys.argv) > 3 else '')
    methods = ['ppar', 'delta', 'chi']
    Ns = [200, 400, 800, 1600]
    angles = [10, 45, 80]
    colors = {200: '#c6dbef', 400: '#6baed6', 800: '#2171b5', 1600: '#08306b'}
    fig, axes = plt.subplots(len(angles), len(methods), figsize=(13, 10), sharex=True)
    print('theta method   N   P_perp/P_par(plateau)  rho  W')
    for i, th in enumerate(angles):
        for j, m in enumerate(methods):
            ax = axes[i, j]
            for N in Ns:
                x, pr = run(m, N, th, limiter=lim, p0=P0, B0=B0)
                ax.plot(x, pr[5] / pr[4], color=colors[N], lw=1.2, label=f'N={N}')
                # first plateau right next to the wall
                r, rho_m, W_m = plateau_ratio(x, pr, 0.03, 0.08)
                print(f'{th:5d} {m:6s} {N:5d}   {r:10.4f}            {rho_m:6.3f} {W_m:7.3f}')
            ax.set_title(f'{m},  θ_Bn = {th}°')
            if j == 0:
                ax.set_ylabel('P⊥ / P∥')
            if i == len(angles) - 1:
                ax.set_xlabel('x')
            ax.axhline(1, color='0.6', lw=0.6, ls=':')
            ax.legend(fontsize=7)
    fig.suptitle(f'Downstream anisotropy at a shock (upstream beta = {2*P0/B0**2:g}): evolved anisotropy variable vs resolution\n'
                 + ('(identical conservation laws; firehose/mirror limiters ON, no heat flux)' if lim else '(identical conservation laws; no limiters, no heat flux)'))
    fig.tight_layout()
    fig.savefig(f'{outdir}/aniso_shock_1d{tag}.png', dpi=130)
    print('saved', f'{outdir}/aniso_shock_1d{tag}.png')
