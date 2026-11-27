"""
Test 10: two-temperature (fluid-electron) shock — how the ion/electron split of shock heating
is decided, and whether an SWMF-style W split makes it scheme-independent.

Dimensionless gas dynamics, gamma = 5/3 for both species, no heat flux, no e-i exchange.
State per cell: rho, m, Et (= 1/2 rho u^2 + eps_i + W_e), W_e, and two auxiliary
pure-advection entropies rho*sig_s, sig_s = ln(p_s / rho^gamma) (measurement only).
Scheme = the coupled code's second-order structure: MUSCL Rusanov for the ion/total part,
W_e and sig advected with the mass flux (MUSCL face values of the specific quantities),
paired electron-pressure exchange (force from P_e, D from time-centred u*, product-rule
energy flux), SSP-RK2 (Heun).  eps_i by subtraction.

Split modes (applied after each step):
  none : electrons keep what the paired compression gives (ions get the rest)
  W    : SWMF-style:  Q = (eps_i - eps_i,ad) + (W_e - W_e,ad);  W_e <- W_e,ad + W*Q;
         then both entropies are reset to the new state.
Setup: uniform flow u = -U into a wall at x = 0 -> reflected shock with u2 = 0 behind it.
Analytic downstream: Rankine-Hugoniot for the total gas; electrons e_e1 r^gamma + W*Q.
Usage: python shock2t.py   (runs the sweep, prints the table)
"""
import numpy as np

GAM = 5.0 / 3.0


def limiter(name):
    def mc(a, b):
        return np.where(a * b > 0, np.sign(a) * np.minimum(np.minimum(2 * abs(a), 2 * abs(b)), 0.5 * abs(a + b)), 0.0)
    def minmod(a, b):
        return np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)
    return {'mc': mc, 'minmod': minmod, 'first': lambda a, b: 0.0 * a}[name]


class TwoTemp:
    def __init__(self, ns, L=1.0, lim='mc'):
        self.ns, self.ds = ns, L / ns
        self.x = (np.arange(ns) + 0.5) * self.ds
        self.lim = limiter(lim)

    def faces(self, Q, odd=False):
        """MUSCL left/right states at faces 0..ns with reflecting-wall mirror states."""
        s = -1.0 if odd else 1.0
        G = np.concatenate([[s * Q[0]], Q, [s * Q[-1]]])
        sl = self.lim(G[1:-1] - G[:-2], G[2:] - G[1:-1])
        QR, QL = Q + 0.5 * sl, Q - 0.5 * sl
        l = np.concatenate([[s * QL[0]], QR])
        r = np.concatenate([QL, [s * QR[-1]]])
        return l, r

    def stage(self, U, dt):
        rho, m, Et, We, Si, Se = U
        ds = self.ds
        u = m / rho
        pe = (GAM - 1) * We
        pi = (GAM - 1) * (Et - 0.5 * rho * u**2 - We)
        Rl, Rr = self.faces(rho); Ul, Ur = self.faces(u, True); Pl, Pr = self.faces(pi)
        wl, wr = self.faces(We / rho); al, ar = self.faces(Si / rho); bl, br = self.faces(Se / rho)
        cs = np.sqrt(GAM * (pi + pe) / rho)
        c = np.concatenate([[cs[0]], cs, [cs[-1]]]); uu = np.concatenate([[-u[0]], u, [-u[-1]]])
        a = np.maximum(np.abs(uu[:-1]) + c[:-1], np.abs(uu[1:]) + c[1:])
        ml, mr = Rl * Ul, Rr * Ur
        el, er = 0.5 * Rl * Ul**2 + Pl / (GAM - 1), 0.5 * Rr * Ur**2 + Pr / (GAM - 1)
        rus = lambda fl, fr, ql, qr: 0.5 * (fl + fr) - 0.5 * a * (qr - ql)
        Fr = rus(ml, mr, Rl, Rr)
        Fm = rus(ml * Ul + Pl, mr * Ur + Pr, ml, mr)
        Fe = rus((el + Pl) * Ul, (er + Pr) * Ur, el, er)
        Fr[[0, -1]] = 0.0; Fe[[0, -1]] = 0.0
        up = lambda l, r: np.where(Fr > 0, l, r)
        Fw, Fa, Fb = Fr * up(wl, wr), Fr * up(al, ar), Fr * up(bl, br)   # carried with the mass flux
        d = lambda F: dt / ds * np.diff(F)
        rho_n = rho - d(Fr); m_rest = m - d(Fm)
        We_n = We - d(Fw); Et_n = Et - d(Fe) - d(Fw)                       # electron energy moves in Et too
        Si_n = Si - d(Fa); Se_n = Se - d(Fb)
        # paired exchange (tier-1 form: P~ = P_e of the transported state)
        Pt = (GAM - 1) * We_n
        Pf = np.concatenate([[Pt[0]], 0.5 * (Pt[:-1] + Pt[1:]), [Pt[-1]]])
        m_n = m_rest - d(Pf)
        us = 0.5 * (m_rest + m_n) / rho_n
        w = np.concatenate([[0.0], 0.5 * (us[:-1] + us[1:]), [0.0]])
        D = np.diff(w) / ds
        G = np.concatenate([[0.0], 0.5 * (Pt[:-1] * us[1:] + Pt[1:] * us[:-1]), [0.0]])
        We_n = We_n - dt * Pt * D
        Et_n = Et_n - d(G)
        return [rho_n, m_n, Et_n, We_n, Si_n, Se_n], a.max()

    def step(self, U, dt, mode='none', W=0.0):
        U1, amax = self.stage(U, dt)
        U2, _ = self.stage(U1, dt)
        U = [0.5 * (p + q) for p, q in zip(U, U2)]
        if mode == 'W':
            rho, m, Et, We, Si, Se = U
            ei = Et - 0.5 * m**2 / rho - We
            ei_ad = rho**GAM * np.exp(Si / rho) / (GAM - 1)
            ee_ad = rho**GAM * np.exp(Se / rho) / (GAM - 1)
            Q = (ei - ei_ad) + (We - ee_ad)
            We = np.where(Q > 0, ee_ad + W * Q, We)
            ei = Et - 0.5 * m**2 / rho - We
            Si = rho * np.log((GAM - 1) * ei / rho**GAM)
            Se = rho * np.log((GAM - 1) * We / rho**GAM)
            U = [rho, m, Et, We, Si, Se]
        return U, amax


def analytic(rho1, p_i1, p_e1, Uin, W):
    """Reflected shock off a wall: downstream at rest. Returns r, T_e2/T_i2, shock speed."""
    p1 = p_i1 + p_e1
    c1 = np.sqrt(GAM * p1 / rho1)
    lo, hi = 1.0 + 1e-12, 100.0
    for _ in range(200):                                   # bisection on Mach number
        M = 0.5 * (lo + hi)
        r = (GAM + 1) * M**2 / ((GAM - 1) * M**2 + 2)
        f = M * c1 - Uin * r / (r - 1)                     # w1 = U r/(r-1)
        lo, hi = (M, hi) if f < 0 else (lo, M)
    p2 = p1 * (2 * GAM * M**2 - (GAM - 1)) / (GAM + 1)
    e2 = p2 / (GAM - 1)
    ei_ad, ee_ad = p_i1 / (GAM - 1) * r**GAM, p_e1 / (GAM - 1) * r**GAM
    Q = e2 - ei_ad - ee_ad
    ee = ee_ad + W * Q
    return dict(M=M, r=r, Vs=Uin / (r - 1), TeTi=ee / (e2 - ee), Wnone=None, Q=Q, e2=e2, ee_ad=ee_ad)


def run(ns, lim, mode, W, Uin=2.0, tend=0.2, cfl=0.4):
    s = TwoTemp(ns, lim=lim)
    rho = np.ones(ns); pi0 = pe0 = 0.5
    m = -Uin * rho
    We = np.full(ns, pe0 / (GAM - 1))
    Et = 0.5 * m**2 / rho + pi0 / (GAM - 1) + We
    Si = rho * np.log(pi0 / rho**GAM); Se = rho * np.log(pe0 / rho**GAM)
    U = [rho, m, Et, We, Si, Se]
    E0 = Et.sum()
    t, amax = 0.0, Uin + np.sqrt(GAM)
    while t < tend - 1e-14:
        dt = min(cfl * s.ds / amax, tend - t)
        U, amax = s.step(U, dt, mode, W)
        t += dt
    rho, m, Et, We, Si, Se = U
    ei = Et - 0.5 * m**2 / rho - We
    an = analytic(1.0, pi0, pe0, Uin, W)
    xs = an['Vs'] * tend
    plat = (s.x > 0.2 * xs) & (s.x < 0.7 * xs)
    # effective electron share of the non-adiabatic heat (downstream plateau)
    ee_ad = pe0 / (GAM - 1) * (rho / 1.0)**GAM
    ei_ad = pi0 / (GAM - 1) * (rho / 1.0)**GAM
    Qe, Qi = We - ee_ad, ei - ei_ad
    return dict(TeTi=np.mean(We[plat] / ei[plat]), Weff=np.mean(Qe[plat] / (Qe[plat] + Qi[plat])),
                r=np.mean(rho[plat]), an=an, Eerr=(Et.sum() - E0) / E0,
                wall=(We[0] / ei[0]))


if __name__ == '__main__':
    an0 = analytic(1.0, 0.5, 0.5, 2.0, 0.0)
    print(f"reflected shock: Mach {an0['M']:.3f}, compression r = {an0['r']:.4f}, shock speed {an0['Vs']:.4f}")
    print(f"non-adiabatic heat Q / downstream thermal energy = {an0['Q']/an0['e2']:.3f}")
    print(f"{'mode':>8} {'W':>5} {'limiter':>7} {'ns':>5} {'Te/Ti plateau':>14} {'analytic':>9} {'W_eff':>8} {'r':>7} {'Te/Ti wall':>10} {'energy err':>10}")
    for mode, W in [('none', 0.0), ('W', 0.0), ('W', 0.1), ('W', 0.25)]:
        for lim in ['first', 'minmod', 'mc']:
            for ns in [100, 200, 400, 800]:
                R = run(ns, lim, mode, W)
                anv = R['an']['TeTi'] if mode == 'W' else float('nan')
                print(f"{mode:>8} {W:5.2f} {lim:>7} {ns:5d} {R['TeTi']:14.5f} {anv:9.5f} {R['Weff']:8.4f} {R['r']:7.4f} {R['wall']:10.4f} {R['Eerr']:10.1e}", flush=True)
