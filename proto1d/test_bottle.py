"""
Test 2: collisionless magnetic bottle.  ~100 keV electrons, isotropic, in the middle of a
loop with B(s) = B0 [1 + (R-1)(s/L)^2], absorbing ends.  Exact physics (mu conservation):
the loss-cone part leaves within ~one transit, everything else is trapped FOREVER.
Measure the numerical leakage of trapped electrons: face remap vs plain xi-advection.
"""
import sys, time
import numpy as np
from grid import MomentumGrid
from streaming import FieldLine

outdir = sys.argv[1] if len(sys.argv) > 1 else '.'
L, Rmir = 1e9, 5.0
Bfun = lambda s: 1.0 + (Rmir - 1.0) * (s / L)**2


def setup(ns, nxi):
    g = MomentumGrid(Emin_kev=50.0, Emax_kev=200.0, dlnp=0.1, nxi=nxi)
    fl = FieldLine(np.linspace(-L, L, ns + 1), Bfun, g)
    F0 = np.zeros((ns, g.nk, g.nxi))
    ksel = (g.eps > 85) & (g.eps < 115)
    isel = np.abs(fl.sc) < 0.3 * L
    F0[np.ix_(isel, ksel, np.ones(g.nxi, bool))] = 1.0
    F0 *= g.dxi[None, None, :]                       # isotropic content
    N0 = F0 * fl.V[:, None, None]
    # exact trapped content: |xi| <= sqrt(1 - B_i / B_refl), B_refl = B of the last cells
    Brefl = min(fl.Bc[0], fl.Bc[-1])
    uc = np.sqrt(np.clip(1.0 - fl.Bc / Brefl, 0.0, 1.0))           # per cell
    a, b = np.abs(g.xe[:-1]), np.abs(g.xe[1:])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    frac = np.clip((np.minimum(hi[None, :], uc[:, None]) - lo[None, :]) / (hi - lo)[None, :], 0, 1)
    Ntrap = np.sum(N0 * frac[:, None, :])
    return g, fl, N0, Ntrap


def run(method, ns, nxi, tend=4.0, order=1):
    g, fl, N, Ntrap = setup(ns, nxi)
    dlnB = np.abs(np.gradient(np.log(fl.Bc), fl.sc)).max()
    dt_xi = 0.5 * g.dxi.min() / (0.5 * g.v.max() * dlnB)
    dt = fl.max_dt(0.5) if method == 'remap' else min(fl.max_dt(0.5), dt_xi)   # remap has no xi-CFL
    t, ts, Ns = 0.0, [0.0], [N.sum()]
    nstep = int(np.ceil(tend / dt)); dt = tend / nstep
    for n in range(nstep):
        N, _ = fl.step(N, dt, method=method) if order == 1 else fl.step2(N, dt, method=method)
        if (n + 1) % max(1, nstep // 400) == 0:
            ts.append((n + 1) * dt); Ns.append(N.sum())
    return np.array(ts), np.array(Ns), Ntrap, N, g, fl


if __name__ == '__main__':
    tb = 4 * L / 1.64e10
    if sys.argv[1] == 'case':                      # python test_bottle.py case remap 100 32 outdir
        m, ns, nxi, outdir = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        order = int(sys.argv[6]) if len(sys.argv) > 6 else 1
        t0 = time.time()
        ts, Ns, Nt, N, g, fl = run(m, ns, nxi, order=order)
        m = m if order == 1 else m + '2'
        i0 = np.argmin(np.abs(fl.sc))
        np.savez(f'{outdir}/bottle_{m}_{ns}_{nxi}.npz', ts=ts, r=Ns / Nt, xc=g.xc,
                 pa=N[i0].sum(axis=0) / g.dxi, uc=np.sqrt(1 - 1 / Bfun(fl.sc[0])), wall=time.time() - t0)
        print('done', m, ns, nxi, f'{time.time() - t0:.0f}s', flush=True)
        sys.exit()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outdir = sys.argv[2]
    cases = [('remap', 100, 32), ('plain', 100, 32), ('remap', 100, 64), ('plain', 100, 64),
             ('remap', 200, 32), ('plain', 200, 32)]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    style = {'remap': '-', 'plain': '--'}
    colr = {(100, 32): '#6baed6', (100, 64): '#08306b', (200, 32): '#e6550d'}
    print(f'bounce time ~ {tb:.3f} s')
    print('method  ns  nxi   N/N_trapped at t = 0.5, 2, 4 s    leak per bounce (fit t > 1 s)   wall time')
    for m, ns, nxi in cases:
        d = np.load(f'{outdir}/bottle_{m}_{ns}_{nxi}.npz')
        ts, r = d['ts'], d['r']
        sel = ts > 1.0
        rate = -np.polyfit(ts[sel], np.log(r[sel]), 1)[0] * tb
        print(f'{m:6s} {ns:4d} {nxi:4d}   {np.interp(.5, ts, r):.4f} {np.interp(2, ts, r):.4f} {np.interp(4, ts, r):.4f}'
              f'           {rate:.2e}                  {float(d["wall"]):.0f}s')
        ax[0].plot(ts / tb, r, style[m], color=colr[(ns, nxi)], label=f'{m}, ns={ns}, nξ={nxi}')
        if (ns, nxi) == (100, 64):
            ax[1].plot(d['xc'], d['pa'] / d['pa'].max(), style[m], color='#08306b', label=f'{m} (ns=100, nξ=64)')
            uc = float(d['uc'])
    ax[0].axhline(1, color='0.5', lw=0.6, ls=':')
    ax[0].set_xlabel('time (bounce periods at 100 keV)'); ax[0].set_ylabel('N(t) / N_trapped(exact)')
    ax[0].set_title(f'magnetic bottle, mirror ratio {Rmir:g}, collisionless'); ax[0].legend(fontsize=8)
    for x in (-uc, uc):
        ax[1].axvline(x, color='r', lw=0.8, ls=':')
    ax[1].set_xlabel('ξ at loop top'); ax[1].set_ylabel('f(ξ) (normalised)')
    ax[1].set_title('loop-top pitch distribution at t = 4 s\n(red: exact loss-cone edges)')
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{outdir}/test2_bottle.png', dpi=130)
    print('saved', f'{outdir}/test2_bottle.png')
