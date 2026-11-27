"""
Figure for Test 17: where the remaining error of the face potential-step scheme lives.
Boltzmann state, U = -0.094 keV per face (32 cells), exp landing, 400 steps.
  (a) collisionless: change of the number of electrons per (cell, energy bin), summed over direction
  (b) collisionless: net direction (F+ - F-)/(F+ + F-)   (exact: 0)
  (c) worst cell vs energy, for collisionless / weak / moderate (dlnp = 0.1) and collisionless dlnp = 0.025
  (d) where the electrons are: fraction of electrons per unit ln(eps)
Usage: python plot_remap_error.py   -> out/remap_error.png
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from grid import MomentumGrid, eps_kev
from coupled import Coupled
from efield_face import FaceField

L, ns, nsteps = 1e9, 32, 400
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#d9d8d3', '#fcfcfb'
DIV = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#f0efec', '#e34948'])
SER = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']


def run(dlnp, nscale, coll):
    g = MomentumGrid(Emin_kev=0.01, Emax_kev=20.0, dlnp=dlnp, nxi=16, from_zero=True)
    cp = Coupled(ns, L, g, order=2)
    dt = 0.4 * (L / ns) / g.v.max()
    F0 = (1e9 * nscale * np.exp(-3.0 * cp.sc / L))[:, None, None] * g.maxwellian_content(1.0, 1.0)[None]
    F, U, ff = F0.copy(), None, FaceField(cp, remap='exp')
    for _ in range(nsteps):
        nuD = cp.col.nuD_cells(F) if coll else np.zeros((ns, g.nk))
        dF, U = ff.solve(F, dt, nuD, Us=U)
        F = F + dF
        if coll:
            F, _ = cp.col.step_b(F, dt)
    return g, cp, F, F0


runs = {}
for key, dlnp, sc, coll in [('collisionless', 0.1, 1.0, False), ('weak (λ/Δs = 150 at T)', 0.1, 1.0, True),
                            ('moderate (λ/Δs = 1.5)', 0.1, 100.0, True), ('collisionless, 4× finer energy bins', 0.025, 1.0, False)]:
    runs[key] = run(dlnp, sc, coll)
    print(key, 'done', flush=True)

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.titlesize': 10, 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left'})
fig = plt.figure(figsize=(11, 8.2), facecolor=SURF)
gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1.1, 0.45], hspace=0.55, wspace=0.28)

# (a), (b): collisionless maps
g, cp, F, F0 = runs['collisionless']
ee = eps_kev(g.pe); ee[0] = 0.006
se = np.linspace(0, 1, ns + 1)
dN = F.sum(2) / F0.sum(2) - 1
Fp, Fm = F[:, :, g.xi1 > 0].sum(2), F[:, :, g.xi1 < 0].sum(2)
lean = (Fp - Fm) / (Fp + Fm)
U3 = 3 * 3.0 / ns
for col, (Z, lim, title, lab) in enumerate([
        (dN, 0.3, 'a  Collisionless: change in electron number per energy bin', 'N / N₀ − 1'),
        (lean, 0.05, 'b  Collisionless: net direction (exact: 0)', '(F₊ − F₋) / (F₊ + F₋)')]):
    ax = fig.add_subplot(gs[0, col], facecolor=SURF)
    m = ax.pcolormesh(se, ee, Z.T, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), shading='flat', rasterized=True)
    ax.set_yscale('log'); ax.set_ylim(0.006, 8)
    ax.axhline(U3, color=INK, lw=1, ls='--')
    ax.text(0.98, U3 * 1.12, 'ε = 3|U|', ha='right', va='bottom', color=INK, transform=ax.get_yaxis_transform())
    ax.set_xlabel('position s / L  (density falls 20× left → right)'); ax.set_ylabel('electron energy ε [keV]')
    ax.set_title(title)
    cb = fig.colorbar(m, ax=ax, extend='both', pad=0.02); cb.set_label(lab, color=INK2); cb.outline.set_edgecolor(GRID)

# (c): worst cell vs energy
ax = fig.add_subplot(gs[1, :], facecolor=SURF)
styles = ['-', '--', ':', '-.']
for (key, (g, cp, F, F0)), c, ls in zip(runs.items(), SER, styles):
    err = np.max(abs(F.sum(2) / F0.sum(2) - 1), axis=0)
    ax.plot(g.eps, err, color=c, lw=2, ls=ls, label=key)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.006, 8); ax.set_ylim(1e-6, 3)
ax.axvline(U3, color=INK2, lw=1, ls='--')
ax.text(U3 * 0.92, 2.2, 'low energy: ε ≲ 3|U|', ha='right', va='top', color=INK2, fontsize=8)
ax.text(7.5, 2.2, 'high energy: bins ≈ T wide', ha='right', va='top', color=INK2, fontsize=8)
ax.grid(True, which='major', color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
ax.set_ylabel('worst cell |N / N₀ − 1|'); ax.set_xlabel('electron energy ε [keV]')
ax.set_title('c  Remaining error after 400 steps (~1 thermal crossing of the box), by energy')
ax.legend(loc='lower left', frameon=False, fontsize=8)

# (d): where the electrons are
ax = fig.add_subplot(gs[2, :], facecolor=SURF)
g = runs['collisionless'][0]
Nm = g.maxwellian_content(1.0, 1.0).sum(1) / np.diff(np.log(np.maximum(eps_kev(g.pe), 1e-3)))
ax.fill_between(g.eps, Nm / Nm.max(), color='#2a78d6', alpha=0.35, lw=0)
ax.plot(g.eps, Nm / Nm.max(), color='#2a78d6', lw=1.5)
ax.set_xscale('log'); ax.set_xlim(0.006, 8); ax.set_ylim(0, 1.1)
ax.axvline(U3, color=INK2, lw=1, ls='--')
f_low = g.maxwellian_content(1.0, 1.0).sum(1)[g.eps < U3].sum()
ax.text(0.007, 0.75, f'{100 * f_low:.0f}% of electrons below 3|U|', color=INK2, fontsize=8)
for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
ax.set_yticks([]); ax.set_xlabel('electron energy ε [keV]')
ax.set_title('d  Where the electrons are (Maxwellian, T = 1 keV, per unit ln ε)')

fig.savefig('out/remap_error.png', dpi=160, facecolor=SURF, bbox_inches='tight')
print('saved out/remap_error.png')
