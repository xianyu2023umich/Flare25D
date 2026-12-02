"""
Figure for Test 28: collisional thick target (out/thick/thick_*.npz from test_thick_target.py).
  (a) thick-target HXR spectrum (Bethe-Heitler), code vs Brown 1971, delta = 4
  (b) code / Brown: HXR I(eps) and the target-integrated electron spectrum <nVF>(E), vs bin width and delta
  (c) beam energy flux (E > 2 keV) vs column depth: no scattering vs the cold-target solution; with scattering
  -> out/thick_target.png
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#d9d8d3', '#fcfcfb'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
ld = lambda t: np.load(f'out/thick/thick_{t}.npz')
S1, S4 = ld('sc_n100_x16_p0.1_d4'), ld('sc_n100_x16_p0.025_d4')
N1, N4 = ld('nosc_n100_x16_p0.1_d4'), ld('nosc_n100_x16_p0.025_d4')
S1d6 = ld('sc_n100_x16_p0.1_d6')

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.titlesize': 10, 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left'})
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), facecolor=SURF)


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(True, which='major', color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)


ax = axs[0]; style(ax)
e = S1['epsv']
ax.loglog(e, S1['I_bh_x'], '-', color=INK2, lw=1.2, label='Brown 1971 (analytic)')
ax.loglog(e, S1['I_bh'], 'o', color=BLUE, ms=3.5, mec=SURF, mew=0.6, label='code, Δln p = 0.1')
ax.loglog(e, S4['I_bh'], 'o', color=ORANGE, ms=3.5, mec=SURF, mew=0.6, label='code, Δln p = 0.025')
ax.set_xlabel('photon energy ε (keV)'); ax.set_ylabel('I(ε)  (photons s⁻¹ keV⁻¹ per cm² footpoint)')
ax.set_title('a  Thick-target HXR, δ = 4')
ax.legend(frameon=False, fontsize=8, loc='lower left')

ax = axs[1]; style(ax)
ax.axhline(1.0, color=INK2, lw=1, ls='--')
sel = lambda d: (d['eps'] > 24) & (d['eps'] < 200)
for d, c, lab in [(S1, BLUE, 'Δln p = 0.1, δ = 4'), (S4, ORANGE, 'Δln p = 0.025, δ = 4'), (S1d6, GREEN, 'Δln p = 0.1, δ = 6')]:
    ke = d['epsv'] <= 200
    ax.semilogx(d['epsv'][ke], (d['I_bh'] / d['I_bh_x'])[ke], '-', color=c, lw=2, label=lab)
    s = sel(d)
    ax.semilogx(d['eps'][s], (d['nvf'] / d['nvf_bin_exact'])[s], 'o', color=c, ms=3, alpha=0.6, mec=SURF, mew=0.5)
ax.text(0.03, 0.80, 'lines: HXR I(ε); dots: electrons ⟨nVF⟩(E)\n(beam injected at 20–400 keV; shown to 200 keV)', transform=ax.transAxes, color=INK2, fontsize=7.5, va='top')
ax.set_xlabel('ε or E (keV)'); ax.set_ylabel('code / Brown')
ax.set_ylim(0.9, 1.95)
ax.set_title('b  Error set by the energy-bin width')
ax.legend(frameon=False, fontsize=7.5, loc='upper left')

ax = axs[2]; style(ax)
for d, c, lab in [(N1, BLUE, 'no scattering, Δln p = 0.1'), (N4, ORANGE, 'no scattering, Δln p = 0.025')]:
    ax.semilogx(d['Ncol'], d['EF'] / d['E_in'], '-', color=c, lw=2, label=lab)
ax.semilogx(N4['Ncol'], N4['EF_a'] / N4['E_in'], '--', color=INK2, lw=1.2, label='cold target (analytic)')
ax.semilogx(S1['Ncol'], S1['EF'] / S1['E_in'], ':', color=GREEN, lw=2, label='with scattering, Δln p = 0.1')
ax.set_xlim(1e18, 1e22); ax.set_ylim(0, 1.05)
ax.set_xlabel('column depth N (cm⁻²)'); ax.set_ylabel('beam energy flux / injected  (E > 2 keV)')
ax.set_title('c  Where the beam stops')
ax.legend(frameon=False, fontsize=7.5, loc='lower left')
fig.tight_layout()
fig.savefig('out/thick_target.png', dpi=160, facecolor=SURF, bbox_inches='tight')
print('saved out/thick_target.png')
