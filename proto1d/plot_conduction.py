"""
Figure for Tests 22-26: heat conduction vs Spitzer-Harm.
  (a) heat flux q / q_SH vs k lambda_e: split collisions with the fixed momentum-return shape (faded, dt <= 0.2 tau)
      and the combined implicit step with the exact field-particle e-e kernel + full-operator face lean
      (Test 26; solid, any dt), with the kernel operator's own local value (0D)
  (b) zero-current field E / E_Braginskii vs k lambda_e, same runs
  (c) heat flux vs time step dt / tau at small k lambda: before (split collisions, nu_D-only face lean; faded),
      Tests 24-25 (combined step + full face lean, fixed return shape; thin) and Test 26 (kernel; solid)
Reads RESULT lines of out/cond_k, out/cond_dt (before), out/cond_ff (Test 25), out/cond_kern (Test 26).
  -> out/conduction.png
(out/cond_dt logs were written before the E projection fix; only their q is used.)
"""
import glob
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#d9d8d3', '#fcfcfb'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
pat = re.compile(r'RESULT((?: [A-Z]+)*) klam (\S+) ns (\d+) nxi (\d+) dlnp (\S+) dt (\S+) tau: q/q_SH = (\S+) .*E/E_Br = (\S+)')


def read(files, flags=''):
    rows = []
    for f in files:
        for line in open(f):
            m = pat.search(line)
            if m and m.group(1).strip() == flags:
                rows.append(dict(klam=float(m.group(2)), ns=int(m.group(3)), dt=float(m.group(6)),
                                 q=float(m.group(7)), E=float(m.group(8))))
    return rows


K = sorted(read(glob.glob('out/cond_k/log_*.txt')), key=lambda r: r['klam'])
D = read(glob.glob('out/cond_dt/log_*.txt'))
NEW = read(glob.glob('out/cond_ff/log_*.txt'), 'IMPLICIT FACEFULL')
KER = read(glob.glob('out/cond_kern/log_*.txt'), 'IMPLICIT FACEFULL KERNEL')
kap0, Eop = 3.144 / 3.20, (1 + 0.702) / 1.71                       # 0D operator with the field-particle kernel (Test 26)

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.titlesize': 10, 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left'})
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), facecolor=SURF)
kl = np.array([r['klam'] for r in K])
for ax, key, ref, lab, title in [(axs[0], 'q', kap0, 'q / q_SH', 'a  Heat flux vs Knudsen number'),
                                 (axs[1], 'E', Eop, 'E∥ / E_Braginskii', 'b  Zero-current field')]:
    ax.set_facecolor(SURF)
    ax.axhline(1.0, color=INK2, lw=1, ls='--')
    ax.text(0.97, 1.012, 'Spitzer–Härm / Braginskii (Z = 1)', color=INK2, fontsize=8, va='bottom', ha='right', transform=ax.get_yaxis_transform())
    ax.axhline(ref, color=ORANGE, lw=1, ls=':')
    ax.text(0.97, ref - 0.008, 'kernel operator, local limit (0D)', color=ORANGE, fontsize=8, va='top', ha='right', transform=ax.get_yaxis_transform())
    ax.plot(kl, [r[key] for r in K], 'o--', color=BLUE, lw=1, ms=4, alpha=0.4, mec=SURF, label='before: split, fixed return shape')
    kr = {}
    for r in KER:
        kr.setdefault(r['klam'], r)                                  # one point per k lambda (all dt agree)
    kk = sorted(kr)
    ax.plot(kk, [kr[k][key] for k in kk], 'o-', color=BLUE, lw=2, ms=6, mec=SURF, mew=1.5, label='field-particle kernel (Test 26)')
    if key == 'q':
        ax.legend(frameon=False, fontsize=8, loc='lower left')
    ax.set_xscale('log'); ax.set_xlabel('k λ_e   (λ_e = v_T τ_e, k = π / L)'); ax.set_ylabel(lab)
    ax.set_ylim(0, 1.15) if key == 'q' else ax.set_ylim(0.6, 1.1)
    ax.set_title(title)
    ax.grid(True, which='major', color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)

ax = axs[2]; ax.set_facecolor(SURF)
for klam, c in [(1e-4, GREEN), (1e-3, BLUE), (1e-2, ORANGE)]:
    rs = sorted([r for r in D + K if r['klam'] == klam and r['ns'] == 32], key=lambda r: r['dt'])
    if rs:
        ax.plot([r['dt'] for r in rs], [r['q'] for r in rs], 'o--', color=c, lw=1, ms=4, alpha=0.4, mec=SURF)
    rs = sorted([r for r in NEW if r['klam'] == klam], key=lambda r: r['dt'])
    rs = [r for r in rs if not (r['klam'] == 1e-4 and abs(r['dt'] - 5.5) < 0.1)]     # unsettled (37 steps, ±7%)
    if rs:
        ax.plot([r['dt'] for r in rs], [r['q'] for r in rs], 'o-', color=c, lw=1, ms=4, alpha=0.7, mec=SURF)
    rs = sorted([r for r in KER if r['klam'] == klam], key=lambda r: r['dt'])
    if rs:
        ax.plot([r['dt'] for r in rs], [r['q'] for r in rs], 'o-', color=c, lw=2, ms=7, mec=SURF, mew=1.5, label=f'k λ = {klam:g}')
ax.axhline(kap0, color=ORANGE, lw=1, ls=':')
ax.axhline(1.0, color=INK2, lw=1, ls='--')
ax.set_xscale('log'); ax.set_xlabel('time step dt / τ_e'); ax.set_ylabel('q / q_SH')
ax.text(0.03, 0.22, 'faded: before (split, ν_D-only face lean)\nthin: combined step + full lean (Tests 24–25)\nthick: + field-particle kernel (Test 26)', transform=ax.transAxes, color=INK2, fontsize=7.5, va='top')
ax.set_title('c  Long time steps')
ax.set_ylim(0.6, 1.08)
ax.legend(frameon=False, fontsize=8, loc='lower right')
ax.grid(True, which='major', color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig('out/conduction.png', dpi=160, facecolor=SURF, bbox_inches='tight')
print('saved out/conduction.png')
