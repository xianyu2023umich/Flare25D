# Stage-0 prototype: 1D field line × (p, ξ)

Python/NumPy, used to settle algorithms before writing the 2D Fortran code. Run with a Python that has numpy, scipy and matplotlib (e.g. `/opt/miniconda3/envs/qsl_pipeline/bin/python`).

| File | Content |
|---|---|
| `grid.py` | (p, ξ) finite-volume grid: log p, ξ = sin(πη/2) (symmetric, finer near ±1), fixed energy/speed labels, moments, discrete Maxwellian. State = cell content F (number per cm³ in each momentum cell). |
| `collisions.py` | implicit collision operator: energy relaxation (Scharfetter–Gummel p-flux, exact discrete Jüttner equilibrium, T root-found for exact energy) + pitch-angle scattering (ξ-flux, energy-neutral). Implicit solve, then re-applied as a flux divergence → telescoping-exact number. Model ν(v) = ν0 v_T³/(v³+v_T³). |
| `streaming.py` | 1D flux-tube streaming (A ∝ 1/B) with the mirror force either as the **μ-preserving face remap** or as plain ξ-advection; first or second order in s. |
| `test_collisions.py` | Test 1 |
| `efield.py` | E∥ force step (explicit upwind p and ξ fluxes from one starting state → exactly linear in E; energy-consistent p-flux so the discrete work equals E·J exactly) and the per-cell current-constraint solve (exact root from two probes). |
| `phi.py` | 1D φ correction: tridiagonal solve for ψ with electron step-mobility n/(ν+1/Δt), Dirichlet ψ = 0 at open ends; face corrections applied as a uniform shift of the upwind cell's distribution (pure transport). |
| `coupled.py` | (`order=1|2`: first-order upwind or MUSCL-MC + SSP-RK2 streaming; walls reflect the reconstructed face state) coupled 1D model: plasma fluid (ρ, ρu, total energy incl. W_e; Rusanov, P_e∥ from f in the momentum flux, P_e∥u in the energy flux, ion energy by subtraction) + kinetic electrons advected with the **fluid mass flux**, streaming, Fermi compression (energy-consistent), collisions, E∥ constraint, φ to n_e = ρ/m (Neumann walls, ψ pinned). |
| `test_coupled.py` | Test 5/6 (`python test_coupled.py <outdir> [phi|nophi|B]`; `B` = face-based E∥, class `CoupledB` in `coupled.py`) |
| `test_return_current.py` | Test 3 (`python test_return_current.py <outdir> [reservoir|zero-net|open] [phi]`) |
| `test_ei.py` | Test 12 (`python test_ei.py`): e-i energy exchange, two-temperature relaxation vs Braginskii; schemes `implicit` (Test 27, the default), `combined`, `split` |
| `test_pitch.py` | Test 13 (`python test_pitch.py`): physical pitch-angle scattering (e-e + e-i), l = 1 decay rate |
| `test_drag.py` | Test 14 (`python test_drag.py`): beam slowing-down rate vs Spitzer |
| `test_ugks.py` | Test 15 (`python test_ugks.py`): UGKS face flux, Lorentz gas across λ/Δx = 10⁻⁴–10², positivity |
| `efield_face.py` | E∥ as a potential step at each face, on top of the UGKS flux (`FaceField.solve`); needs `MomentumGrid(..., from_zero=True)`. `ff.lean = dict(col=..., ni=...)`: lean from the full collision operator (Test 25) |
| `test_boltz.py` | Test 16 (`python test_boltz.py [nsteps]`): isothermal plasma in a potential (Boltzmann profile) |
| `plot_remap_error.py` | Figure for Test 17 (`out/remap_error.png`): where the remaining error lives, by position and energy |
| `test_momentum.py` | Test 20 (`python test_momentum.py [ncells]`): momentum-conserving e-e collisions, conductivity vs Spitzer |
| `test_conduction.py` | Test 22 (`python test_conduction.py klam [ns] [outdir]`, env `DTDIV`, `TMAX`, `NXI`, `DLNP`, `LORENTZ`): heat flux and zero-current field vs Spitzer–Härm, collisional → nonlocal |
| `test_spitzer0d.py` | Test 23: the Spitzer problem in one cell — σ, thermal force β, κ of the collision operator alone |
| `Collisions.step_implicit_b` | Test 24: energy + pitch + momentum return in one implicit solve per cell; with e-i exchange the two roots (T_ee, T*) are found together by `_root2d` (2026-12-03 speed-up; `col.root2d = False` restores the nested roots) (`COLL=implicit` in `test_conduction.py`; second table of `test_spitzer0d.py`) |
| `Coupled.legacy()` | Test 27: the defaults are now `coll='implicit'`, `ei=True`, `face_lean=True`, `mshape='kernel'`; `legacy()` (env `LEGACY=1` in the tests) restores split e-e collisions, no ions, ν_D face lean, nus shape. Regression: `out/defaults/run_all.sh` |
| `Collisions(mshape='kernel')` | Test 26 (default since Test 27): exact linearised field-particle e-e term (Rosenbluth potentials as running integrals I₃, I₅, J₀), solved by GMRES on the physical operator, preconditioned by the augmented banded LU (Test 28: the banded system alone is ill-conditioned on finer speed grids); κ 3.144, β 0.702 in 0D (`MSHAPE=kernel` in `test_conduction.py`) |
| `test_thick_target.py` | Test 28 (`python test_thick_target.py [outdir] [tend]`, env `SCATTER`, `LEGACY`, `NS`, `NXI`, `DLNP`, `DELTA`, `TB`): beam in a stratified loop vs Brown's thick target (electrons and HXR) and the cold-target stopping depth; runs `out/thick_run.sh` |
| `plot_thick_target.py` | Figure for Test 28 → `out/thick_target.png` |
| `ohm_capture.py` | Test 29 step 1: reruns Test 21 (`t21`, env `N0`, `SNAPS`, `TEND`) or Test 19 (`t19 <outdir> 1e10\|1e9`) unchanged and saves the face E∥ problems → `<outdir>/cap_*.pkl` |
| `ohm_check.py` | Test 29 step 2 (`python ohm_check.py [capdir] [labels]`): re-solves each face problem with f → f_G (tier-1 reconstruction) and compares with the tier-1 Ohm's law (q-form and ∇T form, coefficients calibrated on the run's grid) |
| `plot_conduction.py` | Figure for Tests 22–23 → `out/conduction.png` |
| `diag_beam_swing.py` (+ `test_beam_face_setup.py`) | Test 19 diagnostic: E∥ at every face every step, n0 = 1e9 → `out/beam_swing.npz` |
| `test_beam_face.py` | Test 19 (`python test_beam_face.py [outdir]`): beam + return current with the face potential steps, open ends |
| `test_tailgrid.py` | Test 18 (`python test_tailgrid.py [nsteps]`): finer energy bins in the thermal tail (`MomentumGrid(fine=...)`) |
| `test_remap.py` | Test 17 (`python test_remap.py [nsteps]`): energy landing methods on two fixed states (Boltzmann, two-temperature f(H)) |
| `test_bottle.py` | Test 2 (`python test_bottle.py case <remap|plain> <ns> <nxi> <outdir> [order]`, then `python test_bottle.py plot <outdir>`) |

## Test 1: collisional relaxation (passed)
Maxwellian core (n = 10¹⁰, T = 1 keV) + 2% field-aligned power-law beam (20–300 keV, 31% of the energy), Δt = 0.1 s implicit, 200 s.
- A discrete Maxwellian stays in equilibrium to ~3×10⁻¹³ after a Δt = 1 s step.
- Number conserved to **4×10⁻¹⁶**, energy to **2×10⁻¹⁴** over 2000 steps; F ≥ 0 throughout.
- Relaxes to the isotropic discrete Maxwellian at T = 1.413 keV (L1 difference 4×10⁻¹¹ of n); P⊥/P∥ = 1.000000.
- Figure: `test1_collisions.png`.

## Test 2: collisionless magnetic bottle (partly passed: remap clearly better, still leaks)
B = B0[1 + 4(s/L)²] (mirror ratio 5), L = 10 Mm, ~100 keV isotropic electrons in |s| < 0.3L, absorbing ends, 4 s ≈ 16 bounces. Exact physics: the loss cone empties in ~1 bounce, then nothing more leaves. Leak per bounce after t > 1 s:

| Method | ns=100, nξ=32 | ns=100, nξ=64 | ns=200, nξ=32 |
|---|---|---|---|
| plain ξ-advection, 1st order | 11.4% | 7.6% | 10.6% |
| plain ξ-advection, 2nd order in s | 9.7% | 5.5% | 9.7% |
| **face remap**, 1st or 2nd order in s | **2.0%** | **1.8%** | **1.35%** |

Findings:
- The loss cone empties correctly in both (N/N_trapped falls from 1.13 to ≈1.0 in one bounce).
- The remap leaks **5–8× less** than plain ξ-advection, has no ξ-CFL limit (4× fewer steps here), and runs faster at nξ = 64.
- Plain advection's leak is mostly ξ numerical diffusion (it falls with nξ, not with ns).
- The remap's leak is **not** spatial diffusion (second order in s changes nothing). It is the piecewise-constant-in-ξ assumption at each crossing, which acts as **numerical μ-diffusion**. The loss cone absorbs, so the surviving loop-top distribution piles up at small |ξ| (large μ), far from isotropic.
- A Liouville-consistent flux area for the remap (source-cell area 1/B_c instead of face area) made no measurable difference; it is kept as the consistent form.
- **Against the requirement** (numerical ≪ physical scattering): the physical collisional scattering of 100 keV electrons at n = 10¹⁰ is ~2–3% per bounce, at 10⁹ ~0.25%. *(Update, Test 13: the physical deflection rate including e-i scattering is 1.86× the old model rate at 100 keV, so the physical scattering is ~1.9× larger than these numbers if they came from the model; ν_D t_b = 1.2% at 10¹⁰ and 0.12% at 10⁹.)* So the remap is **not yet good enough** for low-density loop tops.
- Next options: (1) a higher-order (piecewise-linear, limited) reconstruction in ξ inside the remap; (2) a **μ-aligned ξ grid** (per-cell ξ edges ξ_i = √(1 − μ_e B_i) from one global μ grid), which makes the face remap an exact bin-to-bin map with zero μ-diffusion.
- Figure: `out/test2_bottle.png`.

### Known limitation, accepted for now (decided 2026-11-24): remap trapping leak ~1.4–2% per bounce
Numerical trapping lifetime ≈ 50 bounces (≈25 s at 20 keV, ≈12 s at 100 keV, for a 20 Mm loop). Physical collisional lifetime ≈ 0.85 s·(E/20 keV)^1.5·(10¹⁰/n):

| | n = 10⁹ | n = 10¹⁰ | n = 10¹¹ |
|---|---|---|---|
| 20 keV: physical / numerical | ~8 / ~25 s | ~0.9 / ~25 s | ~0.1 / ~25 s |
| 100 keV: physical / numerical | ~95 / ~12 s (numerical dominates) | ~9.5 / ~12 s | ~1 / ~12 s |

- Acceptable for the science goals: the energetically dominant 20–50 keV electrons in dense loops are scattered and stopped by collisions long before the leak matters. Energy partition is unaffected; deposition shifts slightly toward the footpoints and earlier.
- Wrong for high energy (≳100 keV) in low-density loop tops: the numerical lifetime shortens with energy while the physical one grows, so it would invert the observed energy-dependent delays. Mainly a microwave / high-energy HXR issue.
- Revisit later: a uniform-in-ξ or sin²α grid check (the current grid is uniform in pitch angle, coarsest in ξ near ξ = 0, where the near-threshold remap smears most), then a μ-aligned ξ grid or a higher-order remap.

## Test 3: beam + self-consistent return current with E∥ (passed, with two findings)
Uniform 10 Mm field line, ions at rest, so J∥ = 0 in every cell. n0 = 10¹⁰, T0 = 0.2 keV. Beam injected at s = 0: 3×10¹⁷ cm⁻²s⁻¹, 20–100 keV, δ = 4, field-aligned. 0.5 s, Δt = 2×10⁻⁴ s. Order per step: streaming → collisions → E∥ solve → E∥ step. Grid E_min = 3×10⁻⁴ keV (the ξ-CFL of the E step at the lowest p sets this).
- **Model conductivity** (homogeneous, weak E): σ = 3.44×10¹⁶ s⁻¹ at 0.2 keV, vs Spitzer 2.44×10¹⁶ (ratio 1.4, expected for the model operator).
- **Current constraint:** residual ≤ 10⁻¹⁴ of the beam flux at every step (exact root).
- **E∥ step energy identity:** exact over cells with an open p face. The only gap is the p_min cell (current but no work), 7×10⁻⁶ at E_min = 10⁻⁴ keV, ∝ p_min⁴.
- **Electron energy budget** (W(t) − W0 = boundary in − out + E-work): closed to **7×10⁻¹⁴** of W0.
- **Physics:** the return current exactly cancels the beam everywhere. E∥ ≈ 3.6×10⁻⁹ statV/cm in the interior, matching e·Γ_beam/σ within ~3% after allowing for heating (σ ∝ T^1.5, T rose 0.2 → 0.216 keV). The beam loses **1.1 keV** to E∥ over 10 Mm (mean beam energy 30.2 → 28.1 keV including collisions). Background heating ~8% from Joule plus beam collisional heating, consistent with estimates.
- **Finding 1, boundary condition (revised):** a fixed, non-drifting thermal reservoir acts like contact with an external body. It can't supply the return current, giving ±4% n_e errors near the ends and an E∥ spike (1.65× interior). Since ions are frozen in this test, any n_e change is a **charge imbalance**. An open boundary may change the plasma density, but electrons and ions must change together (electron boundary flux = ion flux − J∥/e). The natural **open boundary, extrapolating the end cell's distribution (drift included)**, carries the return current through the boundary automatically: n_e/n0 − 1 ≤ 4×10⁻⁴ at the ends, no E∥ spike (1.01×), energy closure 4×10⁻¹³. (An ad hoc zero-net-flux reservoir gave ~1%.)
  | Boundary | n_e/n0 at the ends | interior max \|n_e/n0 − 1\| | E∥ end/interior |
  |---|---|---|---|
  | fixed reservoir | 1.037 … 0.956 | 2.0×10⁻³ | 1.65 |
  | zero-net reservoir | 1.005 … 1.011 | 1.2×10⁻³ | 1.38 |
  | **open (extrapolated)** | 1.0001 … 1.0004 | **5.8×10⁻⁵** | 1.01 |
- **Finding 2, the "two notions of current" (revised, smaller than first thought):** most of the interior drift seen with reservoir boundaries was propagated from the boundaries. With open boundaries the interior drift is ≤6×10⁻⁵ in 0.5 s, even though the cell-centred flux is exactly zero. That remainder is the cell-versus-face current mismatch, which the φ correction (or a face-based E∥ constraint) should remove. Small, but systematic.
- **Splitting effect:** the net E-work is −8×10⁻⁴ of W0 over the run, although J ≈ 0 physically. The E step cancels the current change produced by streaming and collisions within the step, so E·J_pre ≠ 0. In the full model this is booked against B²/8π, so it's exact but slightly unphysical (~1% of the Joule heating here).
- Figures: `out/test3_return_current_reservoir.png`, `out/test3_return_current_zero-net.png`.

## Test 4: φ correction on the return-current problem (passed)
Same setup as Test 3; φ applied after the E∥ step every step.
| Run | max \|n_e/n0 − 1\| over run | energy closure | cell current after φ / F_b | E∥ end/interior |
|---|---|---|---|---|
| open, no φ | 1.8×10⁻³ (early transient; 3.8×10⁻⁴ at the end) | 4×10⁻¹³ | — | 0.99 / 1.01 |
| **open + φ** | **5.7×10⁻¹⁶** | 1.5×10⁻¹³ | 1×10⁻¹⁴ | 0.99 / 1.01 |
| fixed reservoir + φ | 5.7×10⁻¹⁶ | 2.2×10⁻¹³ | 1×10⁻¹⁴ | **1.26 / 1.91** |
- φ keeps n_e = n_i to **round-off** at every step, keeps the energy budget closed (the correction electrons exchanged through the open ends are booked), and leaves the current constraint intact.
- **The physics is unchanged** where boundaries are correct: E∥, T and the beam energy are identical to 5 digits with or without φ. It only removes the small cell-versus-face inconsistency.
- **φ is a cleaner, not a substitute for correct boundaries.** With the fixed reservoir, φ removes the charge error, but the boundary E∥ spike remains (even grows). The wrong boundary physics shows up elsewhere instead of as charge. So monitor the size of the φ correction (especially boundary exchange) as an error indicator.

## Test 5: coupled fluid + kinetic electrons, electron hot spot (passed)
Closed 20 Mm tube (reflecting walls), n0 = 10¹⁰, T_i = 0.2 keV, electron hot spot T_e = 0.2 + 0.8 exp(−(s−L/2)²/w²) keV, w = 1 Mm (mean free path ≈ hot-spot size: nonlocal conduction). 1 s, ~3150 steps, ~4 min.
| | with φ | without φ |
|---|---|---|
| total energy (fluid + electrons − booked field work) | 1×10⁻¹⁵ | 1×10⁻¹⁵ |
| mass | 2×10⁻¹⁶ | 2×10⁻¹⁶ |
| max \|n_e − n_i\|/n0 over run | **1×10⁻¹⁵** | **3×10⁻²** |
| ion entropy max \|Δ ln(p_i/ρ^γ)\| at 1 s | 2.2×10⁻⁴ | 1.8×10⁻⁴ |
- **Physics:** kinetic conduction flattens the hot spot (peak T_e 1.0 → 0.56 keV at 0.25 s → 0.41 keV at 1 s). Electron pressure pushes the plasma outward through the ambipolar E∥ (|u| ≈ 10 km/s, density dip −0.8% at the centre). T_i stays at 0.2 keV (no e–i exchange in the model operator).
- **φ is essential, not just cosmetic:** with strong nonlocal heat flux, the cell-versus-face current mismatch makes n_e deviate from n_i by **3%** (deficit at the hot spot, excess on the flanks: hot electrons stream out through faces faster than the cell-level constraint sees). φ removes it to round-off, with only small changes to the flow (|u| 8.6 → 9.5 km/s).
- **E∥ exceeds the pure pressure-gradient estimate** −∂_sP_e∥/(en) by ~30% at the peak gradient. That's consistent with the thermoelectric (thermal-force) contribution, which the kinetic electrons produce on their own from the heat flux.
- **Partition consistency:** ions should be exactly adiabatic here (subsonic flow, ~10 km/s against c_s ~ 200 km/s, no shocks). The ion entropy changes by ≤2×10⁻⁴: negative at the hot-spot centre, positive on the flanks. That's the discrete mismatch between the electrons' compression gain (−P_e∥ D from the p-flux) and the fluid's pressure work (u·∂P_e∥ in the Rusanov momentum flux, P_e∥u at faces), plus first-order numerical viscosity. Small, and total energy is exact regardless. The adjoint ∇u ↔ ∇·P_e pairing is the planned cure.
- **Implementation note:** in a closed domain the φ equation is a pure Neumann problem (ψ defined up to a constant). Pin ψ in one cell and remove the mean of the right-hand side.
- Figures: `out/test5_coupled_phi.png`, `out/test5_coupled_nophi.png`.

## Why n_e ≠ n_i without φ (analysis of Test 5)
Without φ only two things touch charge: advection with the fluid mass flux (exactly matches the ions) and the E∥ constraint, which zeroes the **cell** current Γ⁺_i + Γ⁻_i. Charge is moved by the **face** streaming flux, which with first-order upwinding is Γ_face = Γ⁺_L + Γ⁻_R = Γ⁺_L − Γ⁺_R ≈ −Δs ∂_sΓ⁺, nonzero wherever the one-sided random flux Γ⁺ ∝ n√T_e varies. That is numerical diffusion of the electrons' random flux: it drains the hot spot. It converges at first order: max|n_e − n_i|/n0 at 0.25 s = 4.4% / 2.5% / 1.3% for Δs = 200 / 100 / 50 km.

## Test 6: option B, face-based E∥ (charge exact, but worse otherwise)
E∥ stored on faces (cell force = average of its two faces), chosen by a tridiagonal solve (iterated on branch signs) so the **face** streaming fluxes carry exactly zero current; applied before transport. No φ.
- Charge: max|n_e − n_i|/n0 ≤ 1.1×10⁻¹⁴ without φ. Energy 1.5×10⁻¹⁵. Flow, temperature and density within 1–3% of A+φ.
- **But the numerical error moves into E∥ and the cell current.** Hot spot, 1 s:

| Δs | A+φ: E∥ peak | B: E∥ peak | A+φ: max cell current/(n0·10⁹ cm/s) | B: same | A+φ: field work (erg/cm²) | B: same |
|---|---|---|---|---|---|---|
| 200 km | 2.0×10⁻⁹ | 4.3×10⁻⁹ | 5×10⁻¹⁷ | 4.4×10⁻³ | −1.8×10⁷ | +1.1×10⁸ |
| 100 km | 2.3×10⁻⁹ | 1.1×10⁻⁸ | 7×10⁻¹⁷ | 2.6×10⁻³ | −1.0×10⁷ | +5.8×10⁷ |
| 50 km | 2.5×10⁻⁹ | 5.2×10⁻⁹ | 8×10⁻¹⁷ | 1.3×10⁻³ | −5.6×10⁶ | +2.9×10⁷ |

- A+φ: E∥ converges smoothly, the cell current is zero to round-off, and the field work is small and ∝ Δs (the splitting effect).
- B: a **spurious cell current** ∝ Δs (the same numerical diffusion, now showing up as current instead of charge). **Spurious field work** ~5× larger than A's, also ∝ Δs. And an **erratic E∥** (non-monotonic in Δs): the face-constrained solve is poorly conditioned and drives E∥ to cancel numerical diffusion.
- **Conclusion:** with first-order upwind streaming, **A+φ is better.** It quarantines the numerical error in a transport-only correction, leaving E∥, the current and the energy exchange physical. B is conceptually cleaner (one notion of current), but it turns numerical diffusion into a fake field that does work. Revisit B only with low-diffusion (higher-order) streaming, or with a force discretization tied to the faces.

## Test 7: second-order streaming (MUSCL, MC limiter, SSP-RK2) — large gain
Hot-spot test; reference = second order, 400 cells. Advection by the fluid stays first order.
| | order 1: 100 / 200 / 400 cells | order 2: 100 / 200 / 400 cells |
|---|---|---|
| no-φ charge drift max\|n_e−n_i\|/n0 (0.25 s) | 4.4% / 2.5% / 1.3% | **0.52% / 0.22% / 0.11%** |
| φ transfer per step (max fraction) | 1.4×10⁻³ / 7.2×10⁻⁴ / 3.6×10⁻⁴ | **2.0×10⁻⁴ / 7.0×10⁻⁵ / 3.2×10⁻⁵** |
| T_e L1 error vs reference (keV, 1 s) | 8.3×10⁻³ / 4.4×10⁻³ / 2.2×10⁻³ | **5.5×10⁻⁴ / 1.8×10⁻⁴** / (ref) |
| E∥ L1 error vs reference (relative) | 24% / 13% / 6.6% | **2.3% / 0.34%** / (ref) |
| T_e peak at 1 s (keV) | 0.400 / 0.410 / 0.416 | 0.420 / 0.421 / 0.422 |
| ion entropy error max\|Δ ln s_i\| | 3.0 / 2.2 / 1.7 ×10⁻⁴ | 3.0 / 2.2 / 1.7 ×10⁻⁴ |
- **Second order at 100 cells is ~4× more accurate in T_e and ~3× in E∥ than first order at 400 cells**, at roughly 8× less cost (4× fewer cells and steps, 2× for RK2).
- First order **over-diffuses heat**: numerical conduction lowers the hot-spot peak (0.400 vs the converged 0.422 keV at 100 cells).
- The streaming charge error and the φ correction shrink 8–11×. The no-φ charge drift still converges ≈ first order (the limiter clips at the hot-spot extremum), but with a ~10× smaller constant. φ remains in use (A+φ).
- **The ion-entropy error is unchanged by the streaming order**, so it comes from the compression ↔ pressure-work pairing and the first-order Rusanov fluid, not streaming. Separate fix: adjoint pairing / second-order fluid.
- **Decision: use second-order streaming by default.**

## Test 8: paired electron-pressure exchange — partition error removed
Before, the electron-pressure exchange used three different face quantities: the P_e force used the face average of P_e; the energy flux used the average of P_e·u products; the compression D used the Rusanov mass-flux velocity, which includes numerical mass diffusion. The mismatch went into ε_i. Now (`Coupled.paired = True`, method `_paired`) all three share faces:
- **electron pressure seen by compression:** P̃_i = −ΔW_i/(D_i Δt). The compression operator is exactly linear in D once its upwind side is fixed (side predicted from the momentum update; flips only in cells with D ≈ 0).
- **force:** −(P̄_{i+½} − P̄_{i−½})/Δs, with P̄ the arithmetic mean of P̃.
- **compression:** D_i = (w_{i+½} − w_{i−½})/Δs, with w the arithmetic mean of u\*, the time-centred velocity u\* = (m_rest + m_new)/(2ρ_new). That choice makes ΔKE from the force exactly Δt·force·u\*.
- **energy flux:** G_{i+½} = ½(P̃_i u\*_{i+1} + P̃_{i+1} u\*_i), which follows from the discrete product rule.
- **Rusanov mass diffusion only transports electrons;** it does no compression work (design principle: numerical fixes are transport only).

Hot spot, 200 cells, second-order streaming, with φ, t = 1 s:
| | old (unpaired) | paired |
|---|---|---|
| ion share of the exchange per cell | — | round-off (~5×10⁻¹⁶ of W_e) |
| Δ ln s_i range | [−2.24, +1.94]×10⁻⁴ | **[+5×10⁻¹¹, +5.2×10⁻⁵]** |
| energy / mass / charge | 10⁻¹⁵ | 10⁻¹⁵ |
| max\|u\| | 1.03×10⁶ cm/s | 1.03×10⁶ cm/s |
- **The negative ion-entropy change (non-physical) is gone.** Ion entropy now only increases, as it must. The leftover +5×10⁻⁵ is the first-order Rusanov viscosity (positive-definite); a second-order fluid would shrink it.
- **The dynamics are unchanged** (same flow speed); only the partition was wrong before.
- Not yet covered: shocks. The electron share of shock heating still depends on the discrete D across the jump (a nonconservative product, like the CGL split).

## Test 9: second-order fluid (MUSCL + SSP-RK2 over the whole transport)
`Coupled.step2`: each RK stage is a forward-Euler step of everything hyperbolic. The fluid uses Rusanov on MUSCL-MC face states of (ρ, u, p_i). Electrons are advected with the same mass flux, using a normalized MUSCL face shape (so the number flux is exactly Fr/m_tot). Streaming uses order 2 from the stage's starting f. The paired exchange runs inside each stage. Then a Heun average, followed by collisions, E∥ and φ (split, as before).
Exactness: each stage's exchange is exact (1.2×10⁻¹⁵). The Heun average of m and ρ leaves a defect ½(KE₀ + KE₂) − KE(avg) ≥ 0 (KE = m²/2ρ is convex), which goes to the ions as positive-definite heating. Measured ≤ 7×10⁻⁹ of the total energy.

Hot spot, second-order streaming, with φ, paired exchange, t = 1 s (no 400-cell reference; differences are measured against the second-order-fluid 200-cell run):
| | 1st-order fluid, 100 / 200 | 2nd-order fluid, 100 / 200 |
|---|---|---|
| Δ ln s_i range | [1×10⁻¹⁰, 9.3×10⁻⁵] / [5×10⁻¹¹, 5.2×10⁻⁵] | **[−9×10⁻¹³, 2.6×10⁻⁶] / [−2×10⁻¹³, 1.2×10⁻⁶]** |
| u, L1 difference vs 2nd-order 200 | 7.5×10⁻³ / 2.7×10⁻³ | 2.7×10⁻³ / (ref) |
| T_e, L1 difference vs 2nd-order 200 | 7.9×10⁻⁴ / 6×10⁻⁶ | 7.8×10⁻⁴ / (ref) |
| energy / mass / charge | 10⁻¹⁵ | 10⁻¹⁵ |
- **The ion-entropy error drops 36–45×** and converges ~second order (2.6 → 1.2×10⁻⁶). Starting from the unpaired first-order scheme (2×10⁻⁴), the total gain is ~200×.
- **Flow accuracy:** the second-order fluid at 100 cells matches the first-order fluid at 200 cells in u.
- T_e and E∥ are unchanged by the fluid order (the electrons dominate them; the streaming was already second order).
- Cost: ~1.2× the first-order-fluid step (the fluid is cheap next to the 4D electron arrays).

## Test 10: two-temperature (fluid-electron) shock — e/i split of shock heating (`shock2t.py`)
Reflected shock (Mach 2.47, r = 2.68), γ = 5/3 for both species, no heat flux, no e-i exchange. Same second-order paired scheme as the coupled code, with tier-1-like electrons (W_e only). Measured: the electron share of the non-adiabatic heat, W_eff = Q_e/(Q_e + Q_i), in the downstream plateau. Runs: 3 limiters × 4 resolutions; 7 s total.
| | first order | minmod | MC |
|---|---|---|---|
| no split: W_eff (converged in N) | 0.101 | 0.106 | 0.114 |
| SWMF split W = 0 / 0.1 / 0.25: W_eff | −0.002 / 0.100 / 0.250 | 0.000 / 0.102 / 0.253 | −0.003 / 0.102 / 0.255 |
| W = 0: T_e/T_i (analytic 0.5403) | 0.5386 | 0.5405 | 0.5380 |
- **The paired compression alone gives electrons ~10% of the shock heat.** The amount depends on the scheme (limiter), not on resolution: the nonconservative product P_e∂u across a jump, the same behaviour as Δ in the χ test. Mechanism: numerical mixing of two adiabats in the shock ramp, then compression of the mixed state.
- **The SWMF-style split makes it a parameter:** W_eff equals W to ±0.003, and T_e/T_i matches Rankine–Hugoniot to ~0.5% for all limiters and resolutions. Energy is exact (10⁻¹⁶).
- The split uses auxiliary pure-advection entropies for both species, reset each step: Q = (ε_i − ε_i,ad) + (W_e − W_e,ad), and W_e ← W_e,ad + W·Q.

## Test 11: reflected shock with kinetic electrons (`test_shock_kinetic.py`)
Coupled.step2 (paired exchange, φ), n0 = 10¹⁰, T_e = T_i = 0.2 keV, U = 400 km/s, Mach 2.51 (r_RH = 2.709). Streaming is off for the clean comparison (no heat conduction); a separate run has it on. Same W_eff measure; no W split in the kinetic code yet.
**A bug found and fixed first: the batched collision energy root-find.** The vectorized secant had no bracket, clipped T to [0.2, 5]× the guess, and returned silently when unconverged. At the shock it changed a cell's electron energy by up to **350%**. Total energy still looked exact because the ions absorbed the error by subtraction: a hidden partition error. Fix: bracket the root per cell (the relaxed energy is monotonic in T), narrow it with Illinois, and return the **convex combination** of the two bracket solutions with exactly the initial energy. That is exact to round-off even where the stiff solve's own round-off (~ε·ν·Δt, up to 10⁻⁹ at ν·Δt ~ 10⁸) makes the residual noisy. Now ≤ 9×10⁻¹⁶ in every run; Test 1 still passes. The discrete-Maxwellian equilibrium is now preserved to 10⁻¹² instead of exactly.
| ns (cells) | 100 | 200 | 400 | 800 |
|---|---|---|---|---|
| W_eff, strong collisions (lnL = 2000) | 0.1435 | 0.1429 | 0.1429 | 0.1435 |
| W_eff, physical collisions (lnL = 20) | 0.163 | 0.182 | 0.220 | 0.279 |
| r (RH 2.709) | 2.710 | 2.714 | 2.713 | 2.714 |
- **Isotropic limit (strong collisions): the kinetic scheme gives electrons ~14% of the shock heat, independent of resolution.** It is the same kind of uncontrolled discretization share as the fluid test's 10–11%, so tier 2 also needs the W split.
- **Physical collisions: W_eff grows with resolution.** In 1D field-aligned geometry the shock compresses only p∥, so electrons crossing the ramp become anisotropic and collisions then isotropize them: real (model) entropy production. The ramp width is numerical (a few cells), so the amount is set by the grid. A thinner ramp gives more anisotropy before isotropization, so more electron heat. The collisionless limit (instant 1D compression, then isotropization) is **W_eff = 0.67**; the sequence is heading there slowly. This is the kinetic version of the CGL shock problem: the electron anisotropy produced at a shock depends on the unresolved shock structure.
- **Physical case (streaming on, lnL = 20, 200 cells):** electron heat conduction makes the electrons nearly **isothermal across the shock**: downstream T_e = 0.27 keV, with a thermal precursor that falls from 0.27 to 0.20 keV over ~1.5 Mm upstream. The ions take the shock heating (T_i = 0.74), downstream T_e/T_i = 0.37, and the compression rises to r = 2.94 > r_RH = 2.71 (an effective electron γ below 5/3). The local W_eff is negative because electrons conduct their share upstream, so a downstream measure no longer applies. The electron heat budget is set by conduction, which is physics we resolve; the e/i split at the ramp still matters for the source of that heat.
- **Consequence:** at shocks, the electron share is decided by the grid unless we control it. The W split for tier 2 must count electron entropy production at the shock (numerical mixing plus isotropization of the shock-induced anisotropy) as part of Q, and reassign it, only where a shock is detected. Smooth compressions keep their physical collisional isotropization heating. **Tier-2 W split design recorded and deferred (2026-11-25): `design_notes.md` §3.8.**

## Test 12: electron-ion energy exchange (`test_ei.py`, `Collisions.energy_ei_step_b`)
**Operator.** Electrons on a Maxwellian proton background, v ≫ v_ti: a p-flux of the same Scharfetter–Gummel form as e-e relaxation, J = −D_ei(∂f/∂p + (dε/dp) f/T*), with D_ei = (m_e/m_p) ν_D^ei(v) m_e T* and ν_D^ei = 4πn_i e⁴lnΛ/(p²v). For a Maxwellian this gives exactly Braginskii's Q_ei = 3(m_e/m_p) n (T_e − T_i)/τ_e. T* is the ion temperature **after** the step (backward Euler in both species), root-found so that T* = T_i0 − ΔW_e/(1.5n_i). The ions' energy is not booked: ε_i comes from subtraction, so total energy is exact by construction. Opt-in in the coupled code (`cp.ei = True`) so Tests 5–11 stay reproducible.
**Finding: e-i must not be split from e-e.** The exchange rate is dominated by slow electrons: in general Q ∝ n⟨1/v⟩ − 4πm²T_i f(p→0). There the e-i operator alone is stiff (cell rate ∝ (v_T/v)⁵/Δln p²), so a separate backward-Euler e-i step saturates within one step while the core is not kept Maxwellian. The split scheme was 12% slow at Δt = τ/50 and up to 28% slow later, and it barely converged with Δt. Fix: **one implicit solve with both fluxes** (the sum is still a tridiagonal M-matrix), with two temperatures per cell: T_ee (the e-e part's energy flux on the implicit state is zero; inner root) and T* (ion consistency; outer root). Both are monotone 1D roots, using the shared bracket + Illinois + convex-combination helper.
1 cell, n = 10¹⁰, T_e0 = 1 keV, T_i0 = 0.2 keV, lnΛ = 20 (e-folding of T_e − T_i ≈ 25 s), to t = 75 s. Error = max |ΔT| / 0.8 keV against the Braginskii ODE:
| Δt [s] | 20 | 10 | 5 | 2.5 | 1.25 |
|---|---|---|---|---|---|
| combined, T_e | 5.7e-2 | 3.8e-2 | 2.3e-2 | 1.4e-2 | 1.0e-2 |
| split, T_e | 1.6e-1 | 1.3e-1 | 9.9e-2 | 7.6e-2 | 5.8e-2 |
- Combined: first order in Δt toward a ~0.5% floor. The floor is the p grid: the instantaneous rate is 0.975 / 0.985 / 0.988 × Braginskii at Δln p = 0.1 / 0.05 / 0.025, independent of Δt (the split scheme's rate drops from 0.98 to 0.88 as Δt goes from 10⁻³ to 0.5 s). The discrete Maxwellian's energy is also ~1.5×10⁻³ above 1.5nT.
- T* equals the final T_i to 10⁻¹⁵; the e-e part's energy residual is ≤ 10⁻¹³ (root tolerance).
- **Δt here vs real runs:** the large Δt (1–20 s) only probes the time discretization. In real runs Δt ≈ Δx/v_max ~ 10⁻⁴ s, so in the corona (τ_eq ~ 10–10³ s) e-i is non-stiff. It is stiff in the chromosphere and transition region (n ~ 10¹¹–10¹⁴, T ~ 10⁴–10⁵ K: τ_eq ~ μs–ms), and for the slow end of f at any density (the split-scheme failure persists at small Δt). Hence the stiff-limit check below.
- Stiff limit (one step of 10⁵ e-folding times): lands on the common temperature, T_i = T* = 0.6008 keV, with the electrons a discrete Maxwellian at T* (10⁻⁵); no overshoot (backward Euler in both species).
- Beam tail (20–300 keV): e-i takes 7×10⁻⁴ of what e-e takes from it with the model e-e rate (3.7×10⁻⁴ with the physical one, Test 14), ~m_e/m_p, as expected.
- Coupled shock (Test 11 setup, 200 cells, lnΛ = 20, streaming off, `ei = 1`): energy error 7×10⁻¹⁶; downstream T_e/T_i goes from 0.67 (no exchange) to 0.83 at t = 4 s, consistent with τ(T_e − T_i) ≈ 4 s at the downstream density. Collision cost ~1.4× (nested roots).
- e-i **pitch-angle** scattering: added in Test 13.

## Test 13: physical pitch-angle scattering, e-e + e-i (`test_pitch.py`, `Collisions.nuD_phys`)
**Why.** The ξ-scattering rate was the e-e model ν = ν₀v_T³/(v³ + v_T³), which is also used for energy relaxation. Against the physical deflection rates it is poor:
- vs Chandrasekhar e-e (ν_D^ee = A n_e[erf x − G(x)]/(p²v), A = 4πe⁴lnΛ) it is 0.1–0.6× at thermal energies (0.1–1 keV at T = 1 keV) and 1.9× too **large** at 300 keV (v³ instead of p²v);
- the missing e-i (Lorentz) part, ν_D^ei = A n_i/(p²v), is ≥ ν_D^ee everywhere: 1.6× at T, → 1× above ~20 keV.
**Change.** With ions present (`step_ei_b`, i.e. `cp.ei = True`) the ξ-scattering uses ν_D = ν_D^ee + ν_D^ei, with the field-electron T from the moment of f; without ions, ν_D^ee alone (since Test 14). Only the coefficient changes: the ξ-flux form (energy-neutral, isotropy an exact equilibrium, implicit) is unchanged.
**Results** (Maxwellian n = 10¹⁰, T = 1 keV, with a small P1 anisotropy; pure deflection makes ⟨ξ⟩ decay at exactly ν_D):
- measured decay rate = ν_D(p) to 2×10⁻⁵ over 0.05–500 keV for nξ = 8–64 (the residual is the backward-Euler νΔt; the discrete operator has P1 as an exact eigenvector); number and energy to round-off; an isotropic F unchanged (≤10⁻¹⁰ after a stiff Δt = 10 s step).
- new rate vs old model: ×14.8 at 0.27 keV, ×4.6 at 0.9, ×2.9 at 3, ×2.4 at 30, **×1.86 at 100 keV**, ×1.1 at 300 keV; the e-i share is 50% above ~10 keV.
- coupled shock (Test 11 setup, `ei = 1`): energy error 2×10⁻¹⁶; downstream T_e/T_i 0.82 (0.83 with the old ξ rate).
**Consequence for trapping (Test 2):** at 100 keV the physical scattering per bounce is ν_D t_b = 1.2% (n = 10¹⁰) and 0.12% (10⁹) for the bottle's t_b = 0.24 s, against 0.67% / 0.07% with the old model. The physical target is ~1.9× larger than assumed, which relaxes the requirement on the remap's numerical μ-diffusion (leak 1.4–2% per bounce) by the same factor; still not ≪ physical at 10⁹ or in low-density loop tops.

## Test 14: physical e-e energy relaxation (`test_drag.py`, `Collisions.D_ee`, now the default)
**Why.** Test 13 showed the model rate is poor as a deflection rate; it is also the coefficient of the e-e energy relaxation, which sets the **beam energy loss** (thick target, Stage-0 validation). Measured test-particle slowing-down with the model: 0.73× Spitzer at 3–10 keV, 0.76× at 30, 0.85× at 100, 1.10× at 300 keV.
**Change.** D_pp = A n_e G(x)/v (Rosenbluth coefficient for Maxwellian field electrons at the moment T; A = 4πe⁴lnΛ). The SG form is kept, so the discrete Jüttner equilibrium, number and exact energy (T root-find) are unchanged.
**A discretization finding.** With the physical D the loss was still short by ~1.1·Δln p above 30 keV (0.90× at Δln p = 0.1): in the tail the SG flux is upwind drag that moves a particle a whole cell down at a rate set by **face** quantities, while the cell's phase volume V_k uses the cell's p̄² > p_f². Non-relativistically the v-dependence of the drag cancels this; relativistically it doesn't. Fix: a face factor κ_f = D(v_{k+1}) (dε/dp)²_{k+1} Δp_c V_{k+1} / (p_f² D_f Δε²) (with the tail D ∝ v⁻³), phased in by 1 − B(Δε/T) so it only acts where the flux is upwind drag. Coefficient-only: equilibrium and conservation stay exact.
**Results**, ratio to Spitzer's test-particle loss (A n/(m v))[erf x − 4x e^{−x²}/√π]:
| T, Δln p | 3 keV | 10 keV | 30 keV | 100 keV | 300 keV |
|---|---|---|---|---|---|
| model rate (old), 1 keV, 0.05 | 0.728 | 0.729 | 0.760 | 0.851 | 1.100 |
| physical, no κ, 1 keV, 0.05 | 0.996 | 0.985 | 0.962 | 0.946 | 0.939 |
| physical + κ, 1 keV, 0.1 | 1.006 | 1.011 | 1.001 | 1.000 | 1.000 |
| physical + κ, 1 keV, 0.05 | 1.000 | 1.003 | 1.002 | 1.000 | 1.000 |
| physical + κ, 0.1 keV, 0.1 | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 |
(At E ≈ T the test-particle loss passes through zero, so the ratio is not meaningful there.)
**Regression** (physical rates everywhere): Test 1 still exact (Maxwellian unchanged to 4×10⁻¹³, number 4×10⁻¹⁶, energy 10⁻¹⁴, relaxes to the discrete Maxwellian); Tests 12 and 13 unchanged. Test 11 (`out_phys/`): W_eff with lnΛ = 2000 unchanged (0.143); with lnΛ = 20, 0.157 / 0.171 / 0.199 at 100 / 200 / 400 cells (model: 0.163 / 0.182 / 0.220). It's the same resolution-dependent trend, slightly weaker because the physical thermal deflection is faster, so less shock-made anisotropy survives to be collisionally converted to heat. With e-i on: T_e/T_i = 0.822, energy exact. Tests 1–11 as recorded above were run with `rates='model'`; that option reproduces them.

## Test 15: UGKS face flux for streaming, step 1 (`test_ugks.py`; `Coupled._stream_rhs(F, 2, dt, nuD)`, `cp.ugks = True`)
**Idea** (design_notes §3.4). Same kinetic equation and cell update; only what crosses a face changes, built from the statistics of flights between collisions. For each (speed, direction) bin, the face content averaged over the step is:
- never collided (probability e^(−ν_D t)): the upstream reconstruction traced back along the flight, A·F_up − vξ⟨t e^(−νt)⟩·slope (ν = 0: MUSCL–Hancock);
- collided: the even-in-direction spread f0 at the face, (1 − A)·f0_face, minus a tilt from the cell-to-cell slope of f0 over the mean flight since the last collision, vξ·C·∂f0/∂s (C → 1/ν when ν dt ≫ 1).
- A = (1 − e^(−x))/x, x = ν_D Δt; f0 is the same bin spread evenly in direction (not a Maxwellian).

**Three findings while building it (all fixed):**
1. **The flux must be applied once per step, not per Heun stage.** UGKS already integrates over the step (streaming plus the collisions during the flights). Recomputing it in the second Heun stage, with collisions still to come, let stage 1's undamped lean stream freely: diffusion came out exactly 1.5× too large ((D + 2D)/2). Now `step2` computes it once from the step-start state and both stages use it.
2. **Slow bins amplify the face jump.** The never-collided weight A ≈ 1/(ν dt) multiplies the jump between the left and right reconstructed face values; relative to the physical diffusion that error is ~Δx/(v dt). That's large for slow (collisional) bins, whose v dt ≪ Δx because the step is set by the fastest electrons (15% too diffusive at v dt = Δx/75). Fix: f0 is continuous at the face, so with weight 1 − e^(−ν dt) (the chance of colliding during the step) the even-spread part uses the face-centred value and the cell-to-cell slope. The **lean stays upwind**: it is real directional information. A first try that averaged the whole face state (lean included), or dropped the f0 slope term, was 23% too slow at λ/Δx = 0.1.
3. **Positivity at unresolved jumps.** Part of the face value is a face average, so a nearly empty cell next to a full one could be asked to send out more electrons in some direction than it holds (down to −1.2% at λ/Δx = 0.1–10). Fix: each (k, j) bin leaves a cell through one face only, so scale that face's flux by min(1, content / outflow). It's conservative and exactly positive, and only acts at such fronts. Against the exact diffusion of a top-hat at λ/Δx = 10⁻²–10⁻³ it doesn't hurt (max error 3–6% of the jump height after spreading ~1 cell, vs 4–12% without it).

**Results** (Lorentz gas: fixed-rate pitch-angle scattering, no E∥, no energy change; exact reference = the same discrete-ξ equation solved exactly for one cosine mode with mirror walls). Ratio of scheme decay to exact decay (1 = exact):
| λ/Δx | 10⁻⁴ | 10⁻³ | 10⁻² | 10⁻¹ | 1 | 10 | 10² |
|---|---|---|---|---|---|---|---|
| current upwind (MUSCL + Heun), fast bin | 1989 | 200 | 20.9 | 2.97 | 1.19 | 1.01 | 1.00 |
| UGKS, fast bin (v dt = 0.4 Δx), 32 cells | 0.999 | 0.999 | 0.999 | 0.999 | 0.997 | 0.991 | 1.001 |
| UGKS, fast bin, 64 cells | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0.998 | 0.998 |
| current upwind, slow bin (v dt = Δx/75) | 87 | 9.6 | 1.87 | 1.09 | 1.01 | 1.00 | 1.00 |
| UGKS, slow bin, 32 cells | 0.999 | 0.999 | 1.029 | 1.017 | 1.003 | 1.001 | 1.004 |
- ν = 0 reduces exactly (0.0 difference) to an independent MUSCL–Hancock implementation.
- Number per bin to round-off (≤ 4×10⁻¹⁶); energy follows (fixed labels).
- Positivity: a steep isotropic top-hat and a forward beam blob, at λ/Δx = 10⁻³–10⁶, fast and slow bins: the state is ≥ 0 everywhere (transients ≥ −10⁻²³, i.e. round-off).
- Coupled smoke test (Test 11 setup, streaming on, e-i on, 100 cells, 0.3 s): energy error ≤ 3×10⁻¹⁶ with UGKS; T_e/T_i 0.312 vs 0.313 with the old scheme (a mostly collisionless corona, as expected).
**Not done yet (next steps):** E∥ at faces (the collided electrons' ohmic drift in the face formula, E∥ chosen from face fluxes, exact E·J); then the chromosphere-to-corona conduction test against Spitzer–Härm, which also measures our collision model's conductivity.

## Test 16: E∥ as a potential step at faces, isothermal Boltzmann profile (`test_boltz.py`, `efield_face.py`) — partly passed

Fixed ions n_i ∝ e^{−3s/L} (factor 20 across 32 cells); electrons start as the exact Boltzmann state (same discrete Maxwellian, T = 1 keV, scaled by n_i). The field at each face makes the electron flux zero. Exact answer: nothing changes, and U = T ln(n_R/n_L) = −0.094 keV per face. 400 steps (≈ one thermal crossing of the box), streaming + e-e collisions (log: `out/log_boltz.txt`).

| case | λ/Δx at T | n_e − n_i | U vs Boltzmann | shape (ε < 8T) | T | min F |
|---|---|---|---|---|---|---|
| collisionless | ∞ | 2e-16 | 3% | **260%** | 0.4% | −8e-8 |
| weak | 150 | 2e-15 | 1.3% | 14% | 0.3% | −7e-8 |
| moderate | 1.5 | 1e-15 | 0.8% | 6% | 0.2% | −5e-8 |
| strong | 0.015 | 2e-15 | 0.3% | 0.4% | 5e-4 | ≥ 0 |
| very strong | 1.5e-4 | 1e-15 | 2e-5 | 5e-6 | 6e-7 | ≥ 0 |

- **Exact:** charge (n_e = n_i to round-off, every regime) and the field work (U × net crossing = 0 at every face, 1e-17).
- **Strong collisions: works.** This is the regime the face formula was built for (the chromosphere).
- **Weak collisions / collisionless: not yet.** The cause is the energy landing. A bin shifted by U lands as a point split between two bins. Where |U| is comparable to the bin width (here ε ≲ 0.5 keV, and the coarse tail), several source bins land in one target bin and their neighbours get nothing (aliasing). The removals mirror this, so some bins are over-drained. Nothing relaxes this without collisions, and it accumulates over many crossings.
- Three fixes were needed on the way (lessons 22–24).

## Test 17: how electrons land in energy after a step (`test_remap.py`, `FaceField(remap=...)`)

Four landing methods, all exact in number **and** energy per crossing: point (all electrons at the bin label, two-bin split), and three reconstructions (flat, linear in f, exponential = linear in log f). A reconstruction spreads the bin's electrons over its energy range, shifts the range by U, and shares it among the target bins it overlaps. An energy-exact "tilt" inside that landing set then fixes the energy. Where the tilt would go negative, the bin uses the two-bin split; this happens only for narrow low-energy bins landing inside one wide bin, where the split is fine. Two fixed states, U = −0.094 keV per face: Boltzmann (collisionless, weak, moderate) and a two-temperature f(H) (1 + 3 keV, collisionless). 400 steps; log `out/log_remap.txt`.

- **Reconstruction removes the comb.** Collisionless Boltzmann: worst bin 260% → 51%, all-electron error (L1) 1.8% → 1.2%, U error 3.3% → 1.4%. Two-temperature state: 250% → 51%, L1 1.3% → 0.9%.
- **Flat, linear and exp are nearly identical**, and weak/moderate collisions are unchanged by the landing method: the landing is no longer the limiting error. `exp` is the default (it matches the log-linear neighbour lookup and is positive).
- **What is left (two separate discretisation errors):**
  - *High energy (bins ≈ T wide):* our discrete Maxwellian is defined at the bin labels, while the landing integrates a profile over the bin. Converges with energy resolution: 3–8 keV error 16% → 6% → 0.8% for dlnp = 0.1, 0.05, 0.025. Largest in the wall cells (one face; in interior cells the two faces' errors cancel to ~1e-4 per step).
  - *Low energy (ε ≲ a few |U|):* the potential step across one cell is comparable to the electron's energy, which is under-resolved in space. It does not improve with finer energy bins, but does with finer cells (point landing: worst bin 3.9 → 2.6 → 0.85 for 16, 32, 64 cells). In a flare these electrons are the most collisional ones (ν ∝ v⁻³), and with strong collisions the state is exact (Test 16).
- Field work per face ≤ 3e-7 of W: from landings beyond the top of the energy grid only.

## Test 18: finer energy bins in the thermal tail (`test_tailgrid.py`, `MomentumGrid(fine=(E1, E2, dlnp_fine))`) — passed

The remaining high-energy error comes from bins as wide as T (lesson 26), so the bins are made finer only where that happens: dlnp = 0.025 between 1 and 20 keV, 0.1 elsewhere, with smooth ramps (neighbouring widths change by at most 17%). Collisions on this grid: the Maxwellian stays put; slowing-down within 0.2% of Spitzer for E ≥ 3T. Same states as Test 17, collisionless, 400 steps (log `out/log_tailgrid.txt`), worst cell |N/N₀ − 1| by band:

| state | grid | bins | < 0.3 keV | 0.3–1 | 1–3 | 3–8 keV | all (L1) |
|---|---|---|---|---|---|---|---|
| Boltzmann | coarse (0.1) | 39 | 16% | 1.7% | 2.2% | 7.1% | 1.2% |
| Boltzmann | **tail-refined** | 74 | 17% | 2.1% | **0.14%** | **0.27%** | 0.94% |
| Boltzmann | fine (0.025) | 153 | 40% | 7.8% | 1.4% | 0.32% | 1.3% |
| two-temperature | coarse | 39 | 17% | 1.3% | 0.77% | 0.59% | 0.91% |
| two-temperature | **tail-refined** | 74 | 17% | 2.1% | 0.37% | 0.20% | 0.82% |
| two-temperature | fine | 153 | 37% | 9.4% | 1.5% | 0.12% | 1.1% |

- **Tail refinement fixes the tail:** 3–8 keV error 26× smaller, at half the bins of the uniform fine grid.
- **Uniform fine bins are worse at low energy** (40% vs 16%): where the step U spans many bins, finer bins do not help, as in Test 17. The low-energy error is a spatial-resolution issue (ε ≲ 3|U|, collisional in a flare).
- In a flare run the fine range should cover the thermal tails present, about 1–20 T for the temperatures expected (e.g. 0.1–3 keV plasma → 0.3–50 keV); beam energies above that are fine with dlnp = 0.1 (power laws vary slowly across a log bin).

## Test 19: beam + return current with E∥ as face potential steps (`test_beam_face.py`) — passed at n0 = 1e10 and 1e9 (reservoir at s = 0)

Test 3's setup (10 Mm, ions at rest, 3×10¹⁷ cm⁻²s⁻¹ beam at 20–100 keV, δ = 4, T0 = 0.2 keV) with the new scheme: UGKS face flux, E∥ as potential steps at faces, physical e-e + e-i collisions, tail-refined grid from p = 0, 50 cells. **Open ends:** at s = 0 the ghost is a fixed reservoir (Maxwellian n0, T0 at rest) with the beam in place of its incoming > 10 keV part; at s = L the ghost copies the end cell, and the end faces carry a field too, so the net electron flux through every face, ends included, equals the plasma's (zero). Without the end-face field the end cell filled up (+4% in 80 steps). σ is measured with the same code (uniform plasma, imposed small current). With the momentum-conserving e-e operator (Test 20) and 30 collision times: σ = 2.20×10¹⁶ s⁻¹ (0.91 × Spitzer) at n0 = 10¹⁰ and 2.09×10¹⁶ (0.86) at 10⁹. The old operator's run (σ = 0.5 × Spitzer) is in `out/log_beam_face_nomomentum.txt` and the row "old e-e" below. Log `out/log_beam_face.txt`.

| n0 | λ/Δs | current (net/beam) | n_e − n0 | energy closure / step | field work | E∥ / (eΓ_beam/σ) | drop | beam ⟨ε⟩ in → out |
|---|---|---|---|---|---|---|---|---|
| 10¹⁰ | 0.3 | 4e-17 | 2e-14 | 1e-15 | −3e-10 of W | **0.96** (0.94–1.01) | 1.8 kV | 28.8 → 24.8 keV |
| 10⁹ | 2.7 | 4e-17 | 1e-14 | 1e-15 | −2e-10 of W | **0.99** (0.97–1.07) | 0.20 kV | 28.9 → 28.5 keV |
| 10¹⁰, old e-e | 0.3 | 4e-17 | 3e-15 | 1e-15 | −2e-9 of W | 0.97 (0.93–1.06) | 3.3 kV | 28.9 → 23.1 keV |
| 10⁹, old e-e | 2.7 | 4e-17 | 8e-15 | 1e-15 | −3e-10 of W | 1.01 (0.99–1.12) | 0.35 kV | 28.9 → 28.4 keV |

- **Exact in both cases:** current, charge (no φ correction needed), energy. The total field work is ~0 as it must be with no net current: the field moves energy from the beam to the return-current electrons face by face.
- **n0 = 10¹⁰: Ohm's law within ~4% on average** (heating raises σ locally). With momentum-conserving e-e, σ is 1.8× larger, so the return-current field, the potential drop and the beam's loss to it are all ~1.8× smaller (beam loses 4.0 keV instead of 5.8 keV over 10 Mm).
- **n0 = 10⁹: Ohm's law within ~1%** once the s = 0 boundary is a reservoir. The beam flux entering the loop is 1.000 of the injected flux at both densities.
- **Why a reservoir (diagnosed with `diag_beam_swing.py`, E∥ at every face every step):** with a ghost that copied cell 0 from the previous step, the end-face field at s = 0 flipped every step at n0 = 10⁹ (+1.68 / −0.26 ×10⁻⁹ statV/cm, a one-step-lagged feedback). The log sampled every 351 steps (odd), so it showed alternate phases as a "1.05 ↔ 1.68" swing. After ~0.6 s the flicker turned irregular, modulated the injected beam (0.79 → 0.93 of Fb) and that travelled into the loop at the beam speed, giving the earlier ratio 1.13. At n0 = 10¹⁰ collisions damped it and the results are unchanged. With the reservoir the step-to-step change is 1e-4 of the field. The injection-face field is ~2× the interior one: the reservoir electrons arrive at rest, so the return current starts in a one-face boundary layer. Old log: `out/log_beam_face_copyghost.txt`; time series `out/beam_swing.npz` (copy) and `out/beam_swing_reservoir.npz`.
- New in `efield_face.py`: open ends with end-face fields; a positivity limiter on the back-flows (at sharp edges, e.g. the beam's top energy, they could ask a bin for more than it holds; scaled together with their arrivals, so number and energy stay exact; inactive in smooth states, where results are unchanged to round-off).

## Test 20: momentum-conserving e-e collisions (`test_momentum.py`) — passed

**The problem:** e–e collisions conserve the electrons' total momentum, but the e–e operator relaxed each pitch column (energy step) and each speed shell (pitch step) toward a Maxwellian at rest, so it dragged the electron fluid like a second ion population. The code's conductivity was 0.51 × Spitzer.

**The fix** (`Collisions(momentum=True, mshape='nus')`, the default; item 6 in `collisions.py`): after each step, give back the e–e share of the momentum change with the shape h_kj = ν_s^ee(v_k) v_k N_k ⟨ξ⟩_j Δξ_j (N_k = electrons in speed shell k), the standard model field-particle term ∝ ν v∥ f_M. h is odd in ξ, so it adds no electrons and no energy: exact momentum by one linear scalar per cell, number and energy stay exact. The pitch step gives back only the e–e share ν_D^ee/ν_D of each speed row's loss; e–i collisions really remove momentum.

| check | result |
|---|---|
| electrons only, drifting Maxwellian, 40 steps of Δt = τ | momentum 1.000000 (was 2e-6 of P0); number, energy 1e-15 |
| with protons | momentum decays (at e–i rate only); number, energy 1e-15 |
| σ / Spitzer, old operator (25 / 50 cells) | 0.509 / 0.510 |
| σ / Spitzer, restoring shape ∝ ν_D^ee | 0.816 / 0.798 |
| σ / Spitzer, restoring shape ∝ ν_s^ee (default) | **0.922 / 0.903** |

- σ no longer depends on the cell size (λ_T/Δs = 0.1 and 0.2 agree within 2%), and the field is smooth (step-to-step scatter 1e-3).
- **Measure σ over 30 collision times, averaged over the last third.** With momentum conserved the current rings for about 12 τ before settling (a single-step sample, as before, gave nonsense values of up to 3× Spitzer).
- The remaining ~8% below Spitzer is the model operator's shape of the field-particle reaction (the restoring shape mattered by 12%: ν_s vs ν_D); the exact linearized e–e operator would close it. Not pursued.
- Log `out/log_momentum.txt` (25 cells; the 50-cell result is appended).

## Test 21: the face field in the coupled code (`Coupled.step2` with `cp.face = True`; `python test_coupled.py out face 2 100 1.0 16`) — passed

**What changed in the coupled step.** Before: Heun stages (fluid + electron advection with the fluid mass flux + streaming + paired exchange), then collisions, then a cell E∥ (efield.py), then the φ charge correction. Now with `cp.face = True`: Heun stages without streaming, then **one FaceField solve** (UGKS streaming with E∥ as potential steps at faces, net electron flux exactly zero through every face, walls closed), then collisions. No cell E∥, no φ. The electrons' energy change per cell (transport + field work) goes into Etot; the field work summed over faces is booked in `Ework` (round-off, since the net flux per face is zero). Electrons already move with the ions through the advection, so n_e = ρ/m_tot holds by construction. Needs a grid from p = 0.

**Hot spot (Test 5 setup), 100 cells, nξ = 16, 1 s, vs the old scheme (step2 + cell E∥ + φ):**
| | old (cell E∥ + φ) | face field |
|---|---|---|
| energy / mass | 3e-15 / 4e-16 | 1e-15 / 2e-16 |
| max \|n_e − n_i\|/n0 over run | 1e-15 (by φ) | **1e-14 (no φ)** |
| E∥ / (−∂P_e∥/∂s / en), 0.05–1 s (median, range over the gradient region) | 0.98–1.01 (0.95–1.05) | **1.00–1.01 (0.99–1.07 at 0.05 s, 0.994–0.998 at 1 s)** |
| T_e peak at 1 s | 0.443 keV | 0.447 keV (L1 difference 0.6%) |
| max\|u\| at 1 s | 12.0 km/s | 12.4 km/s |
| Δ ln s_i | [−3e-13, 3.3e-6] | [−2e-13, 3.9e-6] |
| time | 46 s | 1100 s |

**The slopes needed a new choice of potential step.** The MUSCL slopes compare a cell with its neighbour at equal total energy, so they need a potential step. Which one (`FaceField(slope_U=...)`):
| slope_U | hot spot: step-to-step E∥ jitter (cell 22 of 50) | hot spot: E∥ vs pressure estimate | beam n0 = 10¹⁰: E∥ / (eΓ/σ) |
|---|---|---|---|
| `lag` (previous step's solved U; was the default) | **22%**, sign flips; 2 / 3 passes per step: 34% / 51% | wild for t ≲ 0.25 s | 0.963 |
| `estimate` (local pressure-balance step T̄ ln(n_R/n_L) + T_R − T_L) | 0.8% | within 2% | **0.457** (wrong) |
| hybrid, unrelaxed (estimate + previous remainder U − estimate) | 7% | ±50% | — |
| **`hybrid` (default): estimate + remainder relaxed by 20% per step** | **0.9%** | **within 1% from 0.1 s** | **0.964**; at 10⁹: **0.994** (lag: 0.994) |
- `lag` is exact in any steady state but feeds the solved U back into the slopes; where T changes sharply between cells that map has gain > 1 (more passes make it worse), so it oscillates. The beam tests (near-uniform T) never showed it.
- `estimate` has no feedback, but where E∥ is not set by pressure (an Ohmic return current) the slopes compare neighbours at the wrong energy and carry a spurious current: half the field.
- `hybrid` takes the pressure part from the current state and lets the rest (Ohmic, thermoelectric) follow the solved field gradually: exact in any steady state, no oscillation. Isothermal Boltzmann (Test 16 setup, collisionless and strong collisions) gives identical U and L1 to `lag`.
- Test 19 with `hybrid` (logs `out_est/log_beam_face_hybrid*.txt`) reproduces the `lag` results: n0 = 10¹⁰ ratio 0.964 vs 0.963, drop 1.82 kV both; n0 = 10⁹ ratio 0.994 (0.970–1.067) and drop 0.20 kV, identical; energy, current, charge exact as before. The Test 19 table (run with `lag`) stands.
- The first ~0.01 s of the hot spot is still 16–30% above the pressure estimate at the steepest flank, while the hot electrons first stream out.

## Test 22: heat conduction vs Spitzer–Härm, collisional → nonlocal (`test_conduction.py`) — transport passes; two problems found

Setup: T = T0 + δT cos(πs/L) between two mirror walls (= periodic box, k = π/L), T0 = 1 keV, δT/T0 = 0.05, uniform n = 1e10, ions at rest (Z = 1), 32 cells, nξ = 16, Δln p = 0.1 refined ×4 over 1–20 keV, top 30 keV. Electrons only: FaceField (zero net flux at every face) + physical e-e energy + e-e/e-i pitch, momentum-conserving e-e. Measured: amplitude of the sin(πs/L) part of the heat flux and of E∥, time-averaged over the last 30%, vs k λ_e (λ_e = √(T/m) τ_e, Braginskii τ_e). References (Z = 1): κ_SH = 3.20 nTτ/m, E = −(1 + 0.71)∇T/e.

**The heat flux must be read from the face fluxes.** The energy that crosses each face in the face step (cumulative sum of each cell's energy change minus half the field work of its faces, zero at the walls) is the transported heat flux. The cell moment Σ F v ξ ε is not: with dt ≫ τ it came out negative (−20 × q_SH at dt = 55τ); with dt ≪ τ the two agree within ~1%.

Results, dt ≤ 0.2 τ (`out/cond_k/`, `out/log_conduction_results.txt`):

| k λ_e | 0.003 | 0.01 | 0.03 | 0.1 | 0.3 | 1 |
|---|---|---|---|---|---|---|
| dt / τ | 0.18 | 0.055 | 0.09 | 0.055 | 0.018 | 0.0055 |
| q / q_SH | 0.938 | 0.904 | 0.881 | 0.731 | 0.453 | 0.196 |
| E / E_Br | 0.905 | 0.926 | 0.917 | 0.887 | 0.796 | 0.642 |

Mass and energy to ~1e-12 over the run, net face flux ~1e-28 n v_T. In the local limit the 1D values sit on **this collision operator's own** coefficients (Test 23: κ = 0.91 κ_SH, E = 0.85 E_Br); the momentum balance per cell closes (E from U 0.873 E_Br = pressure 0.583 + friction 0.287). Nonlocal suppression sets in near k λ_e ≈ 0.03 and reaches 0.2 at k λ_e = 1. (A published comparison curve is not on the figure yet: the definitions of λ in the fits differ; to be checked against the original papers.)

**Problem 1 — long time steps.** With dt ≫ τ the UGKS face flux uses its built-in collisional limit, which relaxes the anisotropy with ν_D alone (no e-e momentum return, no e-e energy exchange): q/q_SH = 0.99 → 1.27 at k λ = 1e-3 (dt 0.55 → 5.5 τ), 1.20 → 2.18 at k λ = 1e-4 (dt 5.5 → 55 τ). All earlier tests had dt ≪ τ. In the chromosphere dt ≫ τ always, so this must be fixed before a stratified loop. (k λ = 1e-4 with dt = 0.55τ did not settle: cells 1000 λ wide with ν dt < 1 are in neither regime.)

**Problem 2 — the collision operator's coefficients** (Test 23): κ −9%, σ +9%, thermal force β 0.46 instead of 0.71.

Figure: `out/conduction.png` (`plot_conduction.py`). Earlier runs in `out/cond/` and `out/cond_dt/` printed E twice too large (projection bug, fixed); their q is right.

## Test 23: the Spitzer problem in one cell (`test_spitzer0d.py`) — harness exact; operator off in β

One uniform cell, Maxwellian f0, fixed drive −v ξ f0 [(x² − 3/2) ∇ln T + eE/T] (odd in ξ, so f0 keeps number and energy), stepped to steady state with the collision operator alone (implicit, so the steady state does not depend on dt). Two runs (gradient only; field only); zero flux fixes E.

| operator | σ (n e² τ/m) | β | κ (n T τ/m) |
|---|---|---|---|
| exact Z = 1 (Spitzer–Härm / Epperlein–Haines) | 1.96 | 0.71 | 3.20 |
| exact Lorentz gas (128/3π etc.) | 3.39 | 1.50 | 13.58 |
| code, Lorentz (e-i deflection only) | 3.35 | 1.496 | 13.35 |
| code, e-e + e-i, restore 'nus' (default) | 2.13 | 0.457 | 2.91 |
| code, e-e + e-i, restore 'nuD' | 1.95 | 0.468 | 3.00 |
| code, e-e + e-i, no momentum restore | 1.02 | 0.727 | 2.62 |

The harness reproduces the Lorentz gas to 1–2%. The real operator's error is the e-e momentum return: one fixed shape gives back the right total momentum (σ close) but to the wrong speeds, and the thermal force depends on which speeds carry the friction. Cure (not done): return the momentum lost by electrons of each speed to field electrons with the speed distribution the e-e collision integral itself gives (a speed-to-speed kernel, still odd in ξ, number/energy/momentum exact).

**The collision step is not dt-robust** (same test, dt = 0.5 / 5 / 50 τ):

| operator | dt = 0.5 τ | 5 τ | 50 τ |
|---|---|---|---|
| Lorentz (one implicit pitch solve) | σ 3.35, β 1.50, κ 13.4 | same | same |
| e-e + e-i, no momentum return | 1.02, 0.73, 2.62 | 1.09, 0.17, 1.93 | 1.14, −0.36, 0.52 |
| e-e + e-i, momentum return 'nus' | 2.13, 0.46, 2.91 | 5.39, 0.12, 2.22 | 36.3, 0.01, 0.31 |

Two causes: (1) the energy step and the pitch step are applied one after the other — with dt ≫ τ each finishes its own relaxation, and the split steady state is not that of the sum; (2) the momentum return is computed after the implicit pitch step from the momentum it removed — with dt ≫ τ that step removes nearly all the anisotropy, so the e-i friction per step is capped at the current momentum and the effective friction falls like 1/dt (σ ∝ dt). Fix: one implicit solve per cell for energy + pitch + momentum return together, (1 − dt C) F_new = F_old (the momentum return is low rank), so the steady state is C(F) = source for any dt.

## Test 24: the combined implicit collision step (`Collisions.step_implicit_b`) — dt-robust, passed

One backward-Euler step of the whole operator per cell, (I − Δt(E + P + M)) X = F, F_new = F + Δt(E + P + M)X in flux form. E = e-e energy relaxation (same SG coefficients as `energy_step_b`), P = pitch scattering e-e + e-i (as `pitch_step_b`), M = the e-e momentum return written as a rate (M X = −h (r·X)/(m·h): the momentum the e-e parts of E and P remove from X per second goes back with shape h). Coefficients are frozen at the start of the step, so each solve is linear: a banded LU (bandwidth n_ξ, 83 × 16 unknowns) plus one Sherman–Morrison correction for the rank-one M. The operator T is root-found per cell for exact energy, as before. Number exact (flux form), energy exact (root + convex combination), e-e momentum returned exactly.

0D Spitzer problem (`out/log_spitzer0d.txt`):

| step | dt = 0.5 τ | 5 τ | 50 τ |
|---|---|---|---|
| split (energy, pitch, return after each) | σ 2.13, β 0.46, κ 2.91 | 5.39, 0.12, 2.22 | 36.3, 0.01, 0.31 |
| combined implicit | σ 1.736, β 0.609, κ 2.843 | same | same |

The split step converges to the combined one as dt → 0 (σ 1.86 / 1.78 / 1.75 at dt = 0.15 / 0.05 / 0.015 τ; error ∝ dt), so **the combined values are this operator's true coefficients**, and the Test 23 "operator" row (and Test 20's σ = 0.92 Spitzer, dt ≈ 0.1 τ) carried splitting error. Against exact Z = 1 (1.96, 0.71, 3.20) the operator is **σ −11%, β −14%, κ −11%** — what remains is the momentum-return shape.

1D conduction with the combined step (`out/cond_impl/`, `out/log_conduction_implicit.txt`):

| k λ | dt / τ | q / q_SH | E / E_Br | operator's local value |
|---|---|---|---|---|
| 0.01 | 0.055 | 0.899 | 0.937 | 0.888 / 0.941 |
| 0.01 | 0.55 | 0.949 | 0.958 | |
| 0.001 | 0.55 | 0.981 | 0.954 | |
| 0.001 | 5.5 | 1.345 | 1.107 | |
| 0.0001 | 5.5 | 1.182 | 0.953 | |
| 0.0001 | 55 | 2.061 | 1.361 | |

With dt ≪ τ the 1D values sit on the operator's own (q 0.899 vs 0.888, E 0.937 vs 0.941). With dt ≳ τ the error that remains is the UGKS face flux (problem 1 of Test 22): its collisional limit still uses ν_D alone; it is +7% already at dt = 0.55 τ and 2× at 55 τ. Next: make the face flux's collisional limit use this same operator.

## Test 25: the face flux with the full collision operator (`FaceField.lean`, `Collisions.lean_solve`; `FACE=full COLL=implicit python test_conduction.py klam`) — dt-robust, passed

**Problem (Test 22, problem 1).** With dt ≳ τ most electrons crossing a face collide during the step, so the face formula, not the cell collision step, decides the heat flux. Its built-in collisional physics was pitch-angle scattering alone: the lean picked up during the step (free flight, weight E = ⟨t e^(−νt)⟩, plus collided, weight C) is −(E + C)·S = −(1 − A)·S/ν_D, with S = vξ ∂f₀/∂s (even-spread share) and A = ⟨e^(−ν_D t)⟩. That is a pitch-scattering-only gas, with no e-e energy exchange and no momentum return. q came out 1.34× at 5.5 τ and 2.06× at 55 τ, and the cell step could not repair it: whatever lean it builds is dropped at the next face (A ≈ 0).

**Fix: one substitution.** Replace −S/ν_D with the steady response of the full linear operator L = E + P + M (the one in `step_implicit_b`), L⁻¹S (first-order Chapman–Enskog: L G = S):

  lean = (1 − A) · L⁻¹ S,   implemented as the correction  Δ = (1 − A)[L⁻¹S + S/ν_D]  added to the existing face content.

- L is built from the face plasma (the average of the two cells, ions included). S is the equal-total-energy gradient (both directions' frames averaged), so it carries the field, the thermal force and the zero-current E.
- Δ is linear in U about the previous field, Q₀ + (U − U₀)Q₁. That costs two right-hand sides per face per step, solved once, and the per-face root-find for U is unchanged.
- `lean_solve`: L has the isotropic Maxwellian in its null space, so it solves (δ − L)X = −S with δ = 10⁻⁷ min ν_D and keeps only the part odd in ξ (S is odd), which removes the null direction exactly. One banded LU plus Sherman–Morrison per face, about 1 ms.
- `Collisions` was refactored: `_implicit_ops`, `_energy_coef`, `_rate` and `_band_solve` are shared by `step_implicit_b` and `lean_solve`. `step_implicit_b` still gives 1.736/0.609/2.843 to all digits.
- The UGKS structure is unchanged: same continuous cell-to-cell gradient, same A, P and E weights and survival correction, computed once per step, same positivity limits, flux form. The well-balanced property holds: a Boltzmann profile has zero equal-total-energy gradient, so Δ = 0.
- Limits:
  - Pitch-only L: Δ = 0 at every dt, up to the discrete-ξ vs continuum difference. Test 15 (`Coupled._stream_rhs`) does not go through this code.
  - dt ≫ τ: lean → L⁻¹S, plus the never-collided A·F_up.
  - dt ≪ τ: Δ = O(ν dt) on a term that is itself O(ν dt).
- **First version used the collided weight c_t alone** (replacing only the C term). It gave 1.14 at 55 τ: c_t approaches 1 only as 1 − 2/x, and the heat carriers have ν dt ≈ 2.5 there (c_t = 0.35, 1 − A = 0.63). The free-flight term must be included, since both come from the same flight statistics.

`lean_solve` alone gives the 0D coefficients σ 1.739, β 0.609, κ 2.849 (frozen T; the time-stepped value is 1.736/0.609/2.843) and, for the Lorentz gas, 3.347/1.496/13.35.

**1D conduction**, q/q_SH and E/E_Br (operator's own: 0.888, 0.941; Lorentz operator 4.17, 1.460). Logs in `out/cond_ff/`.

| k λ | dt / τ | before (split, ν_D lean) | after: q/q_SH | after: E/E_Br |
|---|---|---|---|---|
| 0.1 | 0.055 | 0.731 | 0.720 | 0.897 |
| 1e-2 | 0.055 | 0.904 | 0.894 | 0.935 |
| 1e-2 | 0.55 | 0.949 | **0.888** | 0.937 |
| 1e-3 | 0.55 | 0.981 | 0.919 | 0.934 |
| 1e-3 | 5.5 | 1.345 | **0.892** | 0.938 |
| 1e-4 | 5.5 | 1.182 | (0.75, not settled: 37 steps, ±7%) | |
| 1e-4 | 55 | 2.061 | **0.890** | 0.938 |
| Lorentz 1e-3 | 5.5 | | 4.140 | 1.446 |
| Lorentz 1e-4 | 55 | | 4.171 | 1.457 |

Number and energy are exact (energy drift ≈ 10⁻¹⁴); the net face flux is at round-off. Panel c of `out/conduction.png` shows before and after.

**Still open.**
- At dt ≈ τ (+3.5% at k λ = 1e-3, dt = 0.55 τ) the free/collided split still uses ν_D, while the lean decays under L.
- k λ = 1e-4 at 5.5 τ (cells 1000 λ wide, ν dt ≈ 0.3 for the heat carriers) did not settle in 200 τ. The Lorentz run at k λ = 1e-2, 0.55 τ is unsteady too, as it was before the change.
- The operator's own −11% (momentum-return shape) remains. The faces will pick up its fix automatically, since they use the same L.
- Not yet the default anywhere: `ff.lean = dict(col=col, ni=ni)` switches it on.

## Test 26: exact field-particle e-e kernel (`Collisions(mshape='kernel')`; `MSHAPE=kernel FACE=full COLL=implicit python test_conduction.py klam`) — passed

**Problem.** The collision operator itself was 11% low in κ (2.84 vs 3.20) and β was 0.61 vs 0.71. The cause was the momentum given back by e-e collisions. When a fast electron is slowed by thermal electrons, the thermal electrons pick up its momentum. The old model returned that momentum with a fixed shape h ∝ ν_s v f_M ξ ("nus" shape): the right total, but spread over speeds in an assumed way. The true spread depends on f₁ itself: who loses the momentum decides who gets it.

**Fix: the exact linearised field-particle term.** For a small anisotropy f₁ on a Maxwellian background, the e-e operator has two parts. The test-particle part (f₁ scattered and slowed by f_M) was already exact. The field-particle part (f_M reacting to f₁) is, from the Rosenbluth potentials,

  C_field = Γ f_M [ 4π f₁ − H₁/v_t² + (2/v_t⁴) v_i v_j ∂_ij G₁ ],   Γ = 4π e⁴ lnΛ / m²,  v_t² = 2T/m.

For f₁ = F(v) ξ the potentials reduce to 1D integrals over speed:

  H₁ = (8π/3)(I₃/v² + v J₀) ξ,   v² g″ = (8π/5)(I₅/v² + v³ J₀) ξ,   I_n = ∫₀^v F v′ⁿ dv′,  J₀ = ∫_v^∞ F dv′.

So every speed bin is coupled to every other speed bin, but only through three running integrals (I₃, I₅, J₀). No new physics, no free parameter.

**Discretisation.**
- F per speed bin from the first Legendre moment of the content, a_k = Σ_j X_kj ξ_j. The running integrals are trapezoid recurrences: I₃_k = I₃_{k−1} + (a_{k−1} v_{k−1} + a_k v_k)/2 · c, I₅ likewise with v³, J₀ downward.
- The resulting R_kj is put back in pitch with the weight ξ_j Δξ_j/2, so it is odd in ξ: no number, no energy (pure P₁).
- The discrete kernel returns 99.96% of the test-part momentum loss. The last 0.04% is returned with the nus shape (one scalar per cell), so e-e momentum is exact to round-off.

**Implicit solve.** A dense K×K block made the step slow (rank-84 Woodbury, 1 s/step; the SVD showed it is not low rank). Instead the three running integrals are added as unknowns per speed bin, [X_k (J values), I₃_k, I₅_k, J₀_k]. Each recurrence couples only neighbouring bins, so the augmented system is banded (bandwidth ≈ 2J + 3). One `solve_banded` per cell plus Sherman–Morrison for the momentum fix. Row and column equilibration are needed (the I and J rows are many orders of magnitude apart; without it `lean_solve` gave nonsense). Cost 0.37 s vs 0.09 s per step for the nus shape (83 × 16 grid, 32 cells), ~5× wall time in the 1D runs. The face lean (Test 25) uses the same L, so it gets the kernel automatically.

**0D (`test_spitzer0d.py`, 83 × 16).** Reference Z = 1 (Epperlein–Haines): σ 1.96, β 0.71, κ 3.20.

| operator | σ | β | κ |
|---|---|---|---|
| nus shape (before) | 1.736 | 0.609 | 2.843 |
| **field-particle kernel** | **1.952** | **0.702** | **3.144** |
| kernel, 83 × 32 (frozen T) | 1.968 | 0.702 | 3.168 |
| kernel, 347 × 32 (frozen T) | 1.969 | 0.702 | 3.171 |

Identical at dt = 0.5, 5, 50 τ. The remaining −1–2% in κ converges with pitch resolution (κ 3.144 → 3.171 going from 16 to 32 ξ cells); the test-particle part gives the same 1.2% residual on a shifted Maxwellian, so it is not the kernel.

**1D conduction** (combined step + full face lean, `out/cond_kern/`):

| k λ | dt / τ | q/q_SH | E/E_Br | Test 25 (nus): q |
|---|---|---|---|---|
| 1e-4 | 55 | **0.985** | 0.992 | 0.890 |
| 1e-3 | 5.5 | **0.986** | 0.993 | 0.892 |
| 1e-2 | 0.55 | **0.982** | 0.991 | 0.888 |
| 1e-2 | 0.055 | **0.988** | 0.989 | 0.894 |
| 0.1 | 0.055 | 0.804 | 0.949 | 0.720 |
| 0.3 | 0.018 | 0.509 | 0.841 | (0.453, split) |
| 1 | 0.0055 | 0.223 | 0.660 | (0.196, split) |

The kernel operator's local values are 0.983 (q) and 0.995 (E). The collisional end now sits on Spitzer–Härm to 1.5%, at any dt from 0.055 τ to 55 τ, with exact number and energy. The nonlocal suppression is less strong than before (0.80 vs 0.72 at k λ = 0.1), as expected: the old operator was already 11% low locally. The +3.5% at dt ≈ τ seen in Test 25 is gone (0.982 at 0.55 τ). `out/conduction.png` panels a–c show the kernel runs.

**Still open (then).** Not the default yet (`mshape='kernel'`, `step_implicit_b`, `ff.lean`); made the default in Test 27. The split path (`energy_step_b` + `pitch_step_b`) still uses the nus shape. e-i energy exchange is not inside the implicit step.

## Test 27: the new physics becomes the default (`Coupled`, `Collisions`; `out/defaults/run_all.sh`) — passed

**What changed.** The fixes of Tests 24–26 are now the defaults everywhere. The old path stays available as `cp.legacy()` (env `LEGACY=1` in the test scripts).
| | before (legacy) | default now |
|---|---|---|
| collision step | split: e-e energy, then pitch, momentum returned after | `step_implicit_b`: one implicit solve per cell |
| e-e momentum return | fixed shape h ∝ ν_s v f_M ξ (`mshape='nus'`) | exact field-particle kernel (`mshape='kernel'`) |
| ions in the coupled code | none (`ei = False`: no e-i deflection, no e-i energy exchange) | e-i deflection + e-i energy exchange (`ei = True`) |
| face lean (Test 25) | ν_D only | full operator (`face_lean = True`) |
The split steps (`energy_step_b`, `pitch_step_b`) still use the nus shape, since the kernel only exists inside the implicit solve.

**e-i energy exchange inside the implicit step.** `step_implicit_b(F, dt, ni, eps_i)` now carries the Test 12 e-i p-flux (towards the ion temperature T*) in the same matrix as e-e energy, pitch and the kernel. Two nested roots, as in Test 12: inner T_ee (the e-e part keeps W_e exact), outer T* = T_i0 − ΔW_e/(1.5 n_i). The momentum rate uses the e-e coefficients only (e-i energy exchange is not an e-e momentum source). Test 12 with the new step reproduces the combined e-e + e-i solver of Test 12 to every printed digit: errors 5.70e-2 … 1.00e-2 at Δt = 20 … 1.25 s, stiff limit T_e = 0.601692, T_i = 0.600775, energy error 0.

**Speed.** The kernel step was ~100× slower than the split step on the beam test. Two fixes:
- *Warm-start root.* The previous step's ratio T/T_ν gives a guess; the bracket starts at ±2×10⁻⁵ around it and widens ×8 on the side that fails. Energy is still exact by the convex combination of the two bracket solutions. 2 solves per cell-step without ions, 6–10 with ions (two nested roots).
- *Sparsity pattern cached* (shapes, permutation, band indices), only the values rebuilt each call.

**Two bugs found by the regression runs.**
1. *The kernel system was nearly singular on most grids.* Its coupling coefficients span ~40 decades (k₅ ~ 10⁻²⁸ to k_J ~ 10¹³). One row-then-column scaling (Test 26) left cond ~ 5×10¹⁸ except on the Test 26 and beam grids, which happened to be fine; elsewhere a Maxwellian came back wrong by 30–100% and the shock, hot-spot and e-i runs crashed. Fix: **Ruiz equilibration** (iterated row and column scaling until every row and column max is ~1), cached per cell and dt. Maxwellian fixed point now 10⁻¹⁴ on every grid. The Test 26 numbers are unchanged (their grid was not affected).
2. *The kernel's background included the beam.* The field-particle term linearises around a Maxwellian f_M, but the code used the cell's actual speed distribution N(v) for f_M. With a beam in N, part of the momentum the beam loses to drag was handed back to the beam itself: the beam flux at the first cell came out at 1.31× the injected flux, and E∥ rose to 1.68 × eΓ/σ. Fix: f_M is the cell's discrete Maxwellian with the same n and W (also used for the rank-one momentum cleanup). 0D values unchanged (the background there is Maxwellian).

**Regression** (`out/defaults/`, logs of the runs before bug 2 in `out/defaults/pre_bgfix/`):
| test | before (legacy) | default now |
|---|---|---|
| 0D Spitzer σ / β / κ (`test_spitzer0d.py`) | 1.736 / 0.609 / 2.843 | 1.952 / 0.702 / 3.144 |
| Test 12 e-i relaxation, Δt = 20 s, T_e error | 5.70e-2 (combined solver) | 5.70e-2 |
| Test 11 shock, e-i on: T_e/T_i, W_eff, r | 0.8227, 0.3412, 2.7156 | 0.8234, 0.3418, 2.7157 |
| Test 19 beam, σ / Spitzer at n0 = 10¹⁰ / 10⁹ | 0.91 / 0.86 | **1.00 / 0.96** |
| Test 19 E∥ / (eΓ_beam/σ), n0 = 10¹⁰ | 0.963 (0.941–1.007) | 0.949 (0.930–0.996) |
| Test 19 E∥ / (eΓ_beam/σ), n0 = 10⁹ | 0.994 (0.970–1.067) | 0.992 (0.959–1.078) |
| Test 19 drop along the loop, 10¹⁰ / 10⁹ | 1.81 / 0.20 kV | 1.65 / 0.18 kV |
| Test 19 current / charge / energy closure | 4e-17 / 2e-14 / 1e-15 | 4e-17 / 2e-15 / 1.5e-15 |
| Test 21 hot spot, energy / mass, 1 s | 1e-15 / 2e-16 | 7e-16 / 4e-16 |
| Test 21 E∥ / (−∂P_e∥/∂s / en) | 1.00–1.01 | **1.68–1.73** (see below) |
| Test 21 T_e peak / max\|u\| / T_i max, 1 s | 0.447 keV / 12.4 km/s / 0.2006 keV | 0.464 keV / 15.5 km/s / 0.216 keV |
| Test 26 conduction, k λ = 10⁻² / 10⁻³ (q/q_SH, E/E_Br) | 0.9816, 0.9914 / 0.9859, 0.9925 | identical |
| wall time: hot spot / beam 10⁹ | 1100 s / 1790 s | 4200 s / 3980 s |
- **Hot spot: E∥ now includes the thermal force.** The old coupled default had no ions at all, so nothing took momentum from the electrons and E∥ had to equal −∂P_e∥/∂s/(en) exactly. With e-i collisions the electrons also feel the friction of the heat-flux-carrying distribution, and the field rises by the thermal force. The excess E∥ + ∂P_e∥/∂s/(en) divided by Braginskii's −0.71 ∂T_e/∂s / e: median 0.86 at 0.05 s, 0.91 at 0.25 s, **0.97 at 1 s** over the gradient region (λ_e/w ~ 0.2–0.7, so somewhat nonlocal early, as expected). The hotter peak and faster flow follow: e-i collisions lower the conductivity, and the thermal force pushes the plasma.
- Beam: the conductivity now matches Spitzer (the old 9–14% deficit was the nus shape's σ, Test 23), and the Ohm check passes against that σ.

## Test 28: collisional thick target and its HXR (`test_thick_target.py`, `out/thick_run.sh`, figure `out/thick_target.png`) — passed, with a known bin-width bias

**Setup.** Half loop of 2×10⁹ cm, reflecting at both ends (a symmetric loop: every electron stays in the target). Fixed background: n = 10¹⁰ cm⁻³ in the corona to s = 10⁹ cm, then rising with scale height 10⁸ cm to 2×10¹⁴ at the footpoint (column 2×10²² cm⁻²); uniform T = 0.1 keV; ions at rest. A power-law beam (δ = 4, 20–400 keV, 10¹⁵ cm⁻² s⁻¹, weak so the problem is linear) enters at the top in the most field-aligned ξ cell. Test-particle form: only G = F − F_background streams (MUSCL-MC + SSP-RK2, exact reflection at the walls); collisions act on F_background + G with the default operator (combined implicit step, kernel, e-i deflection). 100 cells, 16 ξ cells, 0.3 s (steady by 0.2 s).

**References.**
- *Brown 1971:* in steady state the target-integrated electron flux spectrum is ⟨nVF⟩(E) = ∫ n v f ds = Ṅ(>E) / |dE/dN|, with |dE/dN| = 4πe⁴lnΛ/(m v²) (e-e cold-target loss, relativistic v; warm factor included). This holds whatever the pitch scattering, geometry or density profile, as long as every electron stops. The HXR spectrum is I(ε) = ∫ Q(ε, E) ⟨nVF⟩(E) dE (photons s⁻¹ keV⁻¹ per cm² of footpoint; non-relativistic Bethe–Heitler, also Kramers).
- *Cold target, no scattering:* E(N) from the same loss rate along the path N/μ₀; beam energy flux (E > 2 keV) vs column depth.

**Results** (`out/thick/`):
| run | ⟨nVF⟩ / Brown | HXR / Brown (25–150 keV) | photon index γ (Brown) | depth where the beam energy flux is halved / cold target |
|---|---|---|---|---|
| δ 4, Δln p 0.1, scattering | 1.226 | 1.246 | 3.499 (3.528) | — (scattering: 7.97e19 cm⁻², shallower) |
| δ 4, Δln p 0.1, no scattering | 1.228 | 1.247 | 3.500 (3.528) | 1.10 |
| same, 200 cells | 1.228 | 1.247 | 3.500 (3.528) | 1.09 |
| δ 4, Δln p 0.025, scattering | 1.049 | 1.052 | 3.520 (3.528) | — |
| δ 4, Δln p 0.025, no scattering | 1.050 | 1.053 | 3.520 (3.528) | 1.04 |
| δ 6, Δln p 0.1, scattering | 1.454 | 1.513 | 5.287 (5.275) | — |
(split legacy collisions, δ 4: 1.227 / 1.104 / 1.049 at Δln p = 0.1 / 0.05 / 0.025.)
- **Passes:** the spectral shape: γ within 0.03 of Brown on every grid (Kramers: 3.366 vs 3.382). Brown's independence of scattering holds to 0.2% (1.226 vs 1.228), and of the collision step (legacy split vs kernel, 0.1%). Electron number in the target to 10⁻⁸; F ≥ 0 (min F/n −10⁻¹⁷ in round-off). Scattering stops the beam higher, as expected.
- **Known numerical effect: the absolute level is biased by the energy-bin width.** The drag rate is exact at each bin label (Test 14: 1.000), but in the beam range the energy flux is upwind (Scharfetter–Gummel with Δε ≫ T), so a bin's content is set by the flux through its *lower* edge: slowing-down electrons are counted about half a bin too high in energy. For a falling spectrum this raises the bin contents by ≈ (δ − 1) Δln p × 0.75–0.9 (first order: 22.7% / 10.4% / 4.9% at Δln p = 0.1 / 0.05 / 0.025), and the HXR with them; the no-scattering beam stops ~10% too deep at Δln p = 0.1. Spatial resolution does not matter (200 cells identical).
- **Size, in context:** at the standard grid +25% (δ = 4) to +50% (δ = 6) in HXR flux, i.e. in the electron flux inferred from it; comparable to instrument calibration and albedo, much smaller than the low-energy-cutoff uncertainty of thick-target energetics; γ is right. Left as a known effect (decision 2026-12-01). Reduce it when absolute numbers matter: finer bins over the beam range (5% at Δln p = 0.025), or a second-order drag flux in the tail (not done), or a consistent emissivity in the HXR post-processing (not done).

**A solver bug found on the fine grid: the kernel's augmented banded system is ill-conditioned.** The Δln p = 0.025 run with scattering crashed at 0.09 s with a singular matrix in the kernel solve. Diagnosis:
- The discrete operator is fine: no eigenvalue of L has a positive real part (all grids, with and without ions), and cond(I − dt L) ~ 10⁶–10⁷ at dt = 100τ.
- The augmented system [X, I₃, I₅, J₀] has cond ~ 10²⁹–10³³ even after Ruiz scaling (converged; more iterations do not help). The running integrals span ~45 decades and the field-particle terms nearly cancel the test-particle momentum loss (momentum conservation), so elimination along the recurrence chain loses all digits. The banded LU is backward stable (5×10⁻¹⁷) but its answer can be wrong by O(1).
- On the standard grid (Δln p = 0.1, K = 106) it happened to stay accurate: band LU and SuperLU agree to 10⁻¹² for n = 10¹⁰–10¹⁵ and dt/τ up to 10⁴. With Δln p = 0.05 or finer (K ≥ 165) they disagree by 100–200% at dt/τ ≥ 100, at every density. The wrong step then grew over a few steps (a perturbation of 10⁻⁶ came out 10¹¹ larger) until a cell went negative. The error direction: an l = 1 distortion of the thermal core near 3T with the integrals shifted by a constant above it — the momentum-return direction.
- **Fix:** GMRES in speed space on the physical operator (I − dt(E + P + R)), applied matrix-free with the running integrals as cumulative sums, right-preconditioned by the augmented band LU (factored once, `dgbtrf`/`dgbtrs`). Standard grid: 1 iteration, results identical. Fine grids in dense plasma: 2–4 iterations, stable. Conservation does not depend on the solve (flux form, T root, rank-one momentum fix). Regression after the fix (`out/defaults/gmres/`): 0D σ 1.952, β 0.702, κ 3.144 at dt = 0.5–50 τ; Test 12 identical; conduction k λ = 10⁻² q/q_SH 0.9816, E/E_Br 0.9914; Test 19 n0 = 10¹⁰ σ 1.00 × Spitzer, Ohm 0.949, beam flux 1.001 — all as before. Tests 11 and 21 not rerun (standard grid, where the solve is unchanged to 10⁻¹³).
- (A first guess, a stale cached Ruiz scaling, was tested and ruled out: the failure was identical with a recompute check.)

## Test 29: Ohm consistency for the tier-1/tier-2 interface (`ohm_capture.py`, `ohm_check.py`, `out/ohm/`) — the interface rule passes

Question: at a face between a tier-2 cell (full f) and a tier-1 cell (6 moments), is E∥ right if the tier-1 side's electrons come from the Grad reconstruction f_G, and how far is the tier-1 Ohm's law from the kinetic E∥? Method: save the face E∥ problems of real runs, re-solve them with f replaced by f_G in every cell ("all f_G") or in every other cell (every face an interface face), and evaluate the tier-1 Ohm's law U = [ΔP∥ − R∥Δs]/n at each face. R∥ in the q-form R = (m/τ)[c_Γ Γ + c_Q Q/T] (the decided form) and the ∇T form, with c_Γ, c_Q from 0D drive runs of the same grid's operator (standard grid: σ 1.943, β 0.703, κ 3.172; c_Γ −1.224, c_Q 0.221, Onsager-consistent). Re-solving with the real f reproduces the run's U to 10⁻¹⁴.

Errors in U, relative to max|U| of the run (or to the local value where stated):

| case | all f_G | interface faces | Ohm q-form | Ohm ∇T form |
|---|---|---|---|---|
| Test 19, n0 = 10¹⁰, interior | 0.5% | 0.8% | 2.7% (mean 0.975) | 1.7% |
| Test 19, n0 = 10⁹, interior | 0.4% | 2.5% | 2.9% (mean 0.975) | 0.8% |
| Test 19, end faces (open boundaries) | — | — | 8% / 19% | — |
| hot spot n = 10¹¹ (collisional), q̂ < 0.002 | exact | exact | — | — |
| hot spot n = 10¹¹, front foot q̂ ≈ 0.01 (local U) | 0.3% | 3% | R ×1.8–2.0 | R ×0.86–0.97 |
| hot spot n = 10¹¹, steep front q̂ 0.04–0.06 (local U) | 1–6% | 2–7% | R ×0.6–1.6 | R ×0.8–1.1 |
| Test 21 (n = 10¹⁰, non-local), t = 0.25 s, q̂ < 0.05 | ≤ 1.2% | ≤ 6.6% | ≤ 11% | ≤ 4% |
| Test 21, far-field preheat (q̂ 0.001–0.01) | — | U off by ~100% of its (tiny) local value | R ×6 | R ×0.1 |

- **The interface rule is sound:** where the plasma is local, f_G stands in for the tier-1 side and the kinetic root gives the right E∥ (exact in collisional plasma, 1–2.5% at q̂ ≲ 0.05).
- **Return current:** tier-1 Ohm's law is 2.5% low at both densities: the beam's drag on the thermal electrons is not in tier 1 (in the design the beam is tier 2).
- **Thermal force at a conduction front:** fed the kinetic q, the q-form overshoots ×2 at the cold foot (q there is preheat by fast, non-local electrons; the thermal force comes from slower electrons and follows ∇T). Tier 1's own q cannot carry preheat, so the fair test of the q-form is tier 1 against itself (Stage 1). Kept.
- **Switching:** preheat has small q̂ but a tail tier 1 cannot hold; the trigger needs a tail measure, not only q̂.
- Short collisional case: `N0=1e11 SNAPS=0.02,0.03,0.04 TEND=0.04 python ohm_capture.py t21 out/ohm/n11` (~2 min), then `python ohm_check.py out/ohm/n11`.

**Speed-up (same day).** `Collisions._root2d`: the e-e (T_ee) and e-i (T*) roots together — both residuals are linear in the solution, so three solves near the warm start and an exact 3-point combination zero both (7 instead of 13.5 solves per cell per step in a transient). Face E∥ root: bracket widened ×4 and only on the failing side. Test 21: 2.68 → 1.84 s/step; equal to the previous code to 5×10⁻⁵ in E∥ after 79 steps, energy exact. (Test 21 differs from the saved `out/defaults` run by 0.66% in E∥ at 0.05 s; that predates the speed-up: Test 21 was not rerun after the GMRES change of Test 28.)

## Lessons so far (1D tests + shock tests)
1. **Exact conservation with implicit operators:** solve implicitly, then re-apply the result as a flux divergence → telescoping, round-off number conservation. Exact energy for self-collisions via a scalar root-find on the operator temperature.
2. **Exponential fitting (Scharfetter–Gummel) is essential in p:** in the tail Δε/T reaches 10²–10³ per cell. It gives an exact discrete Jüttner equilibrium, reduces to upwind drag in the tail, and never overflows.
3. **Fixed energy labels per p cell** (p²-weighted averages) make the energy ledger exact by construction.
4. **Implicit collisions at Δt ≫ the thermal collision time are stable and positive** (M-matrix).
5. **The face remap beats ξ-advection** 5–8× in trapping, and removes the ξ-CFL limit (ξ cells near ±1 are tiny: 16× smaller Δt at nξ = 64). Its residual leak is μ-diffusion from the piecewise-constant remap, not spatial diffusion.
6. **Liouville consistency:** with the remap, the flux uses the source-cell ξ, so the consistent area is the source-cell area 1/B_c. Negligible effect here, kept for consistency.
12. **Second-order streaming is a large win:** ~8–11× smaller charge error and φ correction; second order at 100 cells beats first order at 400 cells in accuracy at ~8× less cost; removes first-order numerical conduction. The ion partition error is a separate (fluid-side) issue.
11. **Where the correction acts matters.** A face-based E∥ (option B) makes charge exact but converts the streaming scheme's numerical diffusion into a spurious cell current, field work and E∥. A cell-based E∥ plus a transport-only φ (A+φ) keeps the physical fields clean. Keep A+φ.
10. **Coupling works:** fluid + kinetic electrons with exact total energy and mass. Electrons advected with the fluid mass flux track the ions, except for the streaming mismatch that φ removes (up to 3% with strong nonlocal heat flux, so φ is required). The partition error between electron compression and fluid pressure work is ~10⁻⁴ in ion entropy.
9. **The φ correction works as designed:** round-off quasi-neutrality, pure transport, no change to the physics. It hides boundary errors rather than fixing them, so its magnitude is a useful diagnostic.
8. **E∥ as a multiplier works**: exact constraint per cell, exact energy accounting, correct return-current physics. Boundaries must be quasi-neutral: an open (extrapolating) boundary works. The cell-versus-face current mismatch is real but small (≤6×10⁻⁵ density drift in 0.5 s); the φ / face-flux treatment is still needed for long runs.
7. **Anisotropy at shocks** (`tests/aniso_shock_1d.py`): the outcome depends on the scheme (not on resolution) for P∥ and Δ, but not for χ. P∥ (the SWMF variable) gives extreme mirror-side states. Limiters are mandatory (quasi-parallel shocks become firehose-ill-posed).
13. **Partitions are exact only if every exchange term is paired.** The electron-pressure force, the electron compression and the total-energy flux must share face quantities (discrete product rule: arithmetic means of P̃ and u\*, energy flux ½(P̃_i u\*_{i+1} + P̃_{i+1} u\*_i), time-centred u\*). Define the force's pressure as the energy response of the compression operator (P̃ = −ΔW/(DΔt)). Then the ions receive exactly nothing from the exchange, and the ion entropy only increases. Numerical mass diffusion must transport electrons, not compress them.
14. **Second order everywhere in the transport, with the exchange paired inside each RK stage**, brings the ion partition error to ~10⁻⁶ (positive, converging). The only non-exact piece is the Heun-average kinetic-energy defect, which is ≥ 0 by convexity (an entropy-consistent sign) and ~10⁻⁸ in size.
15. **Silent solver failure becomes a hidden partition error.** With ε_i from subtraction, any operator that should conserve electron energy but doesn't (an unconverged root-find) shifts energy between species while the total stays exact. Every exactness claim needs a per-operator check, not just the global energy. Root-finds must be bracketed, with an exact finish (convex combination).
16. **Shocks decide the e/i split through discretization**, in both tiers: ~10–11% (fluid electrons, depends on the limiter) and ~14% (kinetic, isotropic limit) of the shock heat goes to electrons uncontrolled. In 1D field-aligned geometry with realistic collisions it also depends on resolution (ramp-width-dependent isotropization heating, with a collisionless limit of 67%). The SWMF-style W split, verified in the fluid test, turns it into a parameter; tier 2 needs the kinetic version at detected shocks.
17. **Stiff exchange terms that depend on the slow end of f must be solved together with what keeps that end in shape.** The e-i rate is set by ⟨1/v⟩ and f(p→0); a split e-i step saturates there and loses 10–30% of the exchange, nearly independent of Δt. One implicit solve with both fluxes and one temperature per process (each an exact scalar root) fixes it.
18. **Check model coefficients against the physical rates they stand for.** The model e-e rate was fine for what it was tested on (exact equilibrium, conservation), but as a deflection rate it was off by 0.1–1.9× and omitted e-i scattering, which is half of the total above 10 keV. Exactness tests don't catch wrong coefficients; rate tests (Tests 12–13) do.
19. **A first-order rate error can hide in an exact scheme.** The SG operator was exact in equilibrium and conservation, yet its tail drag was short by ~Δln p because flux (face) and phase volume (cell) use different p². Calibrate the face coefficient so the discrete transport rate matches the physical one at the cell's own speed (κ), the rate analogue of fixed energy labels.
20. **A step-integrated flux must be applied once per step.** Schemes whose flux already contains the time integration (UGKS, Hancock) must not be re-evaluated inside an RK stage that hasn't yet applied the physics they integrate (here, the collisions). Otherwise the stage double-counts: 1.5× diffusion here.
21. **Physical probabilities make the right weights.** Every fix in Test 15 is a probability from the same flight statistics (no collision during t, collided during the step) or a counting fact (a cell can't send out more than it holds). No tuning parameters were needed.
22. **With E∥, every electron needs a bin.** The energy grid must reach p = 0 (`from_zero=True`). Otherwise electrons that climb a potential step land below the grid, and nothing can come back from there.
23. **Count both directions on the same phase-space elements.** Rightward and leftward fluxes counted on two different bin sets cancel only approximately (two quadratures of one function). In strong collisions the physical driving term is tiny (∝ λ/Δx), so the field bends until it cancels the quadrature mismatch: U was 30% off. Counting the return flux on the same elements (the other cell read at equal total energy, through the same pitch map) makes the cancellation exact, and U comes out right to 1e-11.
24. **Keep the reconstruction out of the root.** Slopes that use the current field couple neighbouring faces and make the face flux non-monotone in U: the root finder found a spurious root. Slopes use the previous step's field (exact in any steady state).
25. **Find the limiting error before improving a piece.** The landing reconstruction fixed the comb, but three profiles gave identical results: the remaining error came from elsewhere (label vs integral definitions at high energy, spatial resolution at low energy). A resolution scan in each variable separately told which.
26. **Exact energy per crossing pins the landing when the step is smaller than a bin.** With only two target bins, exact number + exact energy leave one solution: the two-bin split. So at high energy (U ≪ bin width) every landing profile gives the same result, and the remaining high-energy error is not a landing-profile or Maxwellian-definition issue. A test made the code use the bin-count Maxwellian everywhere (`MomentumGrid(maxwellian='count')`, collisions via `g.xgap`, lookup relative to each cell's own Maxwellian, `remap='maxw'`): the 3–8 keV one-step error moved only 2.9e-3 → 2.6e-3, while the Maxwellian's booked energy rose to 1.011 × 3nT/2 (0.24% with labels). Default stays 'label'; old results reproduce exactly. The trade-off is between exact energy per crossing and the right number of electrons moved, because the bin's energy label is not the true mean energy of its electrons.
27. **A ghost that copies the neighbouring cell from the previous step can feed back on a boundary field.** With E∥ at the end face, the copy-ghost flickered every step (period 2Δt) in weak collisions and modulated the injected beam. A fixed reservoir removes the lag. Sample diagnostics at every step (or an even stride): an odd stride turned the flicker into an apparent slow swing.
28. **Average a noisy diagnostic over time before believing it.** A conductivity read from the field at one step looked like a resolution problem (3× Spitzer at 10 cells); averaged over the last 3τ it was resolution-independent. A momentum-conserving collision operator also makes the current ring for ~12 τ, so the measurement must run longer (30 τ).
29. **Feeding a solved field back into the reconstruction can be unstable even when it is exact in steady state.** The lagged potential step in the face slopes oscillated wherever T changed sharply between cells; iterating made it worse (gain > 1). Splitting the step into a part computed from the current state (pressure balance) and a remainder that relaxes slowly toward the solved one kept steady-state exactness and removed the oscillation. Test every reconstruction in a regime where its feedback is strong (here: sharp T gradients, not just the beam).
30. **Measure transport by what crosses the faces, not by a cell moment.** In a scheme whose face flux carries its own collisional physics (UGKS), the cell distribution after an implicit collision step need not hold the anisotropy that did the transport. The face energy budget is the transported flux by construction.
31. **Test the collision operator alone before blaming transport.** The 0D Spitzer problem (fixed drive, steady state, exact Lorentz-gas check) separated the operator's own coefficients from the transport scheme in minutes; the 1D runs then matched the operator, not Spitzer–Härm. Also: a projection with a stray factor 2 looked like a physics problem for an hour — check a diagnostic by an independent route (here the per-cell momentum balance).
32. **Check every regime of the time step, not only the resolved one.** All tests up to 21 had dt ≪ τ; the asymptotic (dt ≫ τ) limit of the face flux had never been compared with the full operator, and it is 1.3–2.2 × off.
33. **Operator splitting has a steady-state error ∝ dt, not only a transient one.** Two implicit relaxations in sequence have steady state S/(a + b + ab Δt); a correction applied after an implicit step (the momentum return) caps what one step can do and turns a rate into a ceiling (σ ∝ dt). Put every fast process in one implicit solve, with corrections written as rates; check by running the steady-state test at dt = 0.5, 5, 50 τ — the answer must not move.
34. **In a step-integrated face flux, every piece of the flight statistics must use the same collision physics.** The free-flight lean (⟨t e^(−νt)⟩) and the collided lean (C) add up to (1 − A)/ν; replacing only one of them with the full operator leaves an error that decays as 1/(ν dt), large exactly where heat is carried. Replace ν⁻¹ in their sum: (1 − A)·L⁻¹S.
35. **Conserving a total is not the same as getting the physics right.** The fixed momentum-return shape gave back exactly the right momentum and still cost 11% in κ, because the return shape is part of the transport. The exact field-particle term looks dense (every speed couples to every speed), but it is three running integrals; carrying them as unknowns keeps the implicit system banded.
36. **Test on more than the grid you developed on.** The kernel solve was nearly singular on most grids, and its 0D and conduction results were right only because their grid happened to scale well. The same goes for the background: a linearisation around f_M must use a Maxwellian, not "whatever is in the cell", or a beam answers its own drag. Both only showed when the new default met the beam, shock and hot-spot tests.
37. **A diagnostic that passed may have passed for the wrong reason.** Test 21's E∥ = −∇P/(en) to 1% looked like a precise check, but it held because the coupled code had no ions. Adding the real physics broke the identity by exactly the Braginskii thermal force.
38. **Check the absolute level, not only the shape.** The thick-target HXR had the right spectral index on every grid while its normalization was 25% high: a first-order upwind error in energy shows up as a shift of the electrons by half a bin, which a log-log slope does not see. Converge in the grid that the error lives in (energy here, not space).
39. **A backward-stable solve of a badly conditioned system can be silently wrong.** The augmented banded kernel solve had a residual of 10⁻¹⁷ and an answer wrong by 100% on finer grids. Auxiliary unknowns that span many decades and nearly cancel make a well-posed problem (cond 10⁷) numerically singular (cond 10³³). Check against an independent solver, and iterate on the physical operator with the fast solve as a preconditioner.
40. **A small normalized heat flux does not mean a local plasma.** Ahead of a conduction front and far from a hot spot q̂ is 0.001–0.01, yet the heat flux and E∥ there are set by fast electrons from elsewhere: closures that take q (or ∇T) as local are off by factors of 2–10. A tier-switching trigger has to look at the tail, not only at q̂.
