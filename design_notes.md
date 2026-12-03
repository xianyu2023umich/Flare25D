# 2.5D Flare Code: Design Notes

*Started 2026-11-23. A working record of the design discussion: what is decided, why, and what is still open.*

**Files:** `design_notes.md` (this overview) · `equations.md` (governing equations) · `field_correction.md` (how J, E∥ and φ keep the field constraints)

## 0. Goal

A Cartesian 2.5D (∂/∂z = 0, with a guide field B_z) finite-volume code for **local solar flares**, with:

1. MHD plus **kinetic electrons**, two-way coupled;
2. AMR and **multirate** (a different Δt per block), reusing the existing 3D AMR/multirate code (2D capability to be added);
3. **Strict energy conservation** (to round-off) and finite volume throughout.

Science targets: **flare dynamics, HXR, and energy partition.** Microwave emission is out of scope: it's a diagnostic, not an energy sink.

Guiding taste: clean physics and nice numerics, argued from first principles rather than "what is normally done", tempered by practicality.

---

## 1. Decided

### 1.1 Energy-conservation principle
- **One conserved total energy, plus any number of non-conservative "partition" variables** that say where the energy sits (electron/ion, ∥/⊥, …).
- Only the total needs a conservation law. Partition variables can be advected, given source terms and limited freely (collisional relaxation, instability limits, shock-heating rules) without affecting conservation.
- The physics content of the model is how energy is redistributed among partitions, which is exactly the energy-partition question.
- For anisotropy: evolve **total E + one anisotropy variable**. Which variable is still open (§3.2).

### 1.2 Particles: continuum phase space, not PIC
Reasons:
- no shot noise in the feedback to the fluid;
- power-law tails over many decades are easy on a log-p grid;
- loss cones and beams resolved directly;
- collisions are a local, deterministic operator;
- **energy exchange is exact by construction:** spatial fluxes only move energy between cells, and momentum-space fluxes change particle energy by Σ F_{i+1/2}(ε_{i+1} − ε_i), which the fluid can be debited exactly.

Gyrotropy is justified (electron gyroradius ~cm ≪ Mm), so f = f(x, y, p, ξ) with ξ = cos(pitch angle). **Phase space is 4D in 2.5D (5D in 3D).** This is what makes continuum kinetics practical, and it justifies the 2.5D choice.

Electrons only for now. Don't rule out ions later: Emslie et al. (2012) estimate accelerated ions may carry energy comparable to the electrons.

### 1.3 AMR in phase space means tuning degrees of freedom
- Near equilibrium, more grid resolution adds nothing: a Maxwellian is analytic. Refinement means **enlarging the function space used to describe f**.
- Requirements carried over from spatial AMR:
  - nesting: the coarse description is a projection of the fine one;
  - conservative restriction: take moments, exact in n, momentum and energy;
  - conservative prolongation: maximum-entropy reconstruction that reproduces the moments exactly *on the discrete grid*;
  - a refinement indicator, e.g. the relative entropy H = ∫ f ln(f/f_model).
- The gyrotropic moments are the low corner of the same (p-order × Legendre-l) family as the full f, so the hierarchy is consistent.

### 1.4 Two tiers, no cutoff
- **Tier 1, moments:** electron n, u∥, p∥, p⊥, q∥, q⊥ (a gyrotropic 10-moment-type model) with a **maximum-entropy closure**. Used everywhere as the base.
- **Tier 2, full phase space:** f(p, ξ) on a **fixed global grid** from a very small p_min to p_max (~1 MeV), covering the thermal core and the tail together. Electron moments are integrals of f.
- No core/tail cutoff inside a cell.
- What this gains:
  - one object, one truth;
  - **conduction and beam heating are the same physics** (energy carried by suprathermal electrons), so non-local and saturated conduction come for free;
  - **return current** comes for free;
  - collisions are a real collision operator;
  - no remapping between tier-2 neighbours.
- Ions: one fluid, with T∥ and T⊥.

Rough base variable count in 2.5D: ρ, ρu(3), A_z (or B_x, B_y), B_z, total E, 2 ion pressures, 2 electron pressures, 2 electron heat fluxes ≈ 14.

Bonus of evolving q: **conduction becomes hyperbolic.** q relaxes to Spitzer at the collision rate and saturates at the free-streaming limit. The T^{5/2} parabolic stiffness goes away; the signal speed is ~v_te, which is an ordinary CFL condition that multirate handles.

### 1.5 Tier switching and the interface
- Switch tiers **per block**, not per cell. This matches the AMR/multirate data structure: a tier-2 block allocates extra (p, ξ) dimensions, and tier interfaces coincide with block faces, where flux registers already exist.
- Interface flux: outgoing electrons from tier-2 f; incoming electrons from the tier-1 Grad reconstruction f_G (§3.6). One kinetic flux, whose moments the tier-1 cell uses. **Conservation is non-negotiable** (2026-12-03); with multirate the interface face adds up its flux over the small steps (flux register).
- **E∥ at the interface (decided 2026-12-03):** E∥ lives on faces in both tiers. The interface face uses the tier-2 rule: the potential step U is the root that makes the kinetic flux (real f out, f_G in) equal the target flux (ion flux − J/e); tier-1 Ohm's U is only the first guess and a health check. Details: `equations.md` §3c.
- **Collisional consistency (decided 2026-12-03):** tier-1 coefficients (σ, thermal force, κ) are calibrated to tier 2's own collision operator, not textbook values; the thermal force is written with q∥ (not ∇T).
- Tier 1 → 2: Grad f_G, with coefficients solved **on the discrete grid** so the discrete moments match exactly.
- Tier 2 → 1: take moments (exact).
- Predictive switching (a neighbour's tail heading this way triggers tier 2), with hysteresis between the on and off thresholds.
- The tier-2 region must enclose every place the tail reaches, not only where it is generated. **Where to put the boundary is deferred** (2026-12-03): first make the interface work.
- **q̂ alone is not a sufficient trigger** (Test 29): non-local preheat ahead of a conduction front and in the far field of a hot spot has q̂ ≈ 0.001–0.01 but a tail that tier 1 cannot hold (Ohm's law off by ×2–10 there, f_G-interface U off). Add a tail or entropy measure.

### 1.6 Quasi-neutrality and E∥
- n_e = n_i is the limit λ_D/L → 0, ω_pe t → ∞ (for a flare loop, δn/n ~ (λ_D/L)² ~ 10⁻¹⁷). The "strong interaction" is the collective Coulomb force acting through E, not collisions.
- **E is a Lagrange multiplier**, like pressure in incompressible flow. No term is modified; E enters only through q_s E. The electrostatic part does zero net work: ∫φ ∇·J = 0.
- In MHD, Ampère's law without displacement current gives ∇·J = 0, and E⊥ = −u×B is the perpendicular multiplier (its non-locality travels as Alfvén waves). **Only E∥ is new.**
- E∥ satisfies E∥(1 − d_e²∇²) = local terms, and d_e ~ 5 cm ≪ Δx, so it's a **local scalar solve per cell**: electron parallel current from f = (c/4π)(∇×B)∥ − ion parallel current.
- Step order: MHD with ideal E → local E∥ solve → apply E∥ to f and to B. No global iteration is needed: the feedback is of order (d_e/Δx)².
- **The same discrete E∥ must appear in three places:** the p-flux of the kinetic equation, Faraday's law (a non-ideal E; E_z changes A_z in 2.5D), and the E∥J∥ energy exchange.
- This is Kulsrud's kinetic MHD. What's new is the discrete, exactly energy-conserving, AMR/multirate version.
- E∥ is the non-ideal electric field, so electron kinetics feed into reconnection.

### 1.6b Neutrality is a numerical issue, not a physics choice
- In a real flare, n_e = n_i holds extremely well. A field E over a scale L needs δn ≈ E/(4πeL). Even the Hall field at the d_i scale needs only δn/n ~ 10⁻⁵; reconnection fields at macroscopic scales need ~10⁻¹¹. **The density is neutral, yet E is large and dynamically important**: the constraint holds, and the multiplier (E) does the physics.
- Neutrality really breaks only at Debye and kinetic scales, all far below the grid:
  - Langmuir waves from beams (type III radio; quasilinear beam relaxation);
  - ion-acoustic turbulence and double layers under strong return current (anomalous resistivity);
  - the electron diffusion region at the X-line.

  These enter as **sub-grid operators on f** (quasilinear diffusion, anomalous friction), each moving energy between partitions.
- At resolved scales, quasi-neutral and full-Maxwell models give the same physics (if the real c is used). **The choice is numerical.**
- Why MHD has no E²/8π: E = −u×B/c gives (E²/8π)/(½ρu²) = v_A²/c² ~ 10⁻⁴–10⁻³. Dropping the displacement current removes light waves, makes ∇·J = 0 (quasi-neutrality) and removes E²/8π from Poynting's theorem, all consistently. E remains in the Poynting flux and the induction equation, but as a derived quantity. (Boris-corrected MHD keeps E²/8π.)

### 1.6c The energy catastrophe of numerical charge imbalance
- The electrostatic energy of a mismatch δn over a scale L is W_es/(nkT) ≈ ½(δn/n)²(L/λ_D)². On a 50 km cell (L/λ_D)² ~ 6×10¹⁴:
  - δn/n = 10⁻¹¹ (real flare): ~10⁻⁸ of thermal;
  - δn/n = 10⁻⁶ (good numerics): **~300× thermal**;
  - δn/n = 10⁻⁴ (truncation error): ~3×10⁶× thermal.
- So a truncation-level charge imbalance carries an absurd amount of physical energy. This affects **both** routes. Full Maxwell hits it whenever δn can accumulate before E reacts (a lagged or explicit field, or non-charge-conserving fluxes).
- **Real plasmas prevent imbalance rather than relax it:** the restoring force acts continuously at ω_pe. A scheme must likewise **prevent** δn from forming within each step, never relax it afterwards. Preventing it costs ~½ n m_e v_corr² with v_corr ~ (δn/n)Δx/Δt, which is ~10⁻¹¹ of thermal.
- The ω_peΔt → ∞ limit of implicit Maxwell, ∇·(σE) ≈ ∇·J_rest, is the same anisotropic elliptic structure as a mobility-weighted flux correction (electrons along B, ions across B via polarization). The two routes converge.

### 1.6d Decision: correct the species fluxes in-step (details in `field_correction.md`)
- Species fluxes are primary. J, ∇·J = 0 and J ≈ (c/4π)∇×B are outcomes, kept true by the (unresolvable, ~1/ω_pe) electron feedback loop. The scheme imitates its end state **within each step**, never by relaxing accumulated charge or field afterwards.
- One unified correction equation, σ·E_c + (c²Δt/4π)∇×∇×E_c = (c/4π)∇×B* − J*, projected three ways:
  - **along b → E∥** (local per cell, physical; does work E∥J∥ and enters Faraday's law);
  - **across b → ion polarization**, which the MHD momentum equation with J = (c/4π)∇×B already does;
  - **divergence → φ** (global, electrostatic, a transport-only cleaning of truncation residuals, with residual feedback e(n_i − n_e)/Δt).
- φ is nonzero only because the cell-level current (E∥) and the face-level current (continuity) differ discretely. Its size is a consistency diagnostic.
- Per-species correction recipe: ions advected across b, electrons' f shifted uniformly along b, and the total-energy flux gets the sum.
- Staggered (de Rham) layout: φ on nodes, E and A on edges, B and fluxes on faces, charge in cells. This gives div(curl) = 0 and curl(grad) = 0 exactly. In 2.5D, in-plane J on faces comes from nodal B_z.

### 1.6e Design principle: physics versus numerical constraint maintenance
> **Physical processes are sources between partitions** (collisions, instability limiters, E∥J∥, compression work).
> **Numerical constraint maintenance is pure flux-form transport** (the n_e = n_i correction). It never heats and never does work.
- So the n_e − n_i correction advects conserved densities with the correction velocity (U·v_c, without a p·v_c work term). The mobility tensor is only a metric for choosing the correction, not an energy.
- E∥-cleaning (using E∥ to remove residual mismatch) is **rejected**: it would repair a numerical error through physical work E∥J∥.

### 1.7 Anisotropy limits (firehose / mirror)
- Effective field-line tension ∝ B²/4π + p⊥ − p∥.
- Firehose instability when β∥ − β⊥ > 2. Mirror (and whistler, for electrons) when p⊥/p∥ is too large.
- The instabilities scatter in pitch angle and pin the plasma at the threshold (solar-wind "Brazil plots").
- In flares: Fermi acceleration in contracting outflows pushes p∥ toward the firehose limit, which **self-limits energy release** (the kglobal result). Betatron heating at the loop top pushes toward the mirror limit, which affects trapping.
- Beyond the firehose threshold the anisotropic MHD equations are ill-posed, so a limiter is mathematically required.
- Implement it as an **energy-conserving relaxation** acting only on the anisotropy variable (Δp⊥ = −Δp∥/2). In tier 2, it becomes pitch-angle diffusion. Conservation holds by construction.

---

## 2. Physics background worth keeping

- **Velocity-dependent collisionality:** the mean free path scales as λ(v) ∝ v⁴/n, so the critical speed is v_c/v_th ≈ (L/λ_th)^{1/4}.
  - quiet corona: ~3;
  - hot flare loop (10¹⁰ cm⁻³, 2×10⁷ K): ~1.5, so even the core is marginally collisional;
  - current sheet: ≲1;
  - chromosphere: ≫10 locally, but beams arrive there from elsewhere.
- **HXR needs** mostly the pitch-angle-averaged F(E) above ~10 keV (l = 0). l = 1–2 matter for directivity and albedo. Higher l matters indirectly through mirroring in converging footpoint fields, which sets loop-top trapping versus precipitation. So pitch-angle order adaptivity can stay low in most places.
- **Dynamics needs** energy density, energy flux and pressure anisotropy (l = 0, 1, 2).
- Thick-target bremsstrahlung efficiency is ~10⁻⁵, so radiation by nonthermal electrons is energetically negligible.
- Quasi-neutrality removes Langmuir waves and the beam-plasma instability. Add them back as a quasilinear diffusion term on f if needed.

---

## 3. Open questions

### 3.1 The φ correction solve: what's still open
> **Decision (2026-11-24): start with simple time stepping.** One global Δt for all AMR levels, all cells and all (p, ξ) bins (no spatial multirate, no momentum multirate). The φ solve is then a composite-grid solve per step/stage with no time-level mismatch at coarse-fine faces. Multirate is deferred as a later optimization; keep every correction in flux and node-register form so it can be added without redesign.
- **The two notions of current:** the cell-centred J∥ (E∥ constraint and E∥J∥ transfer) versus the face current (continuity and φ). Tested in 1D (Test 6): imposing E∥ on face currents makes charge exact but turns the streaming scheme's numerical diffusion into a spurious current and field work. **For now keep A+φ**; revisit with higher-order streaming. See `proto1d/README.md`.
- Approach and per-species recipe are decided (§1.6d, §1.6d′).
- *(Deferred with multirate.)* The composite-grid / multirate structure of the φ solve. How to keep corrected fluxes consistent through refluxing when levels have different Δt: a composite solve at each sync, per-level solves plus a synchronization correction, or something else?
- The symmetric anisotropic stencil for n̂·σ·∇φ on AMR, and its adjointness to the divergence across coarse-fine faces.
- Preconditioning: σ_e∥/σ_i⊥ is enormous. Field-aligned preconditioners help; in 2.5D field lines are A_z contours.
- How much E∥ (physics) already reduces ∇·J_raw: a diagnostic for the prototype.
- If ions are also kinetic (the "both species as f" framing), the ion correction becomes a shift of f_i as well.

### 3.2 Anisotropy variable: DECIDED χ = ln(P⊥ρ²/(P∥B³)) (2026-11-24)
The log-ratio of the CGL invariants, for ions and tier-1 electrons. It is passive in CGL flow, so the extended system is fully conservative and the downstream ∥/⊥ split at shocks is unique and scheme-independent (irreversible heat split in the CGL ratio). A 1D test against P∥ (the SWMF variable) and Δ confirms it: all converge in N, but only χ is scheme-independent, and the variables differ by factors of 2–4 at low downstream β. Details and table: `equations.md` §3d; code: `tests/aniso_shock_1d.py`.

### 3.3 Phase-space coordinates: DECIDED (p, ξ), drift frame (2026-11-24)
- **Choice:** p = momentum magnitude in the E×B drift frame (log grid), ξ = cos(pitch angle). Full equation, ledger and discretization in `equations.md` §3b. Inertial (m_e Du/Dt) terms and magnetic drifts are dropped (decided; reasons there). Take ρ = n(m_i + m_e), so the electrons' drift kinetic energy sits in the bulk.
- **Energy:** ε = p²/2m is a fixed bin label. Spatial transport and all ξ-fluxes (mirror force, pitch-angle scattering) are exactly energy-neutral. **All** energy exchange (betatron, Fermi, E∥, collisional drag and diffusion) is in the p-flux: one ledger, Σ F_p Δε ↔ P_e work + E∥J∥. (ε, μ) is equivalent for energy, since ε = p²/2m. (v∥, μ) is the problematic one: its bin energy ½mv∥² + μB depends on B(x,t), so mirror force versus μΔB transport, scattering in two directions, and ∂B/∂t relabelling must all cancel discretely.
- **Collisions:** diagonal and B-independent, C = p⁻²∂p[p²(A f + D ∂p f)] + (ν_D/2)∂ξ[(1−ξ²)∂ξ f]. The (1−ξ²) factor gives natural boundaries; the Legendre eigenstructure fits order adaptivity; Chang–Cooper-type schemes give discrete conservation and an exact Maxwellian.
- **Collisionless (focused transport, fluid frame, q = −e):**
  dp/dt = −p[(1−ξ²)/2 (∇·u − bb:∇u) + ξ² bb:∇u] + qE∥ξ
  dξ/dt = (1−ξ²)/2 [−v b·∇lnB + ξ(∇·u − 3bb:∇u)] + qE∥(1−ξ²)/p
- **Known weakness: trapping accuracy.** Numerical diffusion of the mirror ξ-advection acts as artificial pitch-angle scattering (energy stays exact; μ does not). Mitigations:
  1. **DECIDED: μ-preserving ξ remap at spatial faces** (mirror force removed from ξ̇; see `equations.md` §3b): at fixed p, a particle crossing from B₁ to B₂ maps 1−ξ₂² = (1−ξ₁²)B₂/B₁, and it reflects if that exceeds 1. Streaming and mirroring become one conservative face operation, with no ξ-advection for the mirror term. This embeds the (ε, μ) characteristics in the (p, ξ) grid.
  2. Fine or adaptive ξ resolution near ξ = ±1 and the loss cone; high-order limited ξ reconstruction.
  3. **Test:** a collisionless magnetic bottle. The numerical loss rate must be ≪ the physical collisional scattering rate at the loop top for the relevant energies.
- If the trapping test fails, fall back to the hybrid: (ε, μ) transport plus (p, ξ) collisions, with a remap only in the second coordinate at fixed energy (automatically energy-exact).

### 3.3b Trapping in flare loops: physics and numerical requirement (2026-11-24)
**Geometry alone traps most electrons.** Mirror ratio R = B_foot/B_top; loss cone sin²α < 1/R. The fraction of an isotropic population that precipitates directly is 1 − √(1 − 1/R): ~29% (R = 2), ~11% (R = 5), ~5% (R = 10). Coronal loops have R ~ 2–10.

**Why the chromosphere still gets the energy:**
- **(a) Emission bias:** bremsstrahlung ∝ target density. Precipitating electrons are a thick target (n ~ 10¹²–10¹⁴) and radiate everything; trapped ones are a thin target. Bright footpoints can come from a small fraction of the electrons.
- **(b) Collisions refill the loss cone** (trap-plus-precipitation). The collision time scales ~E^{3/2}/n: ~1 s at 20 keV and n = 10¹⁰, against a bounce time of ~0.1 s.
  - Tens of keV in dense post-flare loops (n ~ 10¹⁰–10¹¹): effectively untrapped. They leak fast, or the loop top becomes a coronal thick target (Veronig & Brown 2004).
  - ≳100 keV: trapped for seconds to tens of seconds. This gives the observed energy-dependent HXR delays and long-lasting microwaves (Aschwanden et al.).
- **(c) The acceleration mechanism sets the pitch angle.** E∥ and Fermi add parallel energy, so particles start in the loss cone (beams head down). Betatron adds perpendicular energy, so particles are trapped. Collapsing traps (Somov & Kosugi 1997) combine both.
- **(d) Turbulent scattering** (e.g. whistlers) can greatly exceed collisional scattering, either filling the loss cone or confining electrons at the loop top (Kontar et al.). Its importance is debated.
- **(e)** Field convergence is concentrated low in the legs, so even trapped electrons mirror fairly deep.

**For the code:**
1. Trapping is a competition the model **computes**: mirror geometry, acceleration-set pitch angles, collisions and time-dependent B are all in the (p, ξ) equations. The trapped/precipitating split, loop-top versus footpoint HXR and energy-dependent delays are **outputs**. A strong science case.
2. **Numerical requirement:** numerical pitch-angle diffusion ≪ physical ν_D(E, n).
   - Not critical: low energy in dense loops (physical scattering is fast).
   - **Critical: high energy (≳100 keV) in lower-density loop tops early in the flare.** This is where the μ-preserving face remap (§3.3) matters.
3. **The magnetic-bottle test** must be run at ~100 keV and n ~ 10⁹–10¹⁰, not only at thermal energies. Measure the numerical leak rate against ν_D.
4. **Missing physics knob:** turbulent scattering. Without it the model may over-trap. Optional: a parameterized ν_turb as an extra energy-neutral ξ-diffusion term, calibrated against the observed time delays.

### 3.4 Collisions in the strongly collisional limit
- Implementing an implicit, exactly conservative collision operator with the discrete Maxwellian as its equilibrium is straightforward (cf. Taitano, Chacón et al. 2015).
- **Trap:** explicit streaming with implicit collisions at νΔt ≫ 1 gives D_num ~ v²Δt ≫ D_true ~ v²/3ν, so conduction is far too large. This happens in the **transition region** (νΔt ~ 100), exactly where conduction drives evaporation.
- Remedies:
  - solve streaming and collisions together implicitly for the low-p bins;
  - a micro-macro split (Maxwellian + remainder) inside tier 2, which recovers the fluid limit by construction (Lemou & Mieussens 2008);
  - or first measure the error on a 1D transition-region test.
- **Decided (2026-11-25): unified gas-kinetic (UGKS-type) face flux for streaming** (Xu & Huang 2010; AP proof for linear kinetics: Mieussens 2013). Same kinetic equation and same cell update everywhere; only the face value of each (p, ξ) bin changes, built from the statistics of flights between collisions (probability of no collision e^(−ν_D t)):
  - F_face,j = A·F_up,j + (1 − A)·F0_face,j − v ξ̄_j · C · ∂F0_j/∂s, with x = ν_D h (h = stage dt), A = (1 − e^(−x))/x (never collided: upwind, as before), C = [1 − (2 − e^(−x)(2 + x))/x]/ν_D (mean flight length of the collided, capped at v/ν_D).
  - F0 = the even-in-direction spread of the same bin (Σ_j F_j · Δξ_j/2), NOT a Maxwellian: the speed spectrum is untouched; face value = average of the two cells, slope = their difference / Δs.
  - Limits: ν → 0 gives today's upwind exactly; ν_D h ≫ 1 gives diffusion D = v²⟨ξ̄²⟩/ν_D with no upwind numerical diffusion (fixes both the νΔt and the Δx/λ failures). Explicit at the streaming CFL; flux form → exact number and energy.
  - The four agreed points: (1) the strong-collision conductivity is the collision model's: measured 0.51 × Spitzer; **fixed 2026-11-27 (Test 20)** by a momentum-restoring term in the e-e operator (shape ν_s^ee v ξ f_iso, one exact scalar per cell): σ = 0.90–0.92 × Spitzer, resolution-independent; (2) the face uses ν_D, the same rate as the cell scattering step (face ν = mean of the two cells); (3) keep Heun, face formula averaged over each stage's dt; (4) pass criteria fixed in advance: ν = 0 identical to upwind to round-off; Lorentz gas (fixed ions, no E∥) matches the exact discrete-ξ solution for λ/Δx = 10⁻⁴–10²; number/energy to round-off; F ≥ 0 (tilt-term limiter if needed).
  - **Step 1 done (Test 15):** Lorentz gas within 0.3% (fast bins) and 3% (slow bins) of the exact discrete-ξ solution for λ/Δx = 10⁻⁴–10², against up to 2000× too much diffusion with upwind; positive; exact number. As built: (i) the flux is computed once per step (not per Heun stage); (ii) with weight 1 − e^(−ν dt), the even-spread part uses the continuous face value and the cell-to-cell slope (the lean stays upwind); (iii) per-bin outflow ≤ content (exact positivity, conservative). Opt-in: `cp.ugks = True`.
  - **Wired into the coupled code** (2026-11-27, Test 21): `Coupled.step2` with `face = True` replaces streaming-in-stages + cell E∥ + φ by one FaceField solve; n_e = n_i by construction, energy exact; slopes use `slope_U='hybrid'` (pressure estimate + relaxed remainder).
- **Decided: E∥ as a potential step at each face** (2026-11-26). Inside a cell φ is flat; across face f it steps, and an electron going L→R gains kinetic energy U_f = e(φ_R − φ_L) = −eE_face·Δs. One rule: **total energy ε − eφ and μ (sideways momentum) are conserved on crossing.**
    - Free part: the crossing electrons are remapped at the face (new energy, new pitch from p⊥ = const, reflection if they can't climb). This is the `streaming.py` mirror remap with an energy change; in 2.5D one remap handles both forces. Landing energy split between the two neighbouring bins (number and energy exact; first order, adds a little energy smearing; higher order later if needed).
    - **Every comparison between neighbouring cells is made at equal total energy:** the collided f0 face value and gradient, the survival correction and the MUSCL slopes (slopes use the previous step's U, so faces stay independent). Neighbour values at a shifted energy: log-linear interpolation of f in ε, which is exact for exp(−ε/T). Consequence: the collided gradient gives the ohmic drift (and the thermoelectric field) with no extra term, and an isothermal Boltzmann profile n ∝ e^{eφ/T} has zero collided flux exactly ("well-balanced").
    - U_f is chosen so that the total electron flux through the face equals the plasma's: one monotone scalar root per face (bracket + Illinois); the final update is the convex blend of the two bracket solutions, so the face flux is exact to round-off. n_e then follows n_i exactly; the cell E push and the φ correction are not needed (φ kept only as a diagnostic).
    - Energy: each passing electron changes energy by exactly U_f, so field work per face = U_f × net crossing number, booked into the total-energy ledger.
    - 2.5D: E∥ also has an inductive part; the rule is per face (U_f = −eE_face·Δs), so nothing assumes a global potential.
    - Implementation: `proto1d/efield_face.py`; Test 16 (isothermal Boltzmann profile). As built: the energy grid reaches p = 0; net crossing is counted on one set of phase-space elements (half on each side's bins), which makes the two directions cancel exactly; slopes use the previous step's field.
    - **Status (Test 16):** charge and field work exact; strong collisions Boltzmann to 5e-6 (U to 2e-5). **Open:** weak collisions / collisionless drift (6% → 260%), from aliasing in the point-landing two-bin energy split where |U| is comparable to the bin width. Candidate fix: remap each energy bin as an interval (overlap shares, with an exponential profile inside the bin) instead of a point.
    - **Energy landing (Test 17):** reconstruction (exponential profile in the bin, shifted, overlap shares) + an exact-energy tilt keeps number AND energy exact per crossing; default `remap='exp'`. It removes the comb (collisionless worst bin 260% → 51%). What remains are two discretisation errors that converge: high energy, label vs bin-integral definition of the Maxwellian (converges with dlnp, ~quadratically); low energy (ε ≲ few |U|), the step across one cell is comparable to the electron's energy (converges with Δs; these electrons are collisional in a flare). Strongly collisional: exact.
    - **Correction (lesson 26):** the high-energy error is NOT the label-vs-count Maxwellian definition (tested: making the code consistent with bin counts changed it by 10%). For U < bin width, exact number + exact energy per crossing force the two-bin split, whatever the profile. Options were (a) finer energy bins in the tail; (b) a three-bin landing; (c) relaxing per-crossing energy (rejected: a zero-current field would do work). **Decided (a)** (2026-11-26): `MomentumGrid(fine=(E1, E2, dlnp_fine))`, dlnp 0.025 over the thermal tails (≈ 1–20 T for the temperatures present), 0.1 elsewhere. Test 18: 3–8 keV error 7% → 0.3% with 74 bins (uniform 0.025: 153 bins, and worse at low energy).

### 3.5 X-line / current-sheet physics
- In 2.5D, gyrotropic pressure can't support E_z exactly at the X-line (b·∇ → 0), and drift kinetics breaks down in weak B. Collisional or modelled resistivity is still needed there.
- Current-sheet J, and therefore E∥ and direct acceleration, depend on resolution.

### 3.6 Tier-1 closure: DECIDED Grad-type gyrotropic (2026-11-24)
Tier-1 equations, closure, reconstruction and switching criteria are in `equations.md` §3c. Summary: r takes the bi-Maxwellian values; the same f_G is the tier-1 → 2 reconstruction (linear discrete moment match, exact W); switching is triggered by q̂ (closure validity) and by K plus relative entropy (coarsening validity). Maximum entropy is not needed, because large-q regimes go to tier 2.
Still to check: the exact q̂ at which the gyrotropic Grad system loses hyperbolicity; the collisional coefficients ν_q and the thermal force in C_q, R∥.

### 3.7 Quasi-neutral versus full Maxwell (still undecided; numerical choice)
- **Full Maxwell, implicit midpoint:** no constraint is imposed; J·E is exact by construction; Gauss's law is preserved by charge-conserving fluxes; quasi-neutrality and E⊥ → −u×B emerge as ω_peΔt → ∞. Costs: a global curl-curl + conductivity solve every step, ion-cyclotron stiffness, two-fluid (not the MHD Riemann solver). The unresolved ω_pe oscillation does not decay under midpoint (a 2Δt mode). Slight θ-damping is possible; for genuine oscillation energy its energy could go to electron heat, but numerical imbalance must be prevented (§1.6c).
- **Quasi-neutral (kinetic MHD, Appendix A.2):** E = −u×B/c + E∥b. Reuses the MHD solver; E∥ is local. Needs the face compatibility of §1.6d.
- **Shared hard problem:** any global or elliptic solve, combined with block-wise multirate.
- **Current leaning:** quasi-neutral with species fluxes primary and the in-step φ correction (§1.6d). It gives the physics of the electrostatic response, exact energy, and tolerance-robust residual feedback, without carrying E²/8π. Undecided: whether Ampère is also an outcome (inductive-E solve) or given (B → J).

### 3.8 Non-adiabatic heating partition between ions and electrons (2026-11-25)
**Mechanism (proposed, from SWMF `#SHOCKHEATING` / `PeShockHeatingFraction` in BATS-R-US `ModUpdateState.f90`).** SWMF keeps total energy conservative and evolves each species' entropy s = p/n^γ adiabatically. It then sets the species energies so that their sum equals the conservative thermal energy and the weighted entropy combination W·s_i − (1−W)·s_e keeps its adiabatic value. So the non-adiabatic heating is split W : 1−W, with no overdetermination: energy fixes the sum, entropies fix only the weighted difference. This is the χ structure applied between species. (No paper is cited in PARAM.XML; Meng, Tóth et al. 2012 JCP did the P∥/P⊥ analogue. Ask Gabor or Bart for the source.)
**Our version:**
- an auxiliary, pure-advection ion entropy ρs_i, used only to measure Q_na = ε_i(subtraction) − ε_i(adiabatic);
- move W·Q_na into the electrons: added to W_e in tier 1; in tier 2, an exact-energy heating operator on f (e.g. an isotropic p-stretch, root-found like E∥; the shape is a physics choice);
- reset s_i each step;
- total energy stays exact and ε_i still comes from subtraction;
- clip Q_na ≥ 0, and possibly apply only at shocks (SWMF applies it only where its scheme is conservative).
**Open details:**
- the electron adiabatic part across a shock: discrete-D compression of f adds its own numerical electron heating at a jump. Either make the compression entropy-preserving at shocks, or measure that heating and count it toward the electrons' W share;
- a shock detector.

**Physics of W.**
- **What W means here:** W splits only grid-scale (unresolved) dissipation: shocks (termination shock, slow shocks), numerical reconnection in current sheets, and unresolved turbulence if added. Electron energization that we resolve already goes to f: adiabatic compression, Fermi and betatron heating in contracting or merging loops (kglobal precedent: Drake et al.), large-scale E∥ (return currents, exhaust trapping). So **W is the fraction of the heating we fail to resolve**; it is likely smaller than the observed electron share, by an unknown amount.
- **Not determinable at our scale:** d_i ≈ 2 m at n = 10¹⁰, while Δx is 10–100 km (10³–10⁵ times larger). Conservation fixes the total heating; the split is subgrid. So W is a **parameterized closure**: a constant first, later perhaps W(guide field B_g/B, β, Mach).
- **Literature values** (from memory; check before fixing numbers):
  - reconnection, weak guide field: ΔT_e ≈ 0.017 m_i V_A², ΔT_i ≈ 0.13 m_i V_A² (Phan et al. 2013, 2014; PIC: Shay et al. 2014, Haggerty et al. 2015), so ~11% to electrons;
  - stronger guide field and low β push the share toward electrons (Rowan et al.);
  - strong shocks: T_e/T_p ∝ 1/v_s² above ~400 km/s (Ghavamian et al. 2007), so ~10–20% to electrons at ~1000 km/s;
  - weak shocks: the observed T_e ≈ T_i is mostly *adiabatic* electron heating, so the non-adiabatic share can be small even when T_e ≈ T_i. Mapping an observed T_e/T_i to W is not direct.
- **Where it matters:** only where τ_eq ≳ the dynamical time. Quiet corona (10⁹ cm⁻³, 1 MK): τ_eq ~ 15 s, irrelevant. Flare loop top or outflow (20 MK): ~140 s at 10¹⁰ and ~1400 s at 10⁹, so it matters during the impulsive phase. Chromosphere: irrelevant. **e-i energy exchange: added 2026-11-25** (Test 12, `Collisions.energy_ei_step_b`: combined implicit e-e + e-i solve, ions at the end-of-step temperature, exact by subtraction; Braginskii rate to ~1%). e-i pitch-angle scattering added too (Test 13: physical ν_D = Chandrasekhar e-e + Lorentz e-i, 1.9–15× the old model rate below 100 keV).
- **SWMF data point (user):** CME runs with PeShockHeatingFraction = 0, 0.25, 0.5 and 1.0 barely change between 0 and 0.25.
- **Tests 10–11 (2026-11-25):** without a split, the discretization alone gives electrons ~10–11% (fluid electrons, limiter-dependent) and ~14% (kinetic, isotropic limit, resolution-independent) of the shock heat. With realistic collisions in 1D field-aligned geometry, the share grows with resolution (isotropization of the shock-induced P∥ anisotropy over a numerical ramp; collisionless limit 67%). The SWMF-style split works in the fluid test (W_eff = W ± 0.003, T_e/T_i matches RH to 0.5%). **Decision needed for tier 2:** count electron entropy production at detected shocks into Q and reassign it by W (isotropic p-stretch operator); keep physical isotropization heating in smooth flow.
- **Plan:** start with W ≈ 0.1. Calibrate with a reconnection-layer test: resolved f heating + W·Q_na should give ΔT_e ≈ 0.017 m_i V_A².
- **Status (2026-11-25): DEFERRED.** Implement later; first W ≈ 0.1 as a constant, applied only at detected shocks. The tier-2 design worked out so far:
  - **Shocks only.** A smooth shock weight φ_s ∈ [0,1] (strong compression −Δx∇·u/c_s above a threshold plus a pressure jump, spread one cell). Outside shocks nothing changes: resolved electron heating (E∥, Fermi/betatron, collisional isotropization in smooth flow, streaming conduction) is never touched by W.
  - **Isotropic compression inside the shock zone.** In φ_s cells the electron compression uses only the isotropic part, ṗ = −(∇·u/3)p (2.5D: drop the b·∇u·b part). Rationale: real shocks isotropize electrons by unresolved ion-scale instabilities; this removes the resolution- and lnΛ-dependent heating seen in Test 11 (no shock-made P∥ anisotropy to isotropize downstream), does not touch beams crossing the shock, and keeps the paired exchange (energy still linear in D). The electron adiabatic reference is then the isotropic γ = 5/3 adiabat (the observational convention).
  - **Credit resolved transport to the electron reference.** Q = (ε_i − ε_i,ad) + (W_e − W_e,ref), with W_e,ref = W_e,ad(σ_e) + ΔW_stream + ΔW_E∥ (+ e-i exchange when added), all tallied exactly per cell per stage. σ_i, σ_e = ln(p/ρ^γ) advected with the mass flux, reset to the current state every step.
  - **Heating operator: isotropic p-stretch** ∂F/∂t = −∂(αpF)/∂p (= `e_compress` with an isotropic, fixed-side D). Two-signed (can also cool, needed when the discretization over-heats electrons), number-conserving, positive under CFL; with the upwind side fixed by sign(ΔW) the energy is linear in α → exact in one division, no iteration. Target W_e* = W_e + φ_s[(W_e,ref + W·Q) − W_e] where Q > 0. Caveat: it scales the tail with the core; check HXR.
  - **Order in step2:** RK stages (isotropic compression in shock cells, tallies) → Q and target → stretch → reset σ → collisions, E∥, φ.
  - **Rejected:** −∫f ln f as the electron reference (discretization drift ~10⁻³ per unit D; no map to an energy adiabat for non-Maxwellian f). Kept as the H-theorem diagnostic.
  - **Tests when implemented:** Test 11 with W = 0, 0.1, 0.25 at lnΛ = 20, 2000 and 100–800 cells (pass: W_eff = W ± 0.005 everywhere); smooth adiabatic compression (detector never fires, CGL + collisional heating unchanged); a beam crossing the shock (pitch-angle structure survives).
  - **Open for 2D:** numerical dissipation at the X-line is not a shock; lost magnetic energy goes to ε_i by subtraction. Needs a current-sheet trigger or a Joule-type tally feeding the same Q (settled by the reconnection calibration test).

## 4. Cost estimate (tier 2)
- p: Δln p ≈ 0.1 over ~4–5 decades → ~90–110 bins. ξ: 16–32 bins. Total ~2–3×10³ values per cell.
- With AMR, ~10⁴–10⁵ tier-2 cells → ~2×10⁸ unknowns. Memory is fine.
- **The time step is the real cost.** Electrons above 100 keV move at more than 0.5c; Δt ~ 2×10⁻⁴ s on a 50 km cell; ~10⁶–10⁷ steps for a 100–1000 s flare.
- ~2×10¹⁴ cell-updates ≈ 50–100 GPU-hours or ~5×10³ CPU core-hours, before the savings from multirate in p and in space. Feasible.
- Multirate **in the momentum direction** (high-p bins subcycle more) is natural, and as far as we know new.

---

## 5. Staged plan
- **Stage 0: 1D field-line prototype, all tier 2** (1D in space × (p, ξ)). Beam injection; an exactly conservative implicit collision operator; E∥ as a Lagrange multiplier (return current). Validate against Emslie's analytic thick-target results and RADYN-type Fokker–Planck results. Decide the coordinates (§3.3).
- **Stage 1: two tiers in 1D.** Switching with buffers and hysteresis; round-off conservation across tier changes; transition-region evaporation test (§3.4). Stages 0 and 1 could be a standalone JCP-type methods paper.
- **Stage 2: port to the 2D AMR/multirate code.** Tiers per block; multirate in p; density compatibility (§3.1).
- **Stage 3: 2.5D flare.** Energy partition, return current, loop-top source, HXR.

Practical compromises that cost no physics: electrons only, p_max ~ 1 MeV, tiers per block, a 1D prototype first.

---

### Stage 0 progress (2026-11-24)
Prototype in `proto1d/` (Python). Test 1 (collisions: exact conservation, discrete Maxwellian) passed. Test 2 (magnetic bottle): the face remap leaks 5–8× less than plain ξ-advection, but still ~1.4–2% per bounce from numerical μ-diffusion (piecewise-constant remap). That is not yet ≪ physical scattering at low density. **Accepted as a known limitation for now** (fine for 20–50 keV electrons in dense loops, so for energy partition; wrong for ≳100 keV trapping in low-density loop tops). Revisit later: grid check, then a μ-aligned ξ grid or a higher-order remap. Test 3 (beam + return current with E∥ as multiplier) passed: constraint exact (10⁻¹⁴), energy budget closed to 10⁻¹³, E∥ matches e·Γ_b/σ, beam loses ~1 keV over 10 Mm. Two findings: boundaries must be quasi-neutral (an open, extrapolating boundary carries the return current; a fixed reservoir gives ±4% charge errors); the cell-versus-face current mismatch is small but real (≤6×10⁻⁵ density drift in 0.5 s), so the φ correction is still needed for long runs. Test 4 (φ): n_e = n_i to round-off (6×10⁻¹⁶) with energy closed and physics unchanged; φ hides but doesn't fix bad boundaries (monitor its size). Test 5 (fluid + kinetic electrons, hot spot): energy and mass to 10⁻¹⁵; without φ, n_e − n_i reaches 3% under strong nonlocal heat flux, so **φ is required**; with φ, 10⁻¹⁵; ion-entropy partition error ~2×10⁻⁴; E∥ includes a thermoelectric part (~30% above −∂P_e∥/en). Test 6 (face-based E∥, option B): charge exact without φ, but the numerical diffusion of streaming reappears as a spurious cell current, field work (5× A's) and an erratic E∥, all ∝ Δs. **Decision: keep A+φ** (cell E∥ + transport-only φ); B only with low-diffusion streaming. Test 7: **second-order streaming** (MUSCL-MC + SSP-RK2) cuts the charge error and the φ correction 8–11× and removes first-order numerical conduction; second order at 100 cells beats first order at 400 cells → adopted as default. Test 8: **paired electron-pressure exchange** (force, compression and energy flux share faces; force pressure defined as the compression operator's energy response P̃ = −ΔW/(DΔt); time-centred u; mass diffusion does no work) makes the ion share of the exchange round-off; the negative ion-entropy error is gone, and what remains (+5×10⁻⁵) is positive-definite Rusanov viscosity → adopted. Considered and rejected: evolving θ = ln(T_e/T_i) (the two-species analogue of χ; overdetermined where f exists, inconsistent across tiers); kept as a diagnostic, along with total entropy production ≥ 0. Test 9: **second-order fluid** (MUSCL Rusanov + second-order e-advection, SSP-RK2 over all transport, paired exchange inside each stage) cuts the ion-entropy error a further 36–45× to ~10⁻⁶ (positive, ~second-order convergent); the RK averaging defect is ≥ 0 by convexity and ~10⁻⁸ → adopted (`Coupled.step2`). Tests 10–11: the electron share of shock heating is set by the discretization (~10–14%, and resolution-dependent with realistic collisions in 1D); the tier-2 W split is designed and deferred (§3.8). Test 12: **e-i energy exchange** in one implicit solve with e-e (splitting them loses 10–30% of the exchange); Braginskii rate to ~1%, exact energy, stiff-stable. Test 13: **physical pitch-angle rate** (e-e Chandrasekhar + e-i Lorentz) replaces the model in ξ-scattering when ions are present; the e-i half was missing and the model was 0.1–1.9× off; trapping requirement relaxed ~1.9× at 100 keV. Test 14: **physical e-e energy relaxation** (Rosenbluth D_pp = A n G(x)/v plus a stopping-power face factor κ) is now the default; beam slowing-down within 1% of Spitzer for E ≥ 3T even at Δln p = 0.1 (the model was 0.73–0.85× below 100 keV; without κ there is a ~1.1·Δln p deficit). Ready for thick-target validation. Details and lessons: `proto1d/README.md`.

## 6. Related work (to check before claiming novelty)
- **2.5D flare MHD:** Yokoyama & Shibata 1998/2001; Takasao & Shibata 2015–16; Shen, Lin & Murphy 2011.
- **MHD + nonthermal electrons:** Ruan, Xia & Keppens 2020 (MPI-AMRVAC, parameterized beams).
- **MHD + particles with feedback:** kglobal (Drake et al. 2019; Arnold et al. 2021; Yin et al. 2024); MHD-PIC (Bai et al. 2015; Mignone et al. 2018).
- **Passive transport:** Parker SDE on flare MHD (Kong, Guo, Chen et al.; Li, Guo et al. 2018); M-FLAMPA; EPREM; PARADISE.
- **Continuum kinetics:** Gkeyll (energy-conserving DG); Vlasiator (sparse velocity space, AMR); Hittinger & Banks 2013 (4D phase-space AMR); Bell/Reville Vlasov–Fokker–Planck + MHD (cosmic rays, harmonic expansion); spectral cosmic-ray MHD (Girichidis, Ogrodnik, Hopkins).
- **1D flare Fokker–Planck:** RADYN/Allred 2015; Kontar; Jeffrey; Minoshima; return current (Knight & Sturrock 1977; Emslie 1980; Alaoui & Holman 2017).
- **Theory:** Kulsrud kinetic MHD; Levermore maximum-entropy moment closures; Lemou & Mieussens 2008 (asymptotic-preserving micro-macro schemes); Taitano/Chacón conservative implicit Fokker–Planck.
- **Observations:** energy partition (Emslie et al. 2012; Aschwanden et al. 2017); EOVSA current-sheet field (Chen et al. 2020); Masuda source; Brazil plots (Kasper et al. 2002; Bale et al. 2009).

**Novelty claim (tentative):** a gyrotropic continuum electron model in (x, y, p, ξ), with degree-of-freedom AMR (two tiers) and multirate in both space and momentum, two-way coupled to finite-volume MHD with round-off energy conservation, E∥ as a discrete Lagrange multiplier (self-consistent return current), and unified conduction and beam heating, applied to flares.

---

## Governing equations

Moved to `equations.md` (full reference system, the quasi-neutral reduction, the proposed model, energy-exactness identities, neutrality magnitudes).

**Tests 22–23 (2026-11-28), conduction.** Heat flux vs Spitzer–Härm on a cos(πs/L) T ripple (walls), k λ_e = 0.003–1. With dt ≲ 0.2 τ the 1D transport reproduces the collision operator's own local coefficients (q 0.90–0.94 q_SH, E 0.87–0.93 E_Br), and nonlocal suppression sets in near k λ_e ≈ 0.03 (q/q_SH = 0.73 at 0.1, 0.45 at 0.3, 0.20 at 1). Two problems, both to fix before the stratified loop: (1) **dt ≫ τ**: the UGKS face flux's collisional limit uses ν_D alone, so q is 1.27× (dt = 5.5 τ) to 2.2× (55 τ) too large — the chromosphere is always in this regime; (2) **operator coefficients** (0D Spitzer problem): κ −9%, σ +9%, thermal force β = 0.46 vs 0.71, from the single fixed shape of the e-e momentum return. Candidate cures: a speed-to-speed momentum-return kernel (the e-e integral's own distribution of the returned momentum); a face-flux collisional limit built from the same operator (e.g. the 0D response per speed, precomputed per cell T).

**Follow-up (same day): the collision step itself is not dt-robust.** 0D Spitzer problem at dt = 0.5/5/50 τ: Lorentz (single implicit pitch solve) unchanged; full operator σ 2.13 → 5.4 → 36, β 0.46 → 0.12 → 0.01. Causes: energy/pitch operator splitting, and the momentum return applied after the implicit step (friction per step capped → σ ∝ dt). Three problems in all: (a) collision step not dt-robust, (b) face-flux collisional limit pitch-only, (c) momentum-return shape (β −36% even at small dt). Plan: one combined implicit collision solve per cell (energy + pitch + momentum return, low-rank), with the momentum returned to the right speeds; then a face flux consistent with that operator.

**Test 24 (2026-11-28): combined implicit collision step** (`Collisions.step_implicit_b`): energy + pitch + momentum return (as a rate) in one banded solve per cell + Sherman–Morrison, operator T root-found for exact energy. 0D coefficients identical at dt = 0.5/5/50 τ: σ 1.736, β 0.609, κ 2.843 (exact Z = 1: 1.96, 0.71, 3.20 → −11%, −14%, −11%; the split step converges to these as dt → 0, so earlier 'operator' numbers had splitting error). 1D conduction with dt ≪ τ matches the operator (q 0.899 vs 0.888). Remaining: (b) face flux collisional limit (+7% at 0.55 τ, 2× at 55 τ); (c) momentum-return shape → speed-to-speed recipe. Not yet the default; e-i energy exchange (`energy_ei_step_b`) not yet inside it.

**Test 25 (2026-11-28): face flux with the full collision operator** (`FaceField.lean`, `Collisions.lean_solve`). The lean picked up during a step is (1 − A)·L⁻¹(vξ ∂f₀/∂s) instead of −(1 − A)·vξ ∂f₀/∂s / ν_D, with L the operator of `step_implicit_b` built from the face plasma. It is linear in U about the previous field (two right-hand sides per face per step), and the UGKS structure is otherwise unchanged. 1D conduction with the combined collision step: q/q_SH = 0.888–0.894 from dt = 0.055 to 55 τ (before: 0.90 → 2.06), E/E_Br 0.935–0.938; the operator gives 0.888/0.941. Lorentz: 4.14–4.17 against the operator's 4.17. Using c_t alone (only the collided term) left +28% at 55 τ; the weight must be 1 − A. Open: +3.5% at dt ≈ τ (the free/collided split still uses ν_D); k λ = 1e-4 at 5.5 τ unsettled; the operator's own −11% (momentum-return shape) is next. Not yet the default.

**Test 26 (2026-11-29): exact field-particle e-e kernel** (`Collisions(mshape='kernel')`). The momentum e-e collisions give back is now the linearised Rosenbluth field-particle term Γ f_M[4πf₁ − H₁/v_t² + (2/v_t⁴)v_iv_j∂_ijG₁] for f₁ = F(v)ξ, which reduces to three running integrals over speed (I₃, I₅, J₀). They are carried as extra unknowns, so the implicit cell solve stays banded (one solve_banded + Sherman–Morrison, ~4× the nus-shape cost); the discrete kernel returns 99.96% of the lost momentum and the rest goes back with the nus shape, so momentum stays exact. 0D: σ 1.952, β 0.702, κ 3.144 (Z = 1 reference 1.96/0.71/3.20; 3.171 at 32 ξ cells), identical at dt = 0.5–50 τ. 1D conduction with the face lean: q/q_SH 0.982–0.988, E/E_Br 0.989–0.993 from dt = 0.055 to 55 τ. Default since Test 27.

**Test 27 (2026-11-30): new physics is the default.** Coupled code: combined implicit collision step with e-i energy exchange inside it (nested roots T_ee, T*), field-particle e-e kernel, full-operator face lean, ions on (`legacy()` restores the old path). Warm-start roots + cached sparsity made it ~2–4× the legacy wall time. Two bugs found: the kernel system needed Ruiz equilibration (nearly singular on most grids), and the kernel background must be the cell's Maxwellian, not N(v) (a beam answered its own drag). Regression: 0D, Test 12, Test 11, conduction unchanged; Test 19 σ now 1.00/0.96 × Spitzer, Ohm check 0.95/0.99; Test 21 E∥ now exceeds −∇P_e/(en) by the Braginskii thermal force (0.97 × 0.71∇T/e at 1 s), which the old ion-free default could not have.

**Before 2.5D (status 2026-11-30; thick target done 2026-12-01, Test 28).** ~~Thick-target validation~~ done (below). Stage 1 (two tiers in 1D, tier switching, TR evaporation) not started. Known gaps: trapping leak ~1.5–2% per bounce, tier-2 W shock split deferred (§3.8), the face lean only exists in face mode. The kernel's augmented banded solve (Ruiz-scaled) must be designed into the GPU version.

**Test 29 (2026-12-03): Ohm consistency for the tier-1/tier-2 interface** (`proto1d/ohm_capture.py`, `ohm_check.py`). Saved face problems from Test 19 (return current), Test 21 (hot spot, n = 10¹⁰, non-local) and a short collisional hot spot (n = 10¹¹, 0.04 s, ~2 min) re-solved with f replaced by f_G (all cells, and alternate cells = interface faces), compared with the tier-1 Ohm's law (q-form, operator-calibrated). Results: (1) f_G and interface faces reproduce the kinetic U exactly in collisional plasma, within 0.5–2.5% where q̂ ≲ 0.05 (Test 19 interior, n = 10¹¹ hot spot), 5–10% at q̂ 0.06–0.2 — the interface rule is sound. (2) Tier-1 Ohm's law in the collisional return current: 2.5% low (the beam's drag on thermal electrons, which tier 1 lacks; in the design the beam is tier 2). (3) Fed the *kinetic* q, the q-form thermal force is ×1.5–2 too large at the cold foot of a conduction front and in preheat, where q is carried by fast non-local electrons, while the ∇T form tracks the kinetic thermal force to 10–30%. Tier 1's own q cannot carry preheat, so the fair test of the q-form is tier 1 against itself (Stage 1); kept for now. (4) Preheat regions have small q̂: the switching trigger needs a tail measure (§1.5).

**Easy speed-up (2026-12-03; Fortran comes after this prototype stage).** The nested T_ee/T* roots of the implicit collision step are replaced by one 2D root (`Collisions._root2d`): both energy residuals are linear in the solution, so three solves around the warm start and an exact 3-point combination (weights from a 3×3 solve per cell) zero both — 7 instead of 13.5 linear solves per cell per step in a transient, 3 in a steady state. The face E∥ root widens its bracket ×4 and re-evaluates only the failing side. Test 21: 2.68 → 1.84 s/step; results equal to the committed code to 5×10⁻⁵ in E∥ after 79 steps (operator-T tolerance, same as before); energy exact. Note: Test 21 now differs from the saved `out/defaults` run by 0.66% in E∥ at 0.05 s; this predates the speed-up (the GMRES kernel solve, Test 28, after which Test 21 was not rerun).

**Test 28 (2026-12-01): collisional thick target and HXR.** Beam (δ = 4 and 6, 20–400 keV) in a stratified loop with reflecting ends, default operator. Brown's target-integrated electron spectrum and the thick-target HXR (Bethe–Heitler) have the right shape (photon index within 0.03) and are independent of pitch scattering, as theory requires. The absolute level is biased by the energy-bin width (upwind tail drag places slowing-down electrons half a bin high): +25% HXR at Δln p = 0.1 for δ = 4, +50% for δ = 6, 5% at Δln p = 0.025; the unscattered beam stops ~10% too deep. Kept as a known numerical effect; for absolute HXR use finer beam bins, or later a second-order tail drag / consistent emissivity. Found on the way: the kernel's augmented banded system is ill-conditioned (cond ~1e33 vs 1e7 for the physical system) and silently wrong on finer speed grids at dt ≫ τ; now solved by GMRES on the physical operator with the banded LU as preconditioner (1 iteration on the standard grid). **GPU note:** do not rely on the augmented direct solve; plan a Krylov solve with a cheap preconditioner, or reformulate the integrals so their recurrences contract.
