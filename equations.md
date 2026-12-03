# Governing Equations

*Companion to `design_notes.md` and `field_correction.md`. Started 2026-11-24.*

Conventions: Gaussian units; q_i = +e, q_e = −e; 2.5D means ∂/∂z = 0 with all three vector components kept. In 2.5D the field is B = ∇A_z × ẑ + B_z ẑ.

---

## 1. The full system (reference model)

Ion fluid + gyrotropic guiding-center electrons + full Maxwell. Not what we solve. It is the "most physical" model from which the proposed one is reduced.

### Ions
```
∂t ρ_i + ∇·(ρ_i u_i) = 0
∂t(ρ_i u_i) + ∇·(ρ_i u_i u_i + P_i) = e n_i (E + u_i×B/c) + R_ie
∂t ℰ_i + ∇·(ℰ_i u_i + P_i·u_i + q_i) = e n_i u_i·E + Q_ie          ℰ_i = ½ρ_i u_i² + ½tr P_i
```

### Electrons: guiding-center kinetics (Littlejohn), coordinates (X, v∥, μ)
μ is the adiabatic invariant, so there is no flux in μ.
```
∂t(B*∥ f) + ∇·(B*∥ Ẋ f) + ∂v∥(B*∥ v̇∥ f) = B*∥ C[f]

Ẋ   = [ v∥ B* + c E*×b ] / B*∥
v̇∥  = (q_e/m_e) E*·B* / B*∥
B*  = B + (m_e c v∥/q_e) ∇×b ,     E* = E − (μ/q_e)∇B

n_e = ∫ f dV ,   dV = (2π/m_e) B*∥ dv∥ dμ
W_e = ∫ (½ m_e v∥² + μB) f dV
J_e = q_e ∫ Ẋ f dV + c∇×M_e ,   M_e = −∫ μ b f dV
```

### Fields
```
∂t B = −c∇×E
∂t E =  c∇×B − 4π(J_i + J_e)
∇·B = 0 ,   ∇·E = 4πe(n_i − n_e)       (preserved by charge-conserving fluxes)
```

### Totals
```
Charge:   ∂t ρ_c + ∇·J = 0
Energy:   ∂t[ ℰ_i + W_e + (E²+B²)/8π ] + ∇·[ F_i + F_e + (c/4π)E×B ] = 0
Momentum: ∂t[ ρ_i u_i + E×B/(4πc) ] + ∇·[ Π_i + Π_e − T_EM ] = 0
          T_EM = [EE + BB − ½(E²+B²)I]/4π
```
- Energy is exact in guiding-center–Maxwell theory. Momentum is exact in symmetric directions (z in 2.5D).
- Electron polarization is O(m_e) and absent, so perpendicular polarization is carried by the ion inertia.

### Stiff scales (n = 10¹⁰ cm⁻³, T = 10⁷ K, B = 100 G, Δx = 50 km)
| Scale | Value |
|---|---|
| 1/ω_pe | ~2×10⁻¹⁰ s |
| λ_D | ~0.2 cm |
| d_e = c/ω_pe | ~5 cm |
| d_i | ~2 m |
| 1/Ω_i | ~10⁻⁶ s |
| Δx/c | ~2×10⁻⁴ s |

### Why MHD has no E²/8π
With E = −u×B/c, (E²/8π)/(½ρu²) = v_A²/c² ~ 10⁻⁴–10⁻³. Dropping the displacement current removes light waves, makes ∇·J = 0, and removes E²/8π from Poynting's theorem, all consistently. Boris-corrected MHD keeps it.

---

## 2. The reduction to the proposed model

1. **Drop the displacement current** (quasi-neutral limit). Then J = (c/4π)∇×B and ∇·J = 0. E²/8π and E×B/(4πc) are O(v_A²/c²) and dropped. Gauss's law is no longer an equation.
2. **Add ion and electron momentum with m_e → 0.** ρ_c = 0, so the Lorentz forces combine into J×B/c and E drops out of the momentum equation. u = u_i.
3. **Ohm's law from electron force balance:**
   E = −u×B/c + J×B/(enc) − ∇·P_e/(en) + R_ei/(en).
   The Hall and ⊥ pressure terms are O(d_i/L) ~ 10⁻⁶ and dropped. So **E = −u×B/c + E∥ b**, with E∥ set by the parallel current constraint.

Interpretation: "Ampère given" is not an extra assumption. It is the end state of the electron feedback loop (see `field_correction.md` §1–3), valid for d_e ≪ Δx and v_AΔt ≲ Δx.

---

## 3. The proposed model: quasi-neutral kinetic MHD with two-tier electrons

### Evolved, partition and derived quantities
| Evolved (conservative) | Evolved (partition, non-conservative) | Derived each step |
|---|---|---|
| ρ, ρu, total energy ℰ | ion anisotropy variable | J = (c/4π)∇×B |
| A_z, B_z | electron f (tier 2), or p∥e, p⊥e, q∥, q⊥ (tier 1) | E∥ (per face: a potential step, both tiers), φ (global cleaning), ion thermal energy by subtraction |

### Equations
```
(1) Mass        ∂t ρ + ∇·(ρu) = 0                                      n_e = n_i = ρ/m_i

(2) Momentum    ∂t(ρu) + ∇·[ ρuu + P_i + P_e + (B²/8π)I − BB/4π ] = ρg
                P_e = p⊥e I + (p∥e − p⊥e) bb       ← moments of f (tier 2) or tier-1 variables

(3) Field       ∂t B = ∇×(u×B) − c∇×(E∥ b)
                2.5D:  ∂t A_z = −c E_z  (with E_z = −(u×B)_z/c + E∥ b_z) ,  B_z from the in-plane E

(4) Energy      ∂t ℰ + ∇·[ (½ρu² + ε_i)u + P_i·u + q_i + F_e + (c/4π)E×B ] = ρu·g
                ℰ = ½ρu² + ε_i + W_e + B²/8π ,   E = −u×B/c + E∥ b
                W_e = ∫ ε f d³p ,   F_e = u W_e + P_e·u + q_e∥ b ,   q_e∥ = ∫ ε v ξ f d³p
                (f is defined in the plasma frame, hence the explicit P_e·u term)

(5) Electrons   (tier 2) focused-transport equation in (p, ξ), plasma frame — see §3b

(6) E∥          −e ∫ v∥ f dV = J∥ − e n u∥ ,    J = (c/4π)∇×B           (one scalar per cell)

(7) Ions        anisotropy variable χ_i = ln(P⊥ρ²/(P∥B³)) (ratio of CGL invariants):
                ∂t(ρχ_i) + ∇·(ρuχ_i) = ρ·[non-ideal-B term + relaxations]; isotropization and
                firehose/mirror relaxation act at fixed W (energy-neutral). See §3d.

(8) Cleaning    ∇·(σ∇φ) = ∇·J_raw + e(n_i − n_e)/Δt ,  applied as transport-only flux corrections
                (see field_correction.md)
```
Tier-1 electron moment equations: see §3c.

### Physics carried by the equations
- **E∥ creates no Poynting flux** (b×B = 0). B·∂tB/4π = −E∥J∥ exactly, so E∥J∥ moves energy **locally** from B to the electrons.
- **Electron energization along an orbit:**
  dε/dt = −e E∥ v∥ (parallel acceleration, return current) + μ(∂tB + u·∇B) (betatron) + m_e v∥² u·κ (Fermi), with κ = b·∇b.
  In the model these are the momentum-space fluxes of f.
- **E⊥ = −u×B/c** carries the ideal dynamics. Its electrostatic content propagates as Alfvén waves through the momentum equation.

### Energy exactness
ℰ is updated only by face fluxes and gravity, so it is exact by construction. The ion thermal energy is obtained by subtraction, ε_i = ℰ − ½ρu² − W_e − B²/8π, so any partition inconsistency shows up as spurious ion heating. Three discrete identities must hold:

| Identity | Guarantees |
|---|---|
| B²/8π change from −c∇×(E∥b) = electron gain from E∥ in the p-flux | exact E∥J∥ transfer (return current) |
| electron energy gain from the betatron/Fermi p-fluxes = work of P_e in the momentum equation | exact compression and contraction work |
| φ gradient is the exact adjoint of the divergence, and correction fluxes enter ℰ | the cleaning neither creates nor removes energy |

The first needs transpose-paired discrete curls (see `field_correction.md` §7). The second is a single p-flux ledger in the chosen (p, ξ) coordinates (design_notes §3.3).

### The density over-determination
ρ evolves by (1), and n_e by the zeroth moment of (5). They agree only through the flux compatibility maintained by E∥ and φ (`field_correction.md`).

---

## 3b. The electron kinetic equation in (p, ξ)  (decided 2026-11-24)

### Variables
f(x, t, p, ξ): electrons per d³x d³p. **p and ξ are measured in the local plasma frame** (moving with u), the only frame where f is gyrotropic. d³p = 2π p² dp dξ. Relativistic v(p), γ(p), ε(p) = √(p²c² + m²c⁴) − mc². The thermal core sits near p = 0 and is nearly isotropic: the electron drift relative to the ions, ~10⁴ cm/s, is far below v_te ~ 10⁹ cm/s.

### Equation (conservative form)
```
∂t f + ∇·[ (u + v ξ b) f ] + (1/p²) ∂p [ p² ṗ f ] + ∂ξ [ ξ̇ f ] = C[f]

ṗ = p [ (1−3ξ²)/2 · S − (1−ξ²)/2 · D ]  +  q E∥ ξ
ξ̇ = (1−ξ²)/2 · ξ (D − 3S)  +  q E∥ (1−ξ²)/p        [+ mirror: handled by the face remap, NOT in ξ̇]

D ≡ ∇·u ,   S ≡ bb:∇u  (parallel stretching rate) ,   q = −e
```
In continuous form the mirror term is ξ̇_mirror = −v(1−ξ²)/2 · b·∇ln B. In the scheme it is **replaced by the μ-preserving face remap** (below).

**Phase-space incompressibility:** ∇·(u + vξb) + (1/p²)∂p(p²ṗ) + ∂ξ ξ̇ = 0 exactly (the mirror term cancels vξ∇·b, using ∇·b = −b·∇ln B). So the finite-volume form conserves number exactly.

### Term meanings
| Term | Physics |
|---|---|
| u f | carried by the plasma (E×B) |
| vξ b f | streaming along b |
| −p(1−ξ²)/2·(D − S) in ṗ | betatron (perpendicular compression); D − S = −d ln B/dt for frozen-in flow |
| −p ξ² S in ṗ | Fermi (shortening field line, S < 0) |
| q E∥ terms | direct acceleration / return current |
| ξ(1−ξ²)/2·(D − 3S) in ξ̇ | pitch-angle change from compression and stretching |
| mirror (face remap) | converging field turns particles back; trapping |
| C[f] | drag, energy diffusion, pitch-angle scattering |

### Energy ledger
Multiply by ε and integrate (ξ-fluxes contribute nothing; dε/dp = v):
```
∂t W_e + ∇·( u W_e + q_e∥ b ) = − P_e : ∇u + E∥ J_e∥

P_e : ∇u = P⊥ (D − S) + P∥ S ,  P⊥ = ∫ (1−ξ²)/2 · p v f d³p ,  P∥ = ∫ ξ² p v f d³p ,  J_e∥ = q ∫ v ξ f d³p
```
- −P_e:∇u pairs with **u**·∇·P_e in the momentum equation, so the total-energy flux carries ∇·(P_e·u).
- E∥J_e∥ pairs with the B²/8π change from −c∇×(E∥b).
- **Discrete:** the p-flux energy change Σ F_{k+½}(ε_{k+1} − ε_k) is exact. Matching it to the fluid's u·∇·P_e at round-off needs the discrete ∇u used in D and S to be the **exact adjoint** of the discrete ∇·P_e in the momentum flux. Otherwise the mismatch is truncation-level ion heat (total energy stays exact).

### Dropped terms (decided)
- **Inertial terms of the accelerating frame** (∝ m_e Du/Dt). They are O(m_e), and their partner (electron inertia in the momentum equation and Ohm's law) was already removed by the m_e → 0 reduction. Keeping only one side would break partition exactness. Their physical effect, ~(u/v_te)² ≲ 10⁻², is largely supplied by the E∥ multiplier. They would also need Du/Dt (noisy at shocks, ambiguous under multirate). Bookkeeping: ρ = n(m_i + m_e), so the electrons' share of the bulk motion lives in the bulk variables.
- **Magnetic (gradient/curvature) drifts:** v_d/v ~ ρ_e/L ~ 10⁻⁸. The perpendicular current is accounted for through J = (c/4π)∇×B and the MHD momentum equation.

### Mirror force: μ-preserving face remap (decided)
The ξ change from mirroring is a **spatial** effect of streaming through a varying B at fixed p, so it is applied **when the streaming flux crosses a face**:
- At fixed p, μ conservation gives 1 − ξ_R² = (1 − ξ_L²)·B_R/B_L, with the sign of ξ kept. If the right-hand side exceeds 1, the electron **reflects** (ξ → −ξ, stays in L). Threshold |ξ| < ξ_c = √(1 − B_L/B_R).
- Per face, p bin and source ξ bin: map the bin edges, split at ξ_c, distribute the crossing part over the destination ξ bins by overlap (with a reconstruction inside the bin), and put the reflected part into the mirror-image bin at −ξ (symmetric ξ grid).
- **Exact number and exact energy** (p is unchanged). Trapped versus passing is decided sharply. No ξ-CFL from the mirror force. The remap matrix depends only on B_R/B_L, not on p, so it is built once per face and reused for all p bins.
- Applies **only to the streaming flux (vξb)**. Transport by the plasma flow (u) into a different B is the betatron effect, an energy change, and stays in the compression terms of ṗ and ξ̇, tied to the fluid ledger −P_e:∇u.
- Caveats: turning points snap to faces (about one cell); one interpolation per crossing. In 2.5D each x- or y-face uses its own two-cell B ratio.
- Plain ξ-advection of the mirror term is kept only as a switchable reference for the magnetic-bottle test.

### Discretization (proposed)
- **p:** finite volume, uniform in ln p (Δln p ≈ 0.1), from a tiny p_min to ~1 MeV. Fixed energy label ε_k per cell.
- **ξ:** finite volume on [−1, 1], non-uniform (finer near ±1 and the loss cone), symmetric about 0. The flux at ±1 vanishes.
- **Fluxes:** spatial upwind per (p, ξ) bin by the sign of (u + vξb)·n̂, with a limited reconstruction plus the face remap. p and ξ fluxes are upwind with ṗ, ξ̇ at momentum-cell faces from the cell's D, S, E∥.
- **Time:** explicit transport with multirate in p (streaming CFL); collisions implicit and local (exact conservation, discrete Maxwellian equilibrium).
- **Momentum boundaries (decided):** all closed (zero flux), so number and energy are exact with no sink.
  - **p_max closed**, tunable and set high (~10–30 MeV). It's cheap: on a log grid, 1 → 10 MeV adds only ~20 p bins, and above ~1 MeV electrons move at ≈ c, so there's no extra streaming time-step cost. Energy above 1 MeV is a fraction ~50^(−(δ−2)) of that above 20 keV (≈4×10⁻⁴ for δ = 4, ≈2×10⁻² for δ = 3).
  - **Watchdog:** monitor the number and energy fraction in the top bins of each tier-2 cell to catch pile-up. If triggered, raise p_max (adaptive range) or flag the run. Outflow is not used: physical escape in a flare is spatial (open-field boundaries), not in momentum.
  - **p_min:** closed, tiny. The core is nearly flat near p = 0 on a log grid.
  - **ξ = ±1:** zero flux automatically (1 − ξ² factor).

## 3c. Tier-1 electron equations (gyrotropic moments)  (decided 2026-11-24)

Tier-1 equations are **exact moments of the tier-2 kinetic equation** (§3b), so both tiers carry the same physics. Non-relativistic (tier 1 is used only for near-thermal plasma). Charge written as −e; q denotes heat flux. D = ∇·u, S = bb:∇u, ∂s = b·∇.

### Variables
| Quantity | Status |
|---|---|
| n_e | **evolved**, conservative. Face flux = ion number flux − J_face/e (+ φ correction). Stays = n_i to round-off in the tier-1 interior |
| Γ∥ (electron parallel flux rel. to plasma) | = −J∥/e, from the face current J_face (exactly divergence-free from nodal B_z) |
| E∥ | the current-constraint multiplier, in its m_e → 0 (Ohm's law) form. **On faces** (a potential step U_f, as in tier 2; decided 2026-12-03) |
| **W_e** | evolved, conservative (the energy partition in ℰ) |
| **χ_e = ln(P⊥ρ²/(P∥B³))** | evolved partition variable, conservative advection form ρχ_e (decided, §3d) |
| **q∥, q⊥** | evolved heat fluxes |

Derived: R ≡ P⊥/P∥ = e^χ B³/ρ², then P∥ = W/(½ + R), P⊥ = R·P∥.

Moments: P∥ = m∫v∥²f, P⊥ = (m/2)∫v⊥²f, q∥ = m∫v∥³f, q⊥ = (m/2)∫v∥v⊥²f, q_W = ½q∥ + q⊥.
Closure moments: r∥∥ = m∫v∥⁴f, r∥⊥ = (m/2)∫v∥²v⊥²f, r⊥⊥ = (m/4)∫v⊥⁴f.

### General moment rule
For any weight φ(v):  ∂t M_φ + ∇·(u M_φ + b∫v∥φ f) = ∫ f (v̇∥ ∂φ/∂v∥ + v̇⊥ ∂φ/∂v⊥) + ∫φ C[f], with
v̇∥ = −(v⊥²/2)∂s ln B − v∥ S − eE∥/m ,   v̇⊥ = (v⊥/2)[v∥ ∂s ln B − (D − S)].

### Equations
```
Ohm (parallel momentum, m_e→0):  E∥ = [ −b·∇·P_e + R∥ ] / (e n) ,  b·∇·P_e = ∂s P∥ − (P∥ − P⊥) ∂s ln B

Energy:      ∂t W_e + ∇·( u W_e + q_W b ) = − P⊥(D − S) − P∥ S + E∥ J_e∥ + Q_ei
Anisotropy:  ∂t(ρχ_e) + ∇·(ρ u χ_e) = ρ { −[∇·(q⊥b) − q⊥ ∂s ln B]/P⊥ + [∇·(q∥b) + 2q⊥ ∂s ln B − 2E∥J_e∥]/P∥
                                           − 3 (∂t ln B)_non-ideal }  +  relaxations (at fixed W)
             (all compression terms D, S cancel exactly: χ is passive in CGL flow)
Heat fluxes: ∂t q∥ + ∇·( u q∥ + r∥∥ b ) = − 3 q∥ S − 3 r∥⊥ ∂s ln B − 3(eE∥/m) P∥ + C_q∥
             ∂t q⊥ + ∇·( u q⊥ + r∥⊥ b ) = − q⊥ D + (r∥⊥ − r⊥⊥) ∂s ln B − (eE∥/m) P⊥ + C_q⊥
```
J_e∥ = −eΓ∥. Checks: q = 0 and no collisions gives CGL. In the q equations the E∥ terms combine with ∇·(r b) through Ohm's law into a ∂sT drive; with C_q ≈ −ν_q q this gives Spitzer–Härm in steady state, while the evolution is hyperbolic and saturating.

### Collision and relaxation terms
| Term | Form | Conserves |
|---|---|---|
| e–e isotropization | relax R = P⊥/P∥ toward 1 at fixed W (ΔP⊥ = −½ΔP∥), then reset χ | W |
| firehose/mirror limiter | same form, ν_inst active beyond thresholds | W |
| e–i exchange Q_ei | into W; −Q_ei to ions | total (ions by subtraction) |
| friction R∥ (+ thermal force) | in Ohm's law, so in E∥. **q∥ form** (decided 2026-12-03): R∥ = (m/τ_e)[c_Γ Γ∥ + c_Q Q/T], Q = energy flux (plasma frame); c_Γ, c_Q calibrated from tier 2's own operator (0D drive runs: −1.22, 0.221 on the standard grid ⇔ σ 1.94, β 0.703, κ 3.17, Onsager-consistent) | appears as E∥J_e∥ (field → electrons, exact) |
| heat-flux relaxation C_q | −ν_q q + thermal-force coupling | — (q is a flux) |

### Conservation structure
1. **Evolve (W, χ), not (P∥, P⊥):** the ±q⊥∂s ln B mirror terms cancel exactly in W (analytically and discretely); mirror physics lives only in the partition χ.
2. Every W source is half of a pair: −P_e:∇u ↔ u·∇·P_e (adjoint ∇u ↔ ∇·P discretization, as in tier 2); E∥J_e∥ ↔ B²/8π change from −c∇×(E∥b); Q_ei ↔ ion heat.
3. Total-energy flux gets u W_e + P_e·u + q_W b (same as tier 2).
4. **Relativistic subtlety:** tier 2's W uses relativistic ε(p); tier 1 uses W = ½P∥ + P⊥. **W is the exact quantity in both tiers**; tier-1 pressures come from W non-relativistically (an O(T/mc²) ~1% error in force at 5 keV, never in energy).

### Closure (decided): Grad-type gyrotropic
With c∥² = P∥/(mn), c⊥² = P⊥/(mn):
```
f_G = f_biM · { 1 + (q∥/(6P∥c∥)) [ (v∥/c∥)³ − 3(v∥/c∥) ] + (q⊥/(P⊥c∥²)) v∥ [ v⊥²/(2c⊥²) − 1 ] }
```
- Reproduces n, Γ∥, P∥, P⊥, q∥, q⊥ exactly. The corrections add no current, pressure or energy, and q∥ and q⊥ don't contaminate each other.
- Odd corrections, so the even fourth moments are the bi-Maxwellian values: **r∥∥ = 3P∥²/(mn), r∥⊥ = P∥P⊥/(mn), r⊥⊥ = 2P⊥²/(mn).**
- **The same f_G is the tier-1 → 2 reconstruction.** Linear in its coefficients, so the discrete moment match on the (p, ξ) grid is a small linear solve, plus a slight T adjustment so the discrete W is exact.
- **Rationale:** tier 2 takes over before f is far from Maxwellian, so tier 1 only needs to be accurate near equilibrium. Maximum entropy's advantages (large q) are in the regime handed to tier 2, and it is ill-defined with only third moments (needs a quartic moment).

### E∥ at faces and the interface face (decided 2026-12-03)
- **Tier-1 interior face:** U_f = e(φ_R − φ_L) = [ (P∥R − P∥L) − R∥ Δs ] / n_f  (keV; B uniform; add the mirror term otherwise). The flux through the face is set directly (ion flux − J_face/e), so the current is exact by construction and U is passive. Field work U_f Γ_f, split half to each neighbour (the total is what pairs with B²/8π).
- **Tier-2 | tier-1 interface face:** the tier-2 rule. Right-movers from the real f of the tier-2 cell, left-movers from f_G of the tier-1 cell; U is the root that makes the net electron flux equal the target. The tier-2 cell adds the incoming electrons bin by bin, the tier-1 cell adds the moments (n, W, χ, q∥, q⊥ fluxes) of the outgoing ones; the field work is booked once. Number, energy and current cross exactly.
- Tier-1 Ohm's U at that face: only the root's first guess and a live health check (|U_kinetic − U_Ohm| large ⇒ tier 1 is not valid there).
- Ohm-consistency check (`proto1d/ohm_check.py`, design_notes Test 29): in collisional plasma f_G and the interface face reproduce the kinetic U exactly; 1–2.5% where q̂ ≲ 0.05.

### Validity → tier switching
Normalized heat flux q̂∥ = q∥/(P∥c∥), q̂⊥ = q⊥/(P⊥c∥). f_G goes negative at q̂ ~ a few tenths; hyperbolicity is lost around q̂ ~ 0.5–1 (to be checked); realizability (r ≥ q²/P + P²) fails at q̂ ≈ 1.4.
| Direction | Trigger |
|---|---|
| tier 1 → 2 | q̂ > ~0.2–0.3, or f_G negative within the resolved velocity range, or a tier-2 neighbour sending a tail in |
| tier 2 → 1 | q̂ small **and** tail factor K = r∥∥(f)/[3P∥²/(mn)] ≈ 1 **and** small relative entropy vs f_G; with hysteresis |

Fallback only if tier 2 is unavailable: a q̂ limiter in tier 1 (it changes only fluxes, so conservation is unaffected).

Physical regimes: quiet corona (Kn ~ 0.01) and chromosphere/transition region (collisional) have tiny q̂, so tier 1 is fine. Hot flare loops (Kn ~ 0.1) are marginal and usually tier 2. Current sheet and beams are tier 2.

## 3d. The anisotropy variable χ  (decided 2026-11-24, ions and tier-1 electrons)

**Problem.** At a shock the conservation laws fix the total heating, but P∥ + 2P⊥ is the only conserved combination. The ∥/⊥ split is one extra unknown with no extra conservation law, so a one-parameter family of downstream states satisfies Rankine–Hugoniot. The evolved anisotropy variable picks one.

**Choice.** χ = ln(s⊥/s∥) = ln(P⊥ρ²/(P∥B³)), the log-ratio of the CGL invariants s⊥ = P⊥/(ρB) and s∥ = P∥B²/ρ³.
- In CGL flow (no heat flux, no collisions, ideal B), dχ/dt = 0 exactly: the compression terms cancel. So **ρχ is a conserved density with flux ρuχ**, the extended system is in full conservation form, and the jump condition [χ] = 0 completes Rankine–Hugoniot. **The downstream split is unique and independent of the scheme.**
- Downstream ratio: P⊥/P∥ = e^χ B³/ρ², from the actual discrete jumps in ρ and B; magnitude from total energy. Irreversible heat is split in the CGL ratio. Perpendicular shock: P⊥/P∥ grows by r. Parallel shock: it shrinks by r².
- P∥ and Δ = P∥ − P⊥, by contrast, carry **non-conservative products** (P·S) inside the shock. Their downstream values depend on the numerical shock structure (scheme-dependent, though converged in N).
- Species split: electrons get only compressional (≈ adiabatic) heating at an unresolved shock; irreversible heating goes to ions (by subtraction). Optional later: a shock-electron-heating fraction f_e(M) and a θ_Bn-dependent ∥/⊥ model.
- Caveat: ln B is singular at nulls. Regularize at the X-line together with its resistivity model.

**1D test** (`tests/aniso_shock_1d.py`; HLL + MUSCL, wall-driven fast shock, identical conservation laws, three variables: `ppar` = P∥ (the variable SWMF/BATS-R-US evolves), `delta`, `chi`). Downstream P⊥/P∥ behind the fast shock:

| Case | P∥ | Δ | χ |
|---|---|---|---|
| β_up = 2, θ = 45°, no limiter | ~4.9 | ~2.3 | ~1.56 |
| β_up = 2, θ = 80°, no limiter | ~5.6 | ~3.06 | ~2.50 |
| β_up = 0.1, M ~ 3, θ = 80°, no limiter | ~80 | ~3.9 | ~2.9 |
| weak low-β shock (U = 1, β_up = 0.1), θ = 45°, no limiter | 7.40–7.58 | **1.74–1.83** | **1.664–1.667** |
| same, θ = 80°, no limiter | 6.816–6.819 | **1.92–1.99** | **1.981–1.982** |
| weak low-β, θ = 45°, limiters ON | ~2.45 | ~1.10 | ~1.03 |
| weak low-β, θ = 80°, limiters ON | ~4.04 | ~1.95 | ~1.98 |
| strong shocks (downstream β ≳ 3), limiters ON | all three agree to ~1% (marginal stability dominates) | | |

Ranges in the weak-shock rows are over three reconstructions (first order, minmod, MC) at N = 800. Findings:
1. All three converge with resolution (200 → 1600). The earlier worry that they would be "resolution-dependent" was wrong; the real issue is **scheme dependence**.
2. **χ is scheme-independent** (≤0.2% spread). Δ varies 4–5%; P∥ ~2% (near-perpendicular: its source nearly vanishes).
3. The three variables give **very different** downstream anisotropy. The P∥ variable puts almost all irreversible heat into P⊥, giving extreme mirror-side states. Without limiters at low β it produced ratios of 80–1000 and broke down.
4. With limiters, high downstream β makes the choice irrelevant. At **low downstream β** (thresholds wide, e.g. a weak flare termination shock) the choice still changes P⊥/P∥ by a factor of 2–4.
5. Quasi-parallel (10°) cases are firehose-unstable without limiters, so all variables are noisy, χ the most. χ applies the CGL parallel-compression split (P⊥/P∥ shrinks ~r²) to all the heat, giving downstream P⊥/P∥ ≈ 0.6–0.7 with (P∥ − P⊥)/B² ≈ 1.2 and 56–61% of the cells firehose-unstable. P∥ and Δ happen to deposit more heat into P⊥ and mostly stay stable. Beyond the threshold the transverse waves have ω² = k²(B² − (P∥ − P⊥))/ρ < 0, so the system is **ill-posed**: growth ∝ k, fastest at the grid scale, worse at higher resolution. That's the signature seen. It is the correct mathematical consequence of the downstream state, not a bug, and physically plausible (quasi-parallel shocks are firehose-active downstream). With limiters all three agree (P⊥/P∥ ≈ 0.92) and are smooth. **Limiters are mandatory, and with χ they will often be active behind quasi-parallel shocks.**
6. The plateau next to the wall carries the start-up "wall heating" artifact (a few % scheme dependence even for χ); use the fast-shock plateau for comparisons.

## 4. Neutrality in a flare: magnitudes
| Field | E (statV/cm) | Scale | δn/n |
|---|---|---|---|
| reconnection v_in B/c (100 km/s, 100 G) | ~0.03 | 1000 km | ~10⁻¹¹ |
| same field at d_i | ~0.03 | ~2 m | ~10⁻⁶ |
| Hall field v_A B/c | ~0.7 | ~2 m | ~10⁻⁵ |

The density is neutral, yet E is large and dynamically important: the constraint holds, and E (the multiplier) does the physics.

---

## 5. To be written
- The collision operator C[f] and electron-ion exchange R_ie, Q_ie.
- Gravity and boundary conditions (chromosphere, top and side boundaries).
