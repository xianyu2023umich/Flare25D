# Current, E∥ and φ: How the Field Constraints Are Maintained

*Companion to `design_notes.md` and `equations.md`. Started 2026-11-24.*

This file records how the model keeps **J ≈ (c/4π)∇×B** and **∇·J = 0 (n_i = n_e)** without generating false charge or field energy, and how the corrections enter each species' fluxes.

---

## 1. The physical picture

### 1.1 In reality there is no constraint, only a fast feedback loop
The real Ampère–Maxwell law

  ∂E/∂t = c∇×B − 4πJ

**allows** J ≠ (c/4π)∇×B: the difference is the displacement current. A mismatch makes E grow; E accelerates the light electrons; their current removes the mismatch; they overshoot slightly and oscillate. It's a spring: ∇×B sets the equilibrium, E is the stretch, electron inertia is the mass. Correction time ~1/ω_pe ~ 10⁻¹⁰ s.

- **B barely moves**: changing B costs far more energy than nudging electrons, so the electrons do the correcting. B changes only on MHD timescales.
- The leftover mismatch is the displacement current, ~(u/c)² ~ 10⁻⁶ of J. So in a real flare J = (c/4π)∇×B holds to about one part in a million.

### 1.2 Charge imbalance is the same loop
Taking the divergence of Ampère–Maxwell, ∇·J ≠ 0 means ∇·E changes, which means charge appears. **Charge imbalance and current mismatch are two views of the same displacement current**, corrected by the same E and the same electron inertia in ~1/ω_pe.

| | Charge imbalance | Current mismatch |
|---|---|---|
| What's wrong | net charge (∇·J ≠ 0) | J ≠ (c/4π)∇×B, no net charge |
| Part of Ampère–Maxwell | divergence (Gauss's law) | curl-type part |
| E shape | from + to − charge (electrostatic) | follows the mismatch, mostly along B |
| Who fixes it | electrons ∥ B; ions (polarization) ⊥ B | the same |
| Timescale | ~1/ω_pe | the same |

### 1.3 Stiffness: what it costs if the field absorbs a mismatch
| Constraint | Energy if absorbed by the field | Ratio (field / particles) | Flare value at Δx ~ 50 km |
|---|---|---|---|
| ∇·J = 0 (charge) | E²/8π | ½(δn/n)²(L/λ_D)² of thermal | (L/λ_D)² ~ 10¹⁵ |
| J = (c/4π)∇×B, ∥ | δB²/8π | (L/d_e)² | ~10¹³ |
| J = (c/4π)∇×B, ⊥ | δB²/8π | (Δx/(v_AΔt))² vs ion polarization | ≥1 for explicit MHD |

Numerical charge imbalance is catastrophic: δn/n = 10⁻⁶ on a 50 km cell corresponds to ~300 times the thermal energy in E²/8π. Real flares sit at δn/n ~ 10⁻¹¹.

### 1.4 Principle: prevent within the step, never relax afterwards
Real plasmas **prevent** imbalance: the restoring force acts continuously. A scheme that lets ∇·J ≠ 0 or a current mismatch build up first (into charge, E or B) and damps it later dumps enormous spurious energy. **Every correction is applied to the fluxes in the same step, before any charge or field error exists.** Prevention costs ~½ n m_e v_corr², with v_corr ~ (δn/n)Δx/Δt, which is ~10⁻¹¹ of thermal.

### 1.5 Physics versus numerics
> **Physical processes are sources between partitions** (collisions, instability limiters, E∥J∥, compression work).
> **Numerical constraint maintenance is pure flux-form transport.** It never heats and never does work.

### 1.6 Both tiers, same constraints, different form (2026-11-24)
| | Tier 2 (f) | Tier 1 (moments) |
|---|---|---|
| **E∥** | root-find: E∥ in the p/ξ fluxes of f, chosen so ∫v∥f after the update = −J∥/e | the same constraint on the parallel-momentum moment; with m_e → 0 it becomes Ohm's law, E∥ = [−b·∇·P_e + R∥]/(en) |
| **φ** | correction = uniform shift of f along b | correction = the same shift applied to n_e, W_e, Δ_e, q∥, q⊥ |
| **residual source** | nonzero (kinetic transport of f) | **zero by construction** in the interior: electron face flux = ion flux − J_face/e, J_face exactly divergence-free |
| **n_e** | evolved (moment of f) | **evolved** too (not slaved), so it can accept φ corrections |

The φ equation is solved **over the whole domain**: its correction spreads into tier-1 cells even though they generate no residual. Tier 1 shows the consistent way to impose the current: through the **face** current J_face. Tier 2's E∥ target should follow suit (see open issue 1, the two notions of current).

---

## 2. The unified correction equation

**Question:** what correction field E_c, applied during one step, makes Ampère's law hold at the end of the step? Let * denote values before the correction.

1. **E_c pushes particles, so it changes J.** For electrons, m_e dv/dt = −eE_c ⇒ δJ = (n e²Δt/m_e)E_c. In general, J^(n+1) = J* + σ·E_c, where σ is the **step conductivity** ("how much current one step of E produces").
2. **E_c changes B** (Faraday): B^(n+1) = B* − cΔt∇×E_c, so (c/4π)∇×B^(n+1) = (c/4π)∇×B* − (c²Δt/4π)∇×∇×E_c.
3. **Require (c/4π)∇×B^(n+1) = J^(n+1):**

```
σ·E_c + (c²Δt/4π) ∇×∇×E_c = R ,     R ≡ (c/4π)∇×B* − J*
  (particles fix it)  (B fixes it)    (mismatch before correction)
```

Step conductivity tensor:
```
σ ≈ σ∥ bb + σ⊥ (I − bb)
σ∥ = n e² Δt / m_e            (electrons; with collisions n e² / [m_e(ν_e + 1/Δt)])
σ⊥ = ρ c² / (B² Δt)            (ions, polarization drift v_p = (c/(Ω_i B)) dE⊥/dt)
     (+ Pedersen conductivity in the partially ionized chromosphere)
```

Caveats: schematic. Exact factors depend on the time discretization (midpoint gives Δt/2 in places), and the response is assumed linear over one step. It neglects the displacement current because Ampère is *imposed* at the end of the step; it is the limit where the physical ω_pe loop has finished within Δt.

---

## 3. Three projections of the one equation

### 3.1 Along b → E∥ (local, per cell)
```
σ∥ E_c∥ + (c²Δt/4π) b·∇×∇×E_c = b·R
curl-curl / σ∥ ~ (d_e/Δx)² ~ 10⁻¹³   ⇒  drop
E∥ = b·R / σ∥ = [ (c/4π)(∇×B*)∥ − J*∥ ] / σ∥
```
- One scalar per cell: the E∥ multiplier.
- **Kinetic version:** root-find E∥ so that the electron parallel current after the update equals (c/4π)(∇×B)∥ − J_i∥. The linear formula is the first Newton step, with σ∥ = ∂J∥/∂E∥ from f (exactly n e²Δt/m_e for a collisionless shift).

### 3.2 Across b → done by the MHD momentum equation
```
σ⊥ E_c⊥ + (c²Δt/4π) [∇×∇×E_c]⊥ = R⊥
curl-curl / σ⊥ ~ (v_A Δt / Δx)²  ≤ 1 for explicit MHD
```
Ion inertia (polarization) absorbs the perpendicular mismatch. **The MHD momentum equation with J = (c/4π)∇×B in J×B does exactly this**, so there's no separate solve. (With implicit steps where v_AΔt ≫ Δx, the curl-curl term matters: B responds through Alfvén waves, and a global solve is needed.)

### 3.3 Divergence → φ (global, residual)
```
∇·(σ·E_c) = ∇·R = −∇·J*          (∇·∇×(·) = 0 exactly)
E_c = −∇φ (electrostatic part)  ⇒
∇·(σ ∇φ) = ∇·J* + e (n_i − n_e)/Δt      (with residual feedback)
```

### 3.4 Why φ is only a residual
If 3.1 and 3.2 were applied to **the same discrete current the continuity equation uses**, the current would equal (c/4π)∇×B exactly, ∇·J = 0 identically, and φ = constant. φ ≠ const only because of discrete differences:
- E∥ acts on the **cell** current; continuity uses **face** fluxes;
- the ions' perpendicular current comes through the MHD momentum equation; the electrons' perpendicular transport comes from their own drift fluxes.

**φ therefore measures the inconsistency between the cell-level and face-level currents.** Its size in the prototype is a direct diagnostic.

| Projection | Dominant term | Result | Done by |
|---|---|---|---|
| along b | σ∥ (electrons), ratio (d_e/Δx)² | E∥ = b·R/σ∥ | local root-find per cell |
| across b | σ⊥ (ions), ratio (v_AΔt/Δx)² | ⊥ current from ion inertia | MHD momentum equation |
| divergence | curl-curl vanishes exactly | ∇·(σ∇φ) = ∇·J* | global solve; nonzero only from discrete inconsistency |

---

## 4. E∥ and φ: their relation

**Two different ways to split E:**
- **origin:** electrostatic −∇φ (from charges; can't drive current around a closed loop) versus inductive −(1/c)∂A/∂t (from changing B);
- **response:** along b (electrons) versus across b (ions).

Physically, E∥ = −b·∇φ − (1/c)b·∂A/∂t contains both: ambipolar and potential-drop fields, plus the reconnection and return-current induction. **In 2.5D, E_z is purely inductive**, since ∂φ/∂z = 0.

| | E∥ (multiplier) | φ (cleaning) |
|---|---|---|
| Represents | the whole physical parallel field (electrostatic + inductive) | the numerical leftover after E∥ and MHD |
| Determined by | local current balance per cell | global charge balance on faces |
| Solve | one scalar per cell | global anisotropic elliptic |
| Direction | along b | electrons along b, ions across b |
| Applied as | a real force: momentum-space flux of f; and in Faraday's law | an extra transport flux only |
| Does work | **yes**: E∥J∥ moves energy B → electrons | **no** |
| Changes B | yes | **no**: −∇φ has zero curl, even discretely (§7) |
| Size | physical, can be large | truncation level |

**Sequence in one step:**
1. Along b, compute E∥; across b, the MHD momentum update. Together: J ≈ (c/4π)∇×B. Ideally that already gives ∇·J = 0.
2. Discretization leaves a small ∇·J residual, removed by a purely electrostatic φ, as a transport-only flux correction.

**Design goal:** make the E∥ constraint act on the **same face-based current** the continuity equation uses. Then the parallel part of φ disappears, and φ shrinks to a small perpendicular cleanup.

---

## 5. The φ correction in detail

### 5.1 Mobilities (who moves)
| Species / direction | Step conductivity | Where it dominates |
|---|---|---|
| electrons ∥ b | n e²/[m_e(ν_e + 1/Δt)] | nearly always the largest |
| ions ⊥ b, polarization | ρc²/(B²Δt) | corona |
| ions ⊥ b, Pedersen | from ion-neutral collisions | chromosphere |
| electrons ⊥ b | ~0 (E×B carries no net current) | — |
| ions ∥ b | small (m_i) | — |

This is the current-continuity (vorticity) equation of ionospheric and quasi-neutral fluid models, and the quasi-neutrality equation of gyrokinetics.

### 5.2 Energy: zero net work
With the discrete gradient the exact adjoint of the discrete divergence (summation by parts):

  Σ_faces J_final·(−∇φ) = Σ_cells φ ∇·J_final = 0

Locally E·δJ = −E·J_raw: energy is only redistributed (with frictional heating where the mobility is collisional), magnitude ~|δJ|²/σ. In our scheme φ is applied as **pure transport** (§6), so not even that redistribution is applied as work.

### 5.3 Refinements
1. **Correct the final fluxes:** per RK stage, and consistently on the **composite** AMR/multirate grid. Refluxing (coarse flux replaced by the time-summed fine fluxes) otherwise reintroduces ∇·J ≠ 0 next to coarse-fine interfaces.
2. **Residual feedback:** the iterative solve leaves ∇·J_final = r and charge eΔt·r. The term e(n_i − n_e)/Δt in the right-hand side removes accumulated mismatch at the next step, so a moderate tolerance suffices. In the quasi-neutral model a small δn never becomes field energy, so it's harmless. (In full Maxwell it would become E² and need near-machine-precision tolerance.)
3. **Low density:** cap |v_c|Δt/Δx in near-vacuum cells and pass the unapplied remainder to the next right-hand side.
4. **Boundaries:** default Neumann (no correction current through the boundary). Dirichlet is possible if the chromospheric bottom acts as a charge reservoir.

---

## 6. How each species' fluxes are modified (pure transport)

**Step 0, correction velocities:** δJ_s,n = −(σ_s,nn ∂_nφ + σ_s,nt ∂_tφ). The tangential term needs a wider, symmetric anisotropic stencil (Günter-type, as in field-aligned conduction). Then δΓ_s = δJ_s,n/q_s and v_c,s = δΓ_s/n_s,up, with the upwind side chosen by the sign of δΓ_s.

**Ions (MHD fluid), across b:**
```
δF_ρ     = m_i δΓ_i
δF_ρu    = u_up · δF_ρ
δF_E,i   = (ℰ_i)_up · v_c,i        (energy density only; no p·v_c work term)
δF_aniso = (anisotropy variable)_up · v_c,i
```
Use the same upwind state as the Riemann solver. B is untouched, and there is no δJ×B force.

**Electrons, tier 2 (f), along b:** a uniform shift of the whole distribution, δF_f(p, ξ) = v_c,e·f_up(p, ξ). It sums exactly to δΓ_e, carries W_e and the distribution's shape, and is positivity-safe. Rejected: an E-like acceleration in momentum space (that is work). Only if φ is ever meant to be physical: a velocity-weighted (Spitzer–Härm) shift with a thermoelectric energy flux.

**Electrons, tier 1 (moments):** δF_n = δΓ_e; δF_W,e = (W_e/n_e)_up δΓ_e; p∥, p⊥, q∥, q⊥ advected with v_c,e.

**Total energy:** δF_E,total = δF_E,i + δF_W,e. Every partition's correction flux must also enter any conserved total that contains it.

| What | Correction |
|---|---|
| ion mass, momentum, energy, anisotropy | advect upwind densities with v_c,i (across b) |
| electron f (tier 2) | v_c,e·f_up, uniform over (p, ξ) (along b) |
| electron moments (tier 1) | same shift applied to the moments |
| total-energy flux | sum of the species' correction energy fluxes |
| B, J×B force, momentum-space fluxes | untouched |

---

## 7. Discrete layout: exact div(curl) = 0 and curl(grad) = 0

### 7.1 The discrete de Rham sequence
```
 nodes  ──grad──▶  edges  ──curl──▶  faces  ──div──▶  cells
 (φ)              (E, A)            (B, fluxes)       (charge, ρ)
```
- grad: edge value = φ(end) − φ(start)
- curl: face value = circulation of edge values around the face (Stokes)
- div: cell value = sum of outward face fluxes (Gauss)

**div(curl) = 0** (each edge is shared by two faces of a cell, traversed in opposite directions) and **curl(grad) = 0** (node differences telescope) hold exactly, from topology, on any grid. Constrained transport is an instance of this.

### 7.2 2.5D current from nodal B_z
Charge lives in cells, so J must live on faces as the curl of an edge quantity. In 2D the z-edges are nodes, and only B_z matters for the in-plane current:
```
J_x(face i,   j) =  (c/4π)[B_z(i,  j+1) − B_z(i,  j)]/Δy
J_x(face i+1, j) =  (c/4π)[B_z(i+1,j+1) − B_z(i+1,j)]/Δy
J_y(face j,   i) = −(c/4π)[B_z(i+1,j)   − B_z(i,  j)]/Δx
J_y(face j+1, i) = −(c/4π)[B_z(i+1,j+1) − B_z(i,j+1)]/Δx
```
The net outflow cancels exactly for **any** nodal B_z values. B_z is the stream function of the in-plane current, and integral Ampère on each face gives current = circulation of B around the face. If B_z stays cell-centred, interpolate to nodes (e.g. average the 4 cells) and difference: still exact.

### 7.3 Benefits
1. **φ can't change B, even discretely:** the discrete −∇φ lives on edges with zero discrete curl.
2. **Energy exactness:** if the Faraday curl (E on edges → B on faces) and the Ampère curl are **exact transposes** (primal/dual, as in Yee's scheme), the discrete Poynting theorem holds exactly. This is what makes the E∥J∥ transfer B → electrons exact. With cell-centred B_z, the B_z update must use the transpose of the interpolate-then-difference operator.
3. **φ cleaning has the right adjoint:** its grad is the transpose of the div, hence zero net work.

### 7.4 AMR and multirate
- Coarse/fine levels must carry identical shared node and edge values (the same rule as A_z and EMFs in CT). Hanging nodes get the standard CT treatment.
- Time-integrated node and edge values (∫B_z dt, ∫E_z dt) are still node and edge values, so the accumulated register fluxes keep div(curl) = 0. Use node registers like the existing EMF registers.
- A collocated alternative (centred differences commute on a uniform grid) is not a face-flux divergence, fails at coarse-fine boundaries, and allows checkerboard modes. Prefer the staggered layout.

---

## 8. Field-related part of one time step
1. Raw fluxes: MHD Riemann fluxes (with P_e from the electrons); electron spatial fluxes (streaming, E×B = u⊥, magnetic drifts); momentum-space fluxes (mirror, betatron, Fermi).
2. **E∥ per cell:** root-find so that the post-update electron parallel current = (c/4π)(∇×B)∥ − J_i∥.
3. **Apply E∥** with the same discrete value in the p-flux of f and in Faraday's law, −c∇×(E∥b). E∥J∥ is an internal transfer B → electrons inside the total energy.
4. **φ cleaning:** from the final face fluxes, solve ∇·(σ∇φ) = ∇·J_raw + e(n_i − n_e)/Δt and add the advective correction fluxes (§6).
5. Update all conserved variables with the corrected fluxes. In multirate, these go into the flux registers.

---

## 9. Open issues (field coupling)
> **Decision (2026-11-24): start with simple time stepping.** One global Δt for all AMR levels, all cells and all (p, ξ) bins (no spatial multirate, no momentum multirate). The φ solve is then a composite-grid solve per step/stage with no time-level mismatch at coarse-fine faces. Multirate is deferred as a later optimization; keep every correction in flux and node-register form so it can be added without redesign.
1. **The two notions of current:** the cell-centred J∥ (E∥ constraint, E∥J∥ transfer) versus the face current (continuity, φ). Making them the same discrete object removes the parallel part of φ.
2. **The composite-grid / multirate φ solve:** consistency through refluxing when levels have different Δt (a composite solve at syncs, or per-level solves plus a synchronization correction).
3. **The symmetric anisotropic stencil** for n̂·σ·∇φ on AMR, adjoint to the divergence across coarse-fine faces.
4. **Preconditioning:** σ_e∥/σ_i⊥ is enormous. Use field-aligned preconditioning (in 2.5D, field lines are A_z contours).
5. **B_z placement:** nodal (Yee-like, exact transpose pairing for free) versus cell-centred with a transposed interpolation operator.
6. **Prototype diagnostics:** the size of φ, the drift of n_i − n_e, and how much E∥ alone reduces ∇·J_raw.
