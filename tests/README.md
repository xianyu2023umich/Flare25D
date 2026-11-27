# Tests

## aniso_shock_1d.py — anisotropy variable at shocks (2026-11-24)

1D anisotropic (CGL-type) MHD, HLL + MUSCL + SSP-RK2. A uniform plasma flows into a reflecting wall, launching a fast shock. All methods share identical conservation laws (mass, momentum, B, total energy). They differ only in the extra anisotropy variable: `ppar` (P∥, as in SWMF/BATS-R-US), `delta` (P∥ − P⊥), `chi` (ρ·ln(P⊥ρ²/(P∥B³)), passive). No heat flux. Energy-neutral firehose/mirror limiters are optional.

Run (needs numpy + matplotlib, e.g. `/opt/miniconda3/envs/qsl_pipeline/bin/python`):
```
python aniso_shock_1d.py <outdir> [limiter|nolimiter] [P0]
```
`P0` sets the upstream pressure (B0 = 1, so β_up = 2·P0). Outputs a table (P⊥/P∥, ρ, W in the plateau next to the wall) and a figure.

Figures: `aniso_shock_1d.png` (β_up = 2, no limiter), `aniso_shock_1d_limited.png`, `aniso_shock_1d_beta0.1.png`, `aniso_shock_1d_limited_beta0.1.png`.

Result summary and table: `../equations.md` §3d. In short: all three converge in resolution; only χ is scheme-independent; the variables give very different downstream anisotropy (P∥ puts nearly all irreversible heat into P⊥); with limiters they agree when downstream β is high, but still differ 2–4× at low downstream β.

Known limitations: crude fast-speed bound in HLL; wall start-up heating contaminates the plateau next to the wall; 1D only.
