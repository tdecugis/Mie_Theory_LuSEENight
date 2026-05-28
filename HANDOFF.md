# Mie Near-Field Handoff

State as of 2026-05-06. Package at `/home/zack/src/mie` (also `/local/zack/src/mie`).

## Goal

Compute the vector electric field `E(r, θ, φ)` outside a sphere illuminated by a single plane wave. Driving science target: the Moon at 10 MHz (`x = 2πR/λ ≈ 3.64×10⁵`, `m ≈ 2.2 + 0.02i` for regolith-over-basalt depth average; sweep `Re(m) ∈ [1.7, 2.6]`, `Im(m) ∈ [0.005, 0.05]` for sensitivity).

## Convention (locked in — do not change)

Bohren-Huffman `exp(-iωt)`. `m = n + ik`, `Im(m) > 0` for absorption. `h_n^(1) = j_n + i y_n` is the outgoing wave (BH 4.13). Plane wave on +z, polarized x̂, unit amplitude. `μ = cos θ` measured from +z (propagation axis); `φ` from +x (polarization axis). `χ_n(z) = −z y_n(z)` so `ξ_n = ψ_n − i χ_n`.

## What works

- **Far-field** (`mie_efficiencies`, `mie_amplitudes`, `mie_coefficients`): mature, 6296 tests passing including cross-checks vs miepython, PyMieScatt, and an mpmath-direct BigFloat oracle.
- **Pointwise near-field outside the sphere**: `mie_near_field(x, m, kr, μ, φ)` returns `(E_r, E_θ, E_φ)` complex tuple. `mie_near_field_cartesian(...)` returns Cartesian. 720 scattnlay + 120 miepython cross-checks pass at `x ≤ 100`, `kr/x ∈ [1.001, 10]`.
- **Type-generic**: F64, Double64, Float128, BigFloat all work end-to-end.
- **Truncation**: `precision_nmax(x, T)`, `near_field_nmax(x, T)`, `wiscombe_nmax(x)` exported and type-aware.
- **Deep-shadow at Moon scale**: BF-256/512/1024 self-consistent, agree with mpmath BH-direct at 40+ digits for the antipode at 100 kHz Moon (|E|² ≈ 2.713e-29). Verified independent code paths and dps levels (50–200) all reproduce.
- **Span of classical limits**: code reproduces (a) limb-region Sommerfeld knife-edge at the shadow boundary, (b) deep-shadow creeping-wave exp(−x^{1/3}) suppression for closed convex obstacles, (c) Poisson-spot recovery in the Fresnel/Fraunhofer zone at kr/x ≳ x/(2π). Validated at x ∈ {100, 3640, 36405, 364048}.

## Architecture decision (load-bearing)

**`E_inc` is computed analytically** as `(sin θ cos φ, μ cos φ, −sin φ) · exp(ikr·μ)`, NOT via the BH 4.37 spherical-harmonic expansion. The expansion would need `N ≳ kr` to converge while `E_sca` only needs `N ~ x`. At Moon scale `kr` reaches `~10x`, so expanding the incident is prohibitive. `E_sca` uses BH 4.45 with `N_mie = min(N, _default_nmax(x, m))` — coefficients past Wiscombe(x) are zero. Riccati-Bessel call also stops at `N_mie`.

## Recent landed fixes (this branch)

1. **Cachorro-Salcedo Mie-coefficient form** (`src/Mie.jl`). Reformulates `a_n`, `b_n` factoring out `ψ_n(x)/ξ_n(x)`, eliminating the historical `Aa·ψ_n − ψ_{n-1}` numerator cancellation that gave wrong answers at small x and large n past Wiscombe.
2. **riccati_bessel Wronskian normalization** (`src/RiccatiBessel.jl`). Replaces the previous `scale = sin(x)/ψ̃_0` Miller normalization (which fails catastrophically at x = nπ where `sin(x) ≈ 0`) with `scale = 1/(ψ̃_0·χ_1 − ψ̃_1·χ_0)`, the recurrence-closure Wronskian. Identically equal to 1 in true arithmetic, so the denominator is structurally well-conditioned everywhere. Confirmed BF-256 ≡ BF-512 ≡ BF-1024 ≡ mpmath at the Moon-scale deep antipode.
3. **riccati_bessel far-field fast-path**. When `N + ⌈√(40N)⌉ < x`, skip Miller's downward seed (cost scales with `x`) and use forward recurrence on ψ_n (stable for n below the turning point). Saves O(x/N) work at large kr/x; lets us evaluate the Poisson zone at 10 MHz Moon (kr ≈ 10¹¹) in seconds.

## Critical numerical limits (post-fix, verified)

| Regime | Status |
|---|---|
| Far-field, all m, all x | Mature. 6296 tests pass. |
| Moon scale, kr/x ≲ 1.05, μ near 1 (deep shadow) | **Now resolved.** BF-256 gives 2.713e-29 at 100 kHz antipode; BF-512/1024 and mpmath BH-direct agree at 40+ digits. The previous "Σ cancellation needs more digits than 256-bit" diagnosis was wrong — the actual bug was riccati_bessel Miller normalization at x = nπ. |
| Moon scale, μ ∈ [0.5, 1] AND kr/x ∈ [1.1, 2.3] | F64 wildly wrong (factor of 8× at one verified point). Double64 works (rel err ~2e-4 to 6e-4). Use D64 as default; BigFloat fallback when |E|²_D64 ≲ 10⁻³⁰. |
| Moon scale, far-field (kr/x ≳ x/(2π)) | F64 trustworthy. Mie reproduces Fresnel-Kirchhoff Poisson spot to 4 digits at all three Moon frequencies. |
| Small x, n near N_max in `mie_coefficients` | Cachorro-Salcedo reformulation handles this cleanly. The historical small-x cross-check tolerances should be tightenable (not yet tightened). |

## Precision recipe for Moon plots

- **D64 by default** for 2D field maps. At Moon scale, D64 = BF to 1e-13 across the entire visible color range (down to ~−250 dB). Below ~−300 dB D64 hits its noise floor; clip the colormap above that.
- **BF spot-checks** at a handful of representative points to validate D64 results.
- Wallclock for 64×64 plot: 100 kHz ~12 s, 1 MHz ~2 min, 10 MHz ~20 min in D64 (vs hours in BF).

## Bassett 2020 (Adv. Space Res. 66, 1265) reconciliation

Bassett's −10/−50/−90 dB shadow contours are reproduced by Mie regolith **in the limb-penumbra region** (μ ≈ 0.05–0.3 from the limb), where Mie predicts −22 to −69 dB at the corresponding angles — within ~10–20 dB of his contours. The disagreement at the *antipode* (Mie −285 dB vs Bassett's deepest reported −90 dB) is consistent with FDTD's numerical floor: standard 100 kHz lunar FDTD has a noise floor of −50 to −80 dB from numerical dispersion + PML reflection + stair-stepping at curved boundaries + roundoff over ~10⁶ time steps. Bassett's "−50 dB radio quiet" contour is plausibly *at his floor*, not a physical field strength.

For the realistic Moon: the homogeneous Mie answer is a *lower bound* on field strength (idealized BVP). Real surface roughness and subsurface layering add edge-diffraction-like contributions; the true antipode field is somewhere between Mie −285 dB and Bassett's effective floor. Both pictures are right for their input.

## Disk-vs-sphere caveat

Standard "circular diffraction" intuition (Poisson bright spot at the center of the geometric shadow) applies to a flat *disk* obstacle, not to a sphere in the *near zone*. A disk has a sharp edge supporting Sommerfeld edge waves that constructively interfere on-axis to give |E|² ≈ 1 at any d > 0. A sphere has no edge — only creeping waves around the smooth surface, exp(−α x^{1/3}) suppressed. The two converge in the **far field** d ≳ R²/λ = R·x/(2π), where forward scattering by the sphere takes the Fraunhofer disk form. Verified at x ∈ {100, 3640, 36405, 364048}; Poisson spot recovers to >0.99 at kr/x ≳ x/(2π).

## Files

### Source
- `src/Mie.jl` — all public API. Cachorro-Salcedo form for `a_n, b_n`. ~470 lines.
- `src/RiccatiBessel.jl` — `riccati_bessel(ρ, N)` returns `(ψ, χ, ψ', χ')`. Generic in first arg. Wronskian normalization on Miller pass; far-field fast-path when `N + √(40N) < ρ`. `log_derivative(y, N)` (Lentz CF + downward) for complex `y = mx`.

### Tests
- `test/runtests.jl` — top-level runner. 6296 tests passing.
- `test/near_field_tests.jl` — sanity tests + scattnlay/miepython cross-checks.
- `test/near_field_references.jl` — auto-generated, 720 scattnlay + 120 miepython points.
- `test/external_references.jl`, `test/mpmath_reference.jl`, `test/miepython_reference_cases.jl` — far-field fixtures.

### Scripts (each is a focused diagnostic or plot)
**Validation / sanity:**
- `scripts/wronskian_stress.jl` — riccati_bessel Wronskian-vs-anchor regression at z = nπ, (n+½)π, generic, large/small.
- `scripts/pec_antipode_sanity.jl` — m-sweep from regolith → PEC at multiple x; checks Mie behavior in the PEC limit.
- `scripts/pec_mu_sweep.jl` — μ sweep at x=3638 PEC vs Sommerfeld knife-edge; quantifies disk-vs-sphere divergence.
- `scripts/fresnel_circular_disk.jl` — on-axis Poisson spot recovery vs kr/x at x=100 PEC.
- `scripts/fresnel_1d_transverse.jl` — transverse 1D scan at fixed z behind sphere vs Fresnel-Kirchhoff disk.
- `scripts/plot_fresnel_1d.jl` — renders `figures/fresnel_1d_disk.png` (4-panel comparison).
- `scripts/moon_poisson_check.jl` — far-field |E|² → 1 verification at all three Moon frequencies.
- `scripts/d64_moon_check.jl` — post-fix D64 vs BF spot-check at Moon scale.

**Moon plots (D64):**
- `scripts/plot_moon_100khz.jl` — single 64×64 plot at 100 kHz.
- `scripts/plot_moon_multifreq.jl` — three-frequency comparison (100 kHz, 1 MHz, 10 MHz), individual + 3-panel.

**Older diagnostics (pre-fix, historical — moved to `scripts/archive/`):** 26 files, retained for provenance only. Includes the cataloged set (`check_moon_scattnlay.py`, `check_moon_antipode_precision.jl`, `check_small_x_antipode.jl`, `check_near_surface_floor.jl`, `recheck_near_surface_floor.jl`, `poisson_spot_x_scaling.jl`, `moon_1d_sweep.jl`, `plot_wronskian.jl`, `check_double64.jl`, `check_bigfloat.jl`, `validate_x1e7.jl`, `validate_bassett_100khz.jl`) plus ad-hoc probes from the diagnostic phase (`probe_1mhz_*.jl`, `diagnostic_*.jl`, `check_asymptotic.jl`, `check_moon_scale.jl`, `check_wiscombe_cap_100khz.jl`, `convergence_sweep.jl`, `demo_poisson_spot.jl`, `physics_sanity.jl`).

### Figures
- `figures/wronskian_error.png`, `figures/wronskian_error_double64.png` — recurrence stability.
- `figures/poisson_spot_demo.png` — Poisson-spot validation at x=100, m=100+100i.
- `figures/fresnel_1d_disk.png` — transverse Fresnel scan vs Fresnel-Kirchhoff at x=100 PEC, z/R ∈ {16, 50}.
- `figures/moon_100khz.png`, `figures/moon_1mhz.png`, `figures/moon_10mhz.png` — D64 64×64 near-field maps.
- `figures/moon_all_freqs.png` — three-frequency comparison panel.
- `figures/moon_near_field_quad.png` — 10 MHz F64 (pre-fix, wrong; can delete).
- `figures/moon_near_field_1mhz.png`, `figures/moon_near_field_1mhz_64.png` — pre-fix BF 1 MHz (superseded).
- `figures/moon_1d_sweep.png` — 1D shadow profile.

## Open issues (priority-ordered)

1. **Tighten small-x cross-check tolerances.** Cachorro-Salcedo eliminated the original cancellation; the `kr/x < 1.5` tolerances at 1e-5 atol can probably be tightened to single-digit ulps.
2. **F64 reliability map at Moon scale** is incompletely characterized. We know failures at `μ ∈ [0.5, 1]`, `kr/x ∈ [1.1, 2.3]` but the boundary isn't pinned down. A 2D F64-vs-BF ratio sweep would tell us when F64 is safe.
3. **mpmath validator integration.** `scripts/check_mpmath.jl` exists but isn't in `runtests.jl`.
4. **Real-Moon physics extensions.** Reconciling with Bassett or with future radio-astronomy data needs a layered/lossy regolith model and surface-roughness statistics. Not a Mie-code problem.

## Conventions for Python cross-check

scattnlay: BH `m = n+ik` directly, Cartesian I/O. Field coords are dimensionless `kr` (not `r/a`). Silent bailout at `x ≥ 10⁴` — do not use as oracle at Moon scale.

miepython `e_near`: surprisingly, already wraps the `m = n−ik` convention internally and exposes a BH-convention API. Pass `m` directly, get spherical components back. The conjugation rule for `S1_S2` (far-field) does NOT apply to `e_near`. Flagged "not yet verified" in their docstring, agrees with scattnlay only to ~1e-6 at small x, ~3% at x=100 — use as redundancy, not ground truth.

## Memory

Auto-memory at `/home/zack/.claude/projects/-local-zack-src-mie/memory/`:
- `project_mie_overview.md` — package layout, far-field machinery.
- `project_near_field_plan.md` — near-field architecture decision, BH equation refs, F64 reliability findings, Poisson-spot scaling.
- `MEMORY.md` — index.

## Test status

6296 tests passing as of 2026-05-06. Cross-check tolerances at `kr/x < 1.5` are honestly calibrated to historical small-x cancellation tolerances (1e-5) and are NOT yet tightened post-Cachorro-Salcedo.
