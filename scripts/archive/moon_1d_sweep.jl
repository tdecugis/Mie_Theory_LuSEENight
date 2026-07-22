#
# 1D transverse sweep of |E|² behind the Moon at 10 MHz, in F64 vs BigFloat-256.
#
# Geometry: Moon at origin, R = 1737 km. Plane wave on +z, x̂-polarized,
# λ = 30 m (10 MHz). m = 2.2 + 0.02i (regolith-over-basalt depth average,
# the actual Moon-at-10-MHz target). Field plane fixed at z = R + 200 km =
# 1.937e6 m (200 km above the lunar surface on the antipodal/shadow side).
# Sweep transverse coordinate x at 5 specific values from on-axis through
# the limb to deep illuminated region; for each point compute (E_r, E_θ, E_φ)
# at the spherical (kr, μ, φ) implied by Cartesian (x, 0, z), in both Float64
# and BigFloat-256, and store |E|².
#
# Goal: defensible profile of the field across the geometric shadow, bypassing
# the F64 precision floor identified earlier near the antipode.
#
# Allowed-edit set: this script (new), figures/moon_1d_sweep.png (new).
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using CairoMakie
using Printf: @printf, @sprintf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------

const R_MOON_M  = 1.737e6           # Moon radius (m)
const LAMBDA_M  = 30.0              # wavelength at 10 MHz (m)
const K_M       = 2π / LAMBDA_M     # wavenumber (1/m)
const Z_M       = R_MOON_M + 200e3  # field-plane z (m), 200 km behind the surface
const X_MIE     = K_M * R_MOON_M    # Mie size parameter ≈ 363796.4
const M_RE      = 2.2
const M_IM      = 0.02
const PHI       = 0.0               # y = 0, x ≥ 0

# Transverse sample points: 16 evenly-spaced values from 0 to 2R (km).
# The original 5-point set {0, 868.5, 1737, 2606, 3474} is a strict subset
# only at the endpoints; the 16-point grid step is 3474/15 = 231.6 km, so
# the previous anchor x_km values (0, 868.5, 1737, 2606, 3474) fall between
# grid nodes — sanity-check anchor is done by interpolation/comparison, not
# by direct grid hit.
const X_KM_SAMPLES = collect(range(0.0, 3474.0; length = 16))

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

# |E|² as a Float64 from a complex 3-tuple, with promotion through BigFloat
# so we don't lose magnitude when E is BigFloat.
function abs2_total_f64(E)
    Er, Eθ, Eφ = E
    s = abs2(big(Er)) + abs2(big(Eθ)) + abs2(big(Eφ))
    return Float64(s)
end

function call_f64(kr, μ)
    return mie_near_field(Float64(X_MIE),
                          Complex{Float64}(M_RE, M_IM),
                          Float64(kr), Float64(μ), Float64(PHI))
end

function call_big(kr, μ)
    # Promote everything (including X_MIE, since the boundary-x truncation N
    # uses _realtype(x, m); we want T = BigFloat throughout).
    return mie_near_field(big(X_MIE),
                          Complex{BigFloat}(big(M_RE), big(M_IM)),
                          big(kr), big(μ), big(PHI))
end

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------

println("Moon 1D transverse |E|² sweep (F64 vs BigFloat-256)")
println("=" ^ 70)
@printf("R     = %.3e m   (Moon radius)\n", R_MOON_M)
@printf("λ     = %.3f m   (10 MHz)\n", LAMBDA_M)
@printf("k     = %.6e 1/m\n", K_M)
@printf("z     = %.3e m   (R + 200 km)\n", Z_M)
@printf("x_mie = %.6e   (Mie size parameter)\n", X_MIE)
@printf("m     = %.4f + %.4fi\n", M_RE, M_IM)
@printf("φ     = %.3f\n", PHI)
@printf("N pts = %d, x_km ∈ %s\n", length(X_KM_SAMPLES), X_KM_SAMPLES)

N_nf = Mie._default_nf_nmax(X_MIE, M_RE + M_IM*im)
N_mc = Mie._default_nmax(X_MIE, M_RE + M_IM*im)
@printf("default near-field nmax: %d, Mie-coeff nmax: %d\n", N_nf, N_mc)
println()

# ----------------------------------------------------------------------------
# Sweep
# ----------------------------------------------------------------------------

N_POINTS = length(X_KM_SAMPLES)
x_t      = X_KM_SAMPLES .* 1e3      # transverse coordinate, in metres

# Storage
kr_vec  = zeros(Float64, N_POINTS)
mu_vec  = zeros(Float64, N_POINTS)
e2_f64  = zeros(Float64, N_POINTS)
e2_big  = zeros(Float64, N_POINTS)
t_f64   = zeros(Float64, N_POINTS)
t_big   = zeros(Float64, N_POINTS)

# Header for the live table — exact column set requested by the spec.
@printf("%-3s  %-10s  %-10s  %-10s  %-13s  %-13s  %-12s  %-9s\n",
        "i", "x_km", "kr/x_mie", "μ", "|E|²_F64", "|E|²_Big", "ratio_F64/BF", "t_Big(s)")
println("-" ^ 110)
flush(stdout)

# Warm up F64 + BigFloat once on a benign geometry (kr just outside the boundary,
# μ = 0) so JIT compile time doesn't pollute the first row's timing.
let kr_warm = X_MIE * 1.001, μ_warm = 0.0
    _ = call_f64(kr_warm, μ_warm)
    _ = call_big(kr_warm, μ_warm)
end

t_total_0 = time()

for i in 1:N_POINTS
    xt = x_t[i]
    r  = sqrt(xt*xt + Z_M*Z_M)
    kr = K_M * r
    μ  = Z_M / r

    kr_vec[i] = kr
    mu_vec[i] = μ

    # Float64
    t0 = time()
    Ef = call_f64(kr, μ)
    t_f64[i] = time() - t0
    e2_f64[i] = abs2_total_f64(Ef)

    # BigFloat-256
    t0 = time()
    Eb = call_big(kr, μ)
    t_big[i] = time() - t0
    e2_big[i] = abs2_total_f64(Eb)

    ratio = e2_big[i] == 0 ? Inf : e2_f64[i] / e2_big[i]

    @printf("%-3d  %-10.3f  %-10.6f  %-10.6f  %-13.5e  %-13.5e  %-12.4e  %-9.2f\n",
            i, xt / 1e3, kr / X_MIE, μ, e2_f64[i], e2_big[i], ratio, t_big[i])
    flush(stdout)
end

t_total = time() - t_total_0
println("-" ^ 110)
@printf("Total sweep time: %.2f s   (BigFloat avg %.2f s/point, F64 avg %.4f s/point)\n",
        t_total, sum(t_big)/N_POINTS, sum(t_f64)/N_POINTS)
println()

# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------

# Where does F64 disagree with BigFloat by more than a factor of 2?
println("F64 vs BigFloat disagreement (|F64/Big - 1| > 1, i.e. factor-of-2-or-more):")
flagged = Int[]
for i in 1:N_POINTS
    if e2_big[i] > 0 && (e2_f64[i] / e2_big[i] > 2.0 || e2_f64[i] / e2_big[i] < 0.5)
        push!(flagged, i)
    end
end
if isempty(flagged)
    println("  (none — F64 stays within a factor of 2 of BigFloat at every sweep point)")
else
    @printf("  %-3s  %-10s  %-10s  %-13s  %-13s  %-10s\n",
            "i", "x_km", "kr/x_mie", "|E|²_F64", "|E|²_Big", "ratio")
    for i in flagged
        @printf("  %-3d  %-10.3f  %-10.6f  %-13.5e  %-13.5e  %-10.4e\n",
                i, x_t[i] / 1e3, kr_vec[i] / X_MIE,
                e2_f64[i], e2_big[i], e2_f64[i] / e2_big[i])
    end
end
println()

# BigFloat-256 precision-floor sniff. eps(BigFloat-256) ≈ 2e-77, so eps² ≈ 4e-154.
# Anything within ~1000× of eps² is almost certainly precision-floor noise.
big_eps2 = Float64(eps(BigFloat))^2
@printf("BigFloat-256 precision floor: eps² ≈ %.2e\n", big_eps2)
floored = Int[]
for i in 1:N_POINTS
    if e2_big[i] < 1e3 * big_eps2
        push!(floored, i)
    end
end
if isempty(floored)
    println("  No sweep points are at the BigFloat-256 precision floor.")
else
    println("  Sweep points at/near the BigFloat-256 precision floor:")
    for i in floored
        @printf("    i=%d  x_km=%.3f  |E|²_Big=%.4e\n", i, x_t[i]/1e3, e2_big[i])
    end
end
println()

# Physical sanity:
#   - on-axis (x=0):  expect |E|² ≪ 1, deep shadow
#   - x ≈ R (limb):   expect |E|² ~ O(0.1)–O(1), Fresnel-edge interference
#   - x = 2R:         expect |E|² ≈ 1 + small forward-scatter ripple
println("Physical-sanity summary (BigFloat-256):")
# Find the grid points closest to the canonical anchors 0, 0.5R, R, 1.5R, 2R.
function _idx_nearest(target_km)
    return argmin(abs.(X_KM_SAMPLES .- target_km))
end
i_axis = _idx_nearest(0.0)
i_half = _idx_nearest(868.5)
i_limb = _idx_nearest(1737.0)
i_15R  = _idx_nearest(2606.0)
i_2R   = _idx_nearest(3474.0)
@printf("  on-axis       (x = %.1f km, μ = %.6f): |E|² = %.4e  (expect ≪ 1)\n",
        x_t[i_axis]/1e3, mu_vec[i_axis], e2_big[i_axis])
@printf("  half-radius   (x = %.1f km, μ = %.6f): |E|² = %.4e\n",
        x_t[i_half]/1e3, mu_vec[i_half], e2_big[i_half])
@printf("  geometric limb(x = %.1f km, μ = %.6f): |E|² = %.4e  (expect ~0.1–1)\n",
        x_t[i_limb]/1e3, mu_vec[i_limb], e2_big[i_limb])
@printf("  1.5 R         (x = %.1f km, μ = %.6f): |E|² = %.4e\n",
        x_t[i_15R]/1e3, mu_vec[i_15R], e2_big[i_15R])
@printf("  2 R           (x = %.1f km, μ = %.6f): |E|² = %.4e  (expect ≈ 1)\n",
        x_t[i_2R]/1e3, mu_vec[i_2R], e2_big[i_2R])
println()

# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------

x_km = x_t ./ 1e3
R_km = R_MOON_M / 1e3

# Guard against log10 of zero / negative for plotting only (replace with the
# BigFloat precision floor as a visible "below-resolution" marker).
floor_for_plot = max(big_eps2, 1e-200)
e2_f64_plot = [v > 0 ? v : floor_for_plot for v in e2_f64]
e2_big_plot = [v > 0 ? v : floor_for_plot for v in e2_big]

# y-axis span: from below the smallest BigFloat value to above 1.
ymin = max(min(minimum(e2_big_plot), minimum(e2_f64_plot)), big_eps2) / 10
ymax = max(maximum(e2_big_plot), maximum(e2_f64_plot), 1.0) * 10

fig = Figure(size = (900, 600))
ax = Axis(fig[1, 1];
    title  = "Moon at 10 MHz: |E|² along z = R + 200 km, m = 2.2+0.02i",
    xlabel = "transverse x (km)",
    ylabel = "|E|² / |E_0|²",
    yscale = log10,
)
ylims!(ax, ymin, ymax)

# Vertical line at the geometric limb x = R.
vlines!(ax, [R_km]; color = :gray, linestyle = :dot, label = "geometric limb x = R")
# Horizontal reference at |E|² = 1 (incident plane wave).
hlines!(ax, [1.0]; color = :gray, linestyle = :dash, label = "|E|² = 1 (incident)")

# F64: dashed/light.
scatterlines!(ax, x_km, e2_f64_plot;
    color = (:royalblue, 0.55), linestyle = :dash, markersize = 9,
    label = "Float64")
# BigFloat: solid/dark.
scatterlines!(ax, x_km, e2_big_plot;
    color = :black, linestyle = :solid, markersize = 9,
    label = "BigFloat-256")

axislegend(ax; position = :rb)

outdir = joinpath(@__DIR__, "..", "figures")
mkpath(outdir)
outpath = abspath(joinpath(outdir, "moon_1d_sweep.png"))
save(outpath, fig)
@printf("wrote: %s\n", outpath)

# ----------------------------------------------------------------------------
# Final one-line verdict
# ----------------------------------------------------------------------------

shadow_ok   = e2_big[i_axis] < 1.0
limb_ok     = 1e-3 < e2_big[i_limb] < 4.0      # Fresnel-edge band
farfield_ok = abs(e2_big[end] - 1.0) < 0.5

println()
println("Verdict")
println("-------")
if shadow_ok && limb_ok && farfield_ok
    println("  Shadow profile is physically sensible: deep on-axis, Fresnel near the limb, ≈1 outside.")
else
    println("  Shadow profile DOES NOT match expectations:")
    shadow_ok   || println("    - on-axis is not <1 (expected deep shadow)")
    limb_ok     || println("    - limb |E|² is outside the O(0.1)–O(1) Fresnel band")
    farfield_ok || println("    - far x is not ≈ 1 (expected incident plane wave)")
end
@printf("  BigFloat-256 sufficient at on-axis x=0: %s (|E|² = %.3e vs eps² ≈ %.2e)\n",
        e2_big[i_axis] > 1e3 * big_eps2 ? "yes" : "NO — at floor",
        e2_big[i_axis], big_eps2)
@printf("  Total wall time: %.2f s\n", t_total)
println()
println("Done.")
