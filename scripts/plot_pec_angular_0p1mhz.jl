#
# Opaque (near-PEC) Moon angular scan at 0.1 MHz, Float64.
# Compares Mie near-field vs straight-edge (Fresnel half-plane) diffraction.
#
# Near-PEC approximation: m = 100 + 100im.
# Data computed over 25°–89°; each figure clips to its own x-range.
#
# Straight-edge geometry (Pluchino et al.):
#   alpha = elevation angle from equatorial plane = 90° - θ
#   dist_proj = r·cos(alpha),  z = r·sin(alpha)
#   x = dist_proj − R_moon  if dist_proj ≥ R_moon   (lit,    x > 0)
#     = −r·(1 − cos(alpha)) otherwise                (shadow, x < 0)
#   w = x · sqrt(2·freq / (c·z))
#   I = 0.5·((0.5 + C(w))² + (0.5 + S(w))²)
#
# Geometric shadow boundary at alpha_t = arccos(R_moon/r):
#   10 km → α_t ≈ 11.5°  (θ_t ≈ 78.5°)
#   100 km → α_t ≈ 33.6° (θ_t ≈ 56.4°)
#   200 km → α_t ≈ 44.4° (θ_t ≈ 45.6°)
#
# Run with:  julia --threads=auto scripts/plot_pec_angular_0p1mhz.jl
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf
using CairoMakie

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

const R_MOON  = 5.0e5
const C_LIGHT = 2.99792458e8
const FREQ    = 0.1e6
const M_PEC   = 0.0 + 1000.0im

const DISTANCES_KM = [10.0, 100.0, 200.0]
const N_ANGLES     = 1000

# Shadow boundaries: 10 km → θ_t≈78.5°, 100 km → θ_t≈56.4°, 200 km → θ_t≈45.6°
const theta_deg = collect(range(40.0, 89.0; length = N_ANGLES))
const theta_rad = deg2rad.(theta_deg)

const XMIN = Dict(10.0 => 40.0, 100.0 => 40.0, 200.0 => 40.0)

mkpath(joinpath(@__DIR__, "..", "figures"))

# ── Fresnel integrals ─────────────────────────────────────────────────────────
function fresnel_CS(v::Float64)
    if abs(v) > 6.0
        s  = sign(v)
        av = abs(v)
        t  = 1.0 / (π * av)
        ph = 0.5 * π * av * av
        Cv = s * (0.5 + t * sin(ph) - t^3 * cos(ph))
        Sv = s * (0.5 - t * cos(ph) - t^3 * sin(ph))
        return (Cv, Sv)
    end
    npts = max(400, ceil(Int, 200 * abs(v)) + 1)
    h = v / npts
    Cv = 0.0; Sv = 0.0
    for i in 0:npts
        t   = i * h
        wt  = (i == 0 || i == npts) ? 1.0 : (isodd(i) ? 4.0 : 2.0)
        ang = 0.5 * π * t * t
        Cv += wt * cos(ang)
        Sv += wt * sin(ang)
    end
    return (Cv * h / 3, Sv * h / 3)
end

function straight_edge_intensity(w::Float64)
    Cv, Sv = fresnel_CS(w)
    return 0.5 * ((0.5 + Cv)^2 + (0.5 + Sv)^2)
end

function fresnel_number_pluchino(theta_mie::Float64, freq::Float64, r::Float64)
    alpha     = deg2rad(90.0 - theta_mie)
    cos_a     = cos(alpha)
    sin_a     = sin(alpha)
    dist_proj = r * cos_a
    x         = dist_proj >= R_MOON ? dist_proj - R_MOON : -r * (1.0 - cos_a)
    z         = r * sin_a
    return x * sqrt(2.0 * freq / (C_LIGHT * z))
end

# ── Mie computation ───────────────────────────────────────────────────────────
λ = C_LIGHT / FREQ
k = 2π / λ
x = k * R_MOON

println("x = $(round(x, digits=1)),  m = $M_PEC")
print("mie_coefficients ... ")
flush(stdout)
t0 = time()
coeffs = mie_coefficients(x, M_PEC)
a, b   = coeffs.a, coeffs.b
@printf "done in %.2f s  (N = %d)\n" (time() - t0) length(a)
flush(stdout)

mie_intensity = Matrix{Float64}(undef, length(DISTANCES_KM), N_ANGLES)

print("Mie angular evaluation ... ")
flush(stdout)
t1 = time()
Threads.@threads for idx in eachindex(mie_intensity)
    d, t = Tuple(CartesianIndices(mie_intensity)[idx])
    r    = R_MOON + DISTANCES_KM[d] * 1000
    kr   = k * r
    mu   = cos(theta_rad[t])
    Er, Eθ, Eφ = mie_near_field(a, b, kr, mu, 0.0)
    mie_intensity[d, t] = abs2(Er) + abs2(Eθ) + abs2(Eφ)
end
@printf "done in %.2f s\n" (time() - t1)
flush(stdout)

# ── Straight-edge Fresnel computation (Pluchino geometry) ────────────────────
fresnel_int = Matrix{Float64}(undef, length(DISTANCES_KM), N_ANGLES)

print("Fresnel straight-edge evaluation ... ")
flush(stdout)
t2 = time()
for d in eachindex(DISTANCES_KM)
    r = R_MOON + DISTANCES_KM[d] * 1000
    for t in 1:N_ANGLES
        w = fresnel_number_pluchino(theta_deg[t], FREQ, r)
        fresnel_int[d, t] = straight_edge_intensity(w)
    end
end
@printf "done in %.2f s\n" (time() - t2)
flush(stdout)

# ── Plot: three separate figures, one per altitude ────────────────────────────
for (d, dist_km) in enumerate(DISTANCES_KM)
    r       = R_MOON + dist_km * 1000
    alpha_t = rad2deg(acos(R_MOON / r))
    theta_t = 90.0 - alpha_t
    xmin    = XMIN[dist_km]

    fig = Figure(size = (750, 420))
    Label(fig[0, 1:2],
          "Opaque Moon at 0.1 MHz  (x = $(round(x, digits=0)), $(Int(dist_km)) km altitude)",
          fontsize = 13, halign = :center)
    ax = Axis(fig[1, 1];
        title  = "α_t = $(round(alpha_t, digits=1))°  →  θ_t = $(round(theta_t, digits=1))°",
        xlabel = "angle from forward direction θ (deg)",
        ylabel = "|E|²")
    xlims!(ax, xmin, 89.0)
    ylims!(ax, -0.05, 2.5)

    lines!(ax, theta_deg, mie_intensity[d, :];
           color = :steelblue, linewidth = 1.5, label = "Mie total")
    lines!(ax, theta_deg, fresnel_int[d, :];
           color = :orange, linewidth = 2.0, linestyle = :dash, label = "Straight-edge (Pluchino)")
    vlines!(ax, [90.0]; color = :gray, linestyle = :dot, linewidth = 1.5,
            label = "equatorial limb")
    vlines!(ax, [theta_t]; color = :red, linestyle = :dash, linewidth = 1.2,
            label = "geometric shadow boundary")

    Legend(fig[1, 2], ax; labelsize = 10, framevisible = true)

    slug = string(Int(dist_km)) * "km"
    outpath = joinpath(@__DIR__, "..", "figures", "pec_angular_0p1mhz_$(slug).png")
    save(outpath, fig)
    println("wrote $outpath")
end
