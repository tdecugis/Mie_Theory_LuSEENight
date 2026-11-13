#
# Mie near-PEC vs circular diffraction (Lommel series) at 0.1 MHz.
# Sweeps over sphere radius; for each radius, orbital altitude d = 0.15 * R.
#
# Circular diffraction formula (Pluchino et al. / Lommel):
#   r    = d + R   (orbital radius)
#   s    = r·sin(θ),  z = r·cos(θ)
#   u    = k·R²·(z+r)/(z·r)
#   v    = k·R·s/z
#   A    = (z²+s²+r²)/(z+r)²
#   I = A · V_series(u,v)  if v < u  (shadow)
#     = A · U_series(u,v)  if v ≥ u  (lit)
#
# m = 1000i,  5 radii from 100 to 1738 km,  one panel per radius.
#
# Run with:  julia --threads=auto scripts/plot_pec_radii_0p1mhz.jl
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf
using CairoMakie
using SpecialFunctions: besselj

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

const C_LIGHT       = 2.99792458e8
const FREQ          = 0.1e6
const M_PEC         = 0.0 + 1000.0im
const ALT_RATIO     = 0.15
const CIRC_M        = 1000          # number of Lommel series terms
const D_EARTH_MOON  = 384400.0e3   # Earth-Moon distance (m)

const RADII_KM = collect(range(100.0, 1738.0; length = 5))
const N_ANGLES  = 1000
const THETA_MIN = 40.0
const THETA_MAX = 89.0

const theta_deg = collect(range(THETA_MIN, THETA_MAX; length = N_ANGLES))
const theta_rad = deg2rad.(theta_deg)

mkpath(joinpath(@__DIR__, "..", "figures"))

# ── Lommel / circular diffraction functions ───────────────────────────────────
# Shadow region (v < u): V-series
function V_orbit_m(u::Float64, v::Float64, m_max::Int)
    V0, V1 = 0.0, 0.0
    vu  = v / u
    vu2 = vu * vu
    ratio = 1.0          # (v/u)^(2m), starts at 1 for m=0
    for m in 0:m_max-1
        s = iseven(m) ? 1.0 : -1.0
        V0 += s * ratio       * besselj(2m,   v)
        V1 += s * ratio * vu  * besselj(2m+1, v)
        ratio *= vu2
    end
    return V0^2 + V1^2
end

# Lit region (v ≥ u): U-series
function U_orbit_m(u::Float64, v::Float64, m_max::Int)
    U1, U2 = 0.0, 0.0
    uv       = u / v
    uv2      = uv * uv
    ratio1   = uv          # (u/v)^(1+2m) starts at uv^1
    ratio2   = uv * uv2   # (u/v)^(3+2m) starts at uv^3
    for m in 0:m_max-1
        s = iseven(m) ? 1.0 : -1.0
        U1 += s * ratio1 * besselj(2m+1, v)
        U2 += s * ratio2 * besselj(2m,   v)
        ratio1 *= uv2
        ratio2 *= uv2
    end
    phi = (u^2 + v^2) / (2u)
    return 1.0 + U1^2 + U2^2 - 2U1*sin(phi) - 2U2*cos(phi)
end

# Scalar circular diffraction intensity at one angle.
# orb_altitude and R must be in the same units (metres).
function circ_diff_orbit(orb_altitude::Float64, ang_deg::Float64,
                          wavenumber::Float64, R::Float64;
                          m_max::Int = CIRC_M, use_A::Bool = true)
    r   = orb_altitude + R
    ang = deg2rad(ang_deg)
    s   = r * sin(ang)
    z   = r * cos(ang)
    u   = wavenumber * R^2 * (z + D_EARTH_MOON) / (z * D_EARTH_MOON)
    v   = wavenumber * R  * s / z
    A   = use_A ? (z^2 + s^2 + D_EARTH_MOON^2) / (z + D_EARTH_MOON)^2 : 1.0
    return A * (v < u ? V_orbit_m(u, v, m_max) : U_orbit_m(u, v, m_max))
end

# ── Main computation ──────────────────────────────────────────────────────────
k = 2π * FREQ / C_LIGHT

println("f = $(FREQ/1e6) MHz,  m = $M_PEC,  d/R = $ALT_RATIO,  Lommel terms = $CIRC_M")
println()

fig = Figure(size = (1900, 450))
Label(fig[0, 1:length(RADII_KM)+1],
      "Opaque sphere at 0.1 MHz (m = 1000i, d/R = $(ALT_RATIO)): Mie vs circular diffraction (Lommel)",
      fontsize = 14, halign = :center)

local last_ax
for (col, R_km) in enumerate(RADII_KM)
    R   = R_km * 1000.0
    d   = ALT_RATIO * R
    r   = R + d
    x   = k * R

    @printf "R = %4.0f km  (x = %7.1f,  d = %.0f km)\n" R_km x (d/1000)
    flush(stdout)

    # Mie coefficients
    print("  mie_coefficients ... "); flush(stdout)
    t0 = time()
    coeffs = mie_coefficients(x, M_PEC)
    a, b   = coeffs.a, coeffs.b
    @printf "%.2f s (N=%d)\n" (time()-t0) length(a); flush(stdout)

    # Mie near-field
    mie_int = Vector{Float64}(undef, N_ANGLES)
    kr = k * r
    print("  Mie field ... "); flush(stdout)
    t1 = time()
    Threads.@threads for t in 1:N_ANGLES
        mu = cos(theta_rad[t])
        Er, Eθ, Eφ = mie_near_field(a, b, kr, mu, 0.0)
        mie_int[t] = abs2(Er) + abs2(Eθ) + abs2(Eφ)
    end
    @printf "%.2f s\n" (time()-t1); flush(stdout)

    # Circular diffraction
    circ_int = Vector{Float64}(undef, N_ANGLES)
    print("  Circular diff ... "); flush(stdout)
    t2 = time()
    Threads.@threads for t in 1:N_ANGLES
        circ_int[t] = circ_diff_orbit(d, theta_deg[t], k, R)
    end
    @printf "%.2f s\n" (time()-t2); flush(stdout)

    ax = Axis(fig[1, col];
        title  = "R = $(round(Int, R_km)) km  (x = $(round(Int, x)),  d = $(round(Int, d/1000)) km)",
        xlabel = "θ (deg)",
        ylabel = col == 1 ? "|E|²" : "")
    xlims!(ax, THETA_MIN, THETA_MAX)
    ylims!(ax, -0.05, 2.5)

    lines!(ax, theta_deg, mie_int;
           color = :steelblue, linewidth = 1.5, label = "Mie total")
    lines!(ax, theta_deg, circ_int;
           color = :orange, linewidth = 2.0, linestyle = :dash, label = "Circular diff. (Lommel)")

    global last_ax = ax
end

Legend(fig[1, length(RADII_KM)+1], last_ax; labelsize = 10, framevisible = true)

outpath = joinpath(@__DIR__, "..", "figures", "pec_radii_0p1mhz.png")
save(outpath, fig)
println("wrote $outpath")
