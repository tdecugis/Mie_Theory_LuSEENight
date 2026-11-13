#
# Mie vs circular diffraction (Lommel) at 0.1 MHz.
# Fixed radius R = 1738 km (Moon), two orbital altitudes: 5000 and 10000 km.
# m = 1000i,  Lommel series terms = 1000.
#
# Run with:  julia --threads=auto scripts/plot_mie_circ_angular_0p1mhz.jl
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf
using CairoMakie
using SpecialFunctions: besselj

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

const C_LIGHT      = 2.99792458e8
const FREQ         = 0.1e6
const M_PEC        = 0.0 + 1000.0im
const R_MOON       = 1.738e6
const D_EARTH_MOON = 384400.0e3
const CIRC_M       = 1000

const ALT_KM   = [5000.0, 10000.0]
const N_ANGLES = 1000
const THETA_MIN = 0.5
const THETA_MAX = 30.0

const theta_deg = collect(range(THETA_MIN, THETA_MAX; length = N_ANGLES))
const theta_rad = deg2rad.(theta_deg)

mkpath(joinpath(@__DIR__, "..", "figures"))

# ── Lommel / circular diffraction ─────────────────────────────────────────────
function V_orbit_m(u::Float64, v::Float64, m_max::Int)
    V0, V1 = 0.0, 0.0
    vu = v / u;  vu2 = vu * vu;  ratio = 1.0
    for m in 0:m_max-1
        s = iseven(m) ? 1.0 : -1.0
        V0 += s * ratio      * besselj(2m,   v)
        V1 += s * ratio * vu * besselj(2m+1, v)
        ratio *= vu2
    end
    return V0^2 + V1^2
end

function U_orbit_m(u::Float64, v::Float64, m_max::Int)
    U1, U2 = 0.0, 0.0
    uv = u / v;  uv2 = uv * uv
    ratio1 = uv;  ratio2 = uv * uv2
    for m in 0:m_max-1
        s = iseven(m) ? 1.0 : -1.0
        U1 += s * ratio1 * besselj(2m+1, v)
        U2 += s * ratio2 * besselj(2m,   v)
        ratio1 *= uv2;  ratio2 *= uv2
    end
    phi = (u^2 + v^2) / (2u)
    return 1.0 + U1^2 + U2^2 - 2U1*sin(phi) - 2U2*cos(phi)
end

function circ_diff_orbit(orb_altitude::Float64, ang_deg::Float64,
                          wavenumber::Float64; m_max::Int = CIRC_M, use_A::Bool = true)
    r   = orb_altitude + R_MOON
    ang = deg2rad(ang_deg)
    s   = r * sin(ang)
    z   = r * cos(ang)
    u   = wavenumber * R_MOON^2 * (z + D_EARTH_MOON) / (z * D_EARTH_MOON)
    v   = wavenumber * R_MOON * s / z
    A   = use_A ? (z^2 + s^2 + D_EARTH_MOON^2) / (z + D_EARTH_MOON)^2 : 1.0
    return A * (v < u ? V_orbit_m(u, v, m_max) : U_orbit_m(u, v, m_max))
end

# ── Mie coefficients (computed once — R is fixed) ─────────────────────────────
k = 2π * FREQ / C_LIGHT
x = k * R_MOON

println("f = $(FREQ/1e6) MHz,  R = $(R_MOON/1e3) km,  x = $(round(x, digits=1)),  m = $M_PEC")
print("mie_coefficients ... "); flush(stdout)
t0 = time()
coeffs = mie_coefficients(x, M_PEC)
a, b   = coeffs.a, coeffs.b
@printf "done in %.2f s  (N = %d)\n" (time()-t0) length(a)

# ── Figure ────────────────────────────────────────────────────────────────────
fig = Figure(size = (1000, 420))
Label(fig[0, 1:3],
      "Moon (R = 1738 km, m = 1000i) at 0.1 MHz: Mie vs circular diffraction",
      fontsize = 13, halign = :center)

local last_ax
for (col, alt_km) in enumerate(ALT_KM)
    d   = alt_km * 1000.0
    r   = R_MOON + d
    kr  = k * r
    theta_t = rad2deg(asin(R_MOON / r))

    # Mie near-field
    mie_int = Vector{Float64}(undef, N_ANGLES)
    print("alt = $(Int(alt_km)) km — Mie ... "); flush(stdout)
    t1 = time()
    Threads.@threads for t in 1:N_ANGLES
        mu = cos(theta_rad[t])
        Er, Eθ, Eφ = mie_near_field(a, b, kr, mu, 0.0)
        mie_int[t] = abs2(Er) + abs2(Eθ) + abs2(Eφ)
    end
    @printf "%.2f s" (time()-t1); flush(stdout)

    # Circular diffraction
    circ_int = Vector{Float64}(undef, N_ANGLES)
    print(",  circ diff ... "); flush(stdout)
    t2 = time()
    Threads.@threads for t in 1:N_ANGLES
        circ_int[t] = circ_diff_orbit(d, theta_deg[t], k)
    end
    @printf "%.2f s\n" (time()-t2); flush(stdout)

    ax = Axis(fig[1, col];
        title  = "$(Int(alt_km)) km altitude  (θ_t = $(round(theta_t, digits=1))°)",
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

Legend(fig[1, 3], last_ax; labelsize = 10, framevisible = true)

outpath = joinpath(@__DIR__, "..", "figures", "mie_circ_angular_0p1mhz.png")
save(outpath, fig)
println("wrote $outpath")
