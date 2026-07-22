#
# Validate `mie_near_field` against the Bassett et al. 2020 lunar-farside FDTD
# shadow result (Adv. Space Res. 66, 1265; arXiv:2003.03468). They report
# shadow-attenuation contours of -10, -50, -90 dB on the lunar farside surface
# at 100 kHz, with -50 dB the canonical "radio quiet region" boundary.
#
# Setup:
#   f = 100 kHz  =>  λ = 3000 m, k = 2π/3000 ≈ 2.094e-3 m^-1
#   R_moon = 1737 km  =>  x = k R ≈ 3638
#   m = 2.2 + 0.02im (regolith-like).
#   plane wave on +z, polarized x̂; "farside" is the +z hemisphere.
#
# Surface evaluation just outside the Moon: r = R · 1.0001 (~174 m above).
# Sweep μ = cos θ from 1 (antipode) to 0 (limb), φ = 0.
#
# Allowed files: this script (new) and figures/bassett_100khz_validation.png.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf, @sprintf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

using CairoMakie

setprecision(BigFloat, 256)

# --- physical constants -----------------------------------------------------
const R_MOON  = 1.737e6                    # m
const LAMBDA  = 3000.0                     # m   (100 kHz)
const K_WAVE  = 2π / LAMBDA
const X_SIZE  = K_WAVE * R_MOON            # ~3638
const M_REF   = 2.2 + 0.02im

const KR_OVER_X = 1.0001                   # ~174 m above the surface
const KR_F64    = KR_OVER_X * X_SIZE       # = K_WAVE * R * 1.0001

# BigFloat versions for the antipode-precision check
const K_BIG  = 2 * big(π) / big(LAMBDA)
const X_BIG  = K_BIG * big(R_MOON)
const M_BIG  = Complex{BigFloat}(big"2.2", big"0.02")
const KR_BIG = big"1.0001" * X_BIG

println("=== Bassett et al. 2020 LF lunar-shadow validation @ 100 kHz ===")
@printf "λ              = %.1f m\n"  LAMBDA
@printf "k              = %.6e m^-1\n" K_WAVE
@printf "R_moon         = %.3f km\n"   (R_MOON/1000)
@printf "x = kR         = %.6f\n"      X_SIZE
@printf "kr/x (height)  = %.6f  (~ %.1f m above surface)\n" KR_OVER_X (R_MOON*(KR_OVER_X-1))
@printf "kr             = %.6f\n"      KR_F64
println("nmax (F64 NF default) = ", Mie._default_nf_nmax(X_SIZE, M_REF))

# --- 9-point μ-sweep --------------------------------------------------------
const μ_SWEEP = [1.0, 0.99, 0.95, 0.9, 0.8, 0.7, 0.5, 0.3, 0.0]

# Surface position angle from antipode (deg).  μ=1 is the antipode; the
# polar angle θ from +z is acos(μ).  "surface_position_deg" is just θ in deg.
function intensity_at(μ::Real)
    Er, Eθ, Eφ = mie_near_field(X_SIZE, M_REF, KR_F64, μ, 0.0)
    return abs2(Er) + abs2(Eθ) + abs2(Eφ)
end

println()
println("--- 9-point F64 sweep (φ = 0, kr/x = 1.0001) ---")
@printf "%-6s %-22s %-12s %-14s %-12s\n" "μ" "surface_pos_deg" "kr/x" "|E|^2" "|E|^2_dB"
println("-"^78)

I_vals  = Float64[]
θ_degs  = Float64[]
for μ in μ_SWEEP
    I = intensity_at(μ)
    push!(I_vals, I)
    θd = acosd(μ)
    push!(θ_degs, θd)
    Idb = 10 * log10(max(I, eps(Float64)))
    @printf "%-6.3f %-22.4f %-12.6f %-14.6e %-12.4f\n" μ θd KR_OVER_X I Idb
end

# --- F64 vs BigFloat agreement at antipode (μ=1) ----------------------------
println()
println("--- F64 vs BigFloat-256 at antipode (μ=1) ---")
t0 = time()
Erb, Eθb, Eφb = mie_near_field(X_BIG, M_BIG, KR_BIG, big(1.0), big(0.0))
dt = time() - t0
I_big = abs2(Erb) + abs2(Eθb) + abs2(Eφb)
I_big_f64 = Float64(I_big)
I_f64 = I_vals[1]
relerr = abs(I_f64 - I_big_f64) / I_big_f64
@printf "F64       |E|^2 = %.10e\n" I_f64
@printf "BigFloat  |E|^2 = %.10e\n" I_big_f64
@printf "rel. err        = %.3e   (BigFloat call %.2f s)\n" relerr dt
@printf "matching digits = %.1f\n" (-log10(max(relerr, eps(Float64))))

# --- crossing of -50 dB (linear interp in dB vs θ_deg) ----------------------
I_db = 10 .* log10.(max.(I_vals, eps(Float64)))
function crossing(target_dB)
    # walking from antipode (θ=0) outward, find first θ where I_db crosses target.
    for k in 1:length(θ_degs)-1
        a = I_db[k]; b = I_db[k+1]
        if (a - target_dB) * (b - target_dB) ≤ 0
            θa = θ_degs[k]; θb = θ_degs[k+1]
            t = (target_dB - a) / (b - a)
            return θa + t * (θb - θa)
        end
    end
    return NaN
end
θ_minus10 = crossing(-10.0)
θ_minus50 = crossing(-50.0)
θ_minus90 = crossing(-90.0)
println()
println("--- contour crossings (linear interp in dB across the 9-point sweep) ---")
@printf "θ at |E|^2 = -10 dB: %s\n" (isnan(θ_minus10) ? "not crossed in sweep" : @sprintf("%.3f deg", θ_minus10))
@printf "θ at |E|^2 = -50 dB: %s\n" (isnan(θ_minus50) ? "not crossed in sweep" : @sprintf("%.3f deg", θ_minus50))
@printf "θ at |E|^2 = -90 dB: %s\n" (isnan(θ_minus90) ? "not crossed in sweep" : @sprintf("%.3f deg", θ_minus90))

# --- plot --------------------------------------------------------------------
const FIG_PATH = joinpath(@__DIR__, "..", "figures", "bassett_100khz_validation.png")
mkpath(dirname(FIG_PATH))

fig = Figure(size = (800, 500))
ax = Axis(fig[1, 1];
          xlabel = "Surface polar angle from antipode  θ = acos(μ)  [deg]",
          ylabel = "|E|² (dB)",
          title  = "Bassett-2020 100 kHz lunar shadow validation\n(x ≈ 3638, m = 2.2 + 0.02i, kr/x = 1.0001)")

# horizontal reference lines for Bassett's contours
hlines!(ax, [-10.0]; color = :tomato,    linestyle = :dash, label = "-10 dB (Bassett)")
hlines!(ax, [-50.0]; color = :seagreen,  linestyle = :dash, label = "-50 dB (Bassett 'radio quiet')")
hlines!(ax, [-90.0]; color = :slateblue, linestyle = :dash, label = "-90 dB (Bassett)")

scatterlines!(ax, θ_degs, I_db; color = :black, markersize = 9, label = "Mie F64 (this code)")

axislegend(ax; position = :rb)

save(FIG_PATH, fig)
println()
println("wrote $FIG_PATH")
