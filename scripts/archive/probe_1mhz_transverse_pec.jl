#
# 1 MHz transverse off-axis probe behind the Moon: PEC vs Moon-m.
#
# Goal: verify that the on-axis "Poisson spot" brightness for a PEC-like
# sphere (m = 100 + 100im) at 1 MHz is genuinely on-axis-only, i.e. moving
# transversely at fixed z = R + 28 km drops |E|^2 deep into the geometric
# shadow regime. Compare against the same transverse cut for Moon-m
# (m = 2.2 + 0.02im).
#
# Setup (matches scripts/probe_1mhz_m_sweep.jl on-axis baseline):
#   λ = 300 m (1 MHz), R = 1737 km, x_mie = k R ≈ 3.638e4
#   Fixed z = R + 28 km = 1.765e6 m
#   Sweep x_pos ∈ {0, 250, 500, 1000, 1500} km (transverse offset)
#   Per point: r = sqrt(x_pos^2 + z^2), kr = k r, μ = z/r, φ = 0
#   m ∈ {100 + 100im (PEC-like), 2.2 + 0.02im (Moon)}
#
# Compute |E|^2 in BigFloat-256 for each of the 5×2 = 10 probes.
#
# Allowed file: this script (new). No edits elsewhere.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

# --- physical constants -----------------------------------------------------
const R_MOON = 1.737e6                     # m
const LAMBDA = 300.0                       # m
const K_BIG  = 2 * big(π) / big(LAMBDA)
const X_BIG  = K_BIG * big(R_MOON)
const DZ_M   = big(28.0) * big(1000.0)     # 28 km behind back surface
const Z_BIG  = big(R_MOON) + DZ_M

println("BigFloat precision = ", precision(BigFloat), " bits")
@printf "x_mie       = %.6f\n" Float64(X_BIG)
@printf "z (m)       = %.6e   (R + 28 km)\n" Float64(Z_BIG)

# --- transverse sweep -------------------------------------------------------
const X_POS_KM = [0.0, 250.0, 500.0, 1000.0, 1500.0]

const M_CASES = [
    ("PEC",  Complex{BigFloat}(big"100", big"100")),
    ("Moon", Complex{BigFloat}(big"2.2", big"0.02")),
]

println()
println("--- BigFloat-256 transverse off-axis probe at z = R + 28 km ---")
@printf "%-10s %-12s %-12s %-8s %-30s %-12s %-10s\n" "x_pos_km" "kr/x" "μ" "m_lbl" "|E|^2 (BigFloat)" "|E|^2 dB" "wall_s"
println("-"^110)

results = NamedTuple[]
for x_pos_km in X_POS_KM
    x_big  = big(x_pos_km) * big(1000.0)
    rb     = sqrt(x_big^2 + Z_BIG^2)
    krb    = K_BIG * rb
    μb     = Z_BIG / rb
    φb     = big(0.0)
    krx    = krb / X_BIG
    for (label, m_big) in M_CASES
        t0 = time()
        Er, Eθ, Eφ = mie_near_field(X_BIG, m_big, krb, μb, φb)
        dt = time() - t0
        I_big = abs2(Er) + abs2(Eθ) + abs2(Eφ)
        I_f64 = Float64(I_big)
        I_dB  = 10 * log10(max(I_f64, eps(Float64) * eps(Float64)))
        @printf "%-10.1f %-12.6f %-12.8f %-8s %-30s %-12.3f %-10.2f\n" x_pos_km Float64(krx) Float64(μb) label string(I_big) I_dB dt
        push!(results, (x_pos_km = x_pos_km, krx = Float64(krx), μ = Float64(μb), m_lbl = label, I = I_f64, I_dB = I_dB))
    end
end

# --- side-by-side transverse profile per m ---------------------------------
println()
println("--- transverse profiles by m, with on-axis ratio ---")
for (label, _m) in M_CASES
    rows = filter(r -> r.m_lbl == label, results)
    I_on_axis = rows[1].I
    println()
    println("m = $label:")
    @printf "  %-10s %-12s %-14s %-12s %-14s\n" "x_pos_km" "kr/x" "|E|^2" "|E|^2 dB" "I/I(x=0)"
    for r in rows
        @printf "  %-10.1f %-12.6f %-14.4g %-12.3f %-14.4g\n" r.x_pos_km r.krx r.I r.I_dB (r.I / I_on_axis)
    end
end

# --- PEC vs Moon ratio per x_pos -------------------------------------------
println()
println("--- PEC / Moon |E|^2 ratio at each x_pos ---")
@printf "%-10s %-14s %-14s %-14s\n" "x_pos_km" "|E|^2 PEC" "|E|^2 Moon" "PEC/Moon"
for x_pos_km in X_POS_KM
    pec_row  = first(filter(r -> r.m_lbl == "PEC"  && r.x_pos_km == x_pos_km, results))
    moon_row = first(filter(r -> r.m_lbl == "Moon" && r.x_pos_km == x_pos_km, results))
    @printf "%-10.1f %-14.4g %-14.4g %-14.4g\n" x_pos_km pec_row.I moon_row.I (pec_row.I / moon_row.I)
end
