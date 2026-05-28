#
# 1 MHz on-axis Mie scattering: m-sweep at fixed (x, kr/x, μ).
#
# Hypothesis under test: the shallow on-axis shadow at 1 MHz behind the Moon
# (|E|^2 ~ 0.03-0.10) reflects an Im(m) = 0.02 that is too small to produce
# diffractive opacity. Sweep m at fixed (x_mie, kr/x, μ) to isolate the role
# of Im(m).
#
# Setup (held fixed except m):
#   λ = 300 m (1 MHz), R = 1737 km, x_mie = k R ≈ 3.638e4
#   Field point on +z axis: z = R + 28 km = 1.765e6 m, x_pos = 0
#       => kr ≈ k z, μ = 1, φ = 0, kr/x ≈ 1.016
#
# m values:
#   2.2 + 0.02im  (Moon baseline)
#   2.2 + 0.1im
#   2.2 + 0.5im
#   2.2 + 1.0im
#   10  + 10im
#   100 + 100im
#
# Compute |E|^2 in BigFloat-256 and print Re(m), Im(m), |E|^2, |E|^2 dB.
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
const KR_BIG = K_BIG * Z_BIG               # on +z axis => r = z
const MU_BIG = big(1.0)
const PHI_BIG = big(0.0)

println("BigFloat precision = ", precision(BigFloat), " bits")
@printf "x_mie       = %.6f\n" Float64(X_BIG)
@printf "z (m)       = %.6e\n" Float64(Z_BIG)
@printf "kr          = %.6f\n" Float64(KR_BIG)
@printf "kr / x_mie  = %.9f\n" Float64(KR_BIG / X_BIG)
@printf "μ           = %.1f, φ = %.1f\n" Float64(MU_BIG) Float64(PHI_BIG)

# --- m sweep ----------------------------------------------------------------
const M_LIST = [
    (big"2.2", big"0.02"),
    (big"2.2", big"0.1"),
    (big"2.2", big"0.5"),
    (big"2.2", big"1.0"),
    (big"10",  big"10"),
    (big"100", big"100"),
]

println()
println("--- BigFloat-256 m-sweep at fixed (x, kr/x, μ) ---")
@printf "%-10s %-10s %-30s %-12s %-10s\n" "Re(m)" "Im(m)" "|E|^2 (BigFloat)" "|E|^2 dB" "wall_s"
println("-"^85)

results = NamedTuple[]
for (re_m, im_m) in M_LIST
    m_big = Complex{BigFloat}(re_m, im_m)
    t0 = time()
    Er, Eθ, Eφ = mie_near_field(X_BIG, m_big, KR_BIG, MU_BIG, PHI_BIG)
    dt = time() - t0
    I_big = abs2(Er) + abs2(Eθ) + abs2(Eφ)
    I_f64 = Float64(I_big)
    I_dB  = 10 * log10(max(I_f64, eps(Float64) * eps(Float64)))
    @printf "%-10.4g %-10.4g %-30s %-12.3f %-10.2f\n" Float64(re_m) Float64(im_m) string(I_big) I_dB dt
    push!(results, (re_m = Float64(re_m), im_m = Float64(im_m), I = I_f64, I_dB = I_dB))
end

# --- ratios across the sweep ------------------------------------------------
println()
println("Ratios |E|^2(m_baseline) / |E|^2(m):")
I0 = results[1].I
@printf "%-10s %-10s %-14s %-14s\n" "Re(m)" "Im(m)" "|E|^2" "ratio_to_base"
for r in results
    @printf "%-10.4g %-10.4g %-14.4g %-14.4g\n" r.re_m r.im_m r.I (I0 / r.I)
end
