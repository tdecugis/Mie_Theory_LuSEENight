#
# Scan D64 reliability vs μ (angle from forward axis) at fixed kr/x.
# Finds where D64 fails as μ → 1 by comparing against BF-256.
#
# Usage:  julia d64_axis_scan.jl
#
# Typical runtime: ~15 min (BF-256 is expensive at x = 3.64e5).
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf
using DoubleFloats

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

const R_MOON  = 1.737e6
const C_LIGHT = 2.99792458e8
const FREQ    = 10e6
const M_REG   = 2.92 + 0.0982im

const k_d   = Double64(2π) / Double64(C_LIGHT / FREQ)
const X_D64 = k_d * Double64(R_MOON)
const M_D64 = Complex{Double64}(Double64(real(M_REG)), Double64(imag(M_REG)))

const k_b   = 2 * big(π) / big(C_LIGHT / FREQ)
const X_BF  = k_b * big(R_MOON)
const M_BF  = Complex{BigFloat}(big(real(M_REG)), big(imag(M_REG)))

# μ scan: dense near μ = 1 where the transition happens
const MU_VALS = [0.75, 0.80, 0.85, 0.875, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 1.0]
const KR_X    = 1.2    # most challenging ratio from earlier check

println("="^88)
println("D64 axis scan: μ ∈ [0.75, 1.0],  kr/x = $KR_X,  x ≈ $(round(Float64(X_D64), digits=0))")
println("m = $M_REG,  oracle = BigFloat-256")
println("="^88)
@printf "\n  %-8s  %-8s  %14s  %14s  %10s  %8s\n" "μ" "θ (°)" "|E|²_D64" "|E|²_BF" "rel_err" "BF time"
println("  " * "─"^72)

for μ in MU_VALS
    θ_deg = acosd(μ)

    kr_d = X_D64 * Double64(KR_X)
    μ_d  = Double64(μ)
    t0 = time()
    Er, Eθ, Eφ = mie_near_field(X_D64, M_D64, kr_d, μ_d, Double64(0))
    I_d = Float64(abs2(Er) + abs2(Eθ) + abs2(Eφ))
    t1 = time()

    kr_b = X_BF * big(KR_X)
    μ_b  = big(μ)
    Er_b, Eθ_b, Eφ_b = mie_near_field(X_BF, M_BF, kr_b, μ_b, big(0.0))
    I_b = Float64(abs2(Er_b) + abs2(Eθ_b) + abs2(Eφ_b))
    t2 = time()

    rel = I_b > 0 ? abs(I_d - I_b) / I_b : NaN
    flag = rel > 0.01 ? "  ← FAIL" : (rel > 1e-6 ? "  ← warn" : "")
    @printf "  %-8.4f  %-8.2f  %14.4e  %14.4e  %10.3e  %6.1fs%s\n" μ θ_deg I_d I_b rel (t2-t1) flag
    flush(stdout)
end

println()
println("Interpretation:  rel_err < 1e-6 → D64 reliable")
println("                 rel_err 1e-6..1e-2 → D64 marginal")
println("                 rel_err > 1e-2 → D64 unreliable, use BigFloat")
