#
# Double64 reliability check in the documented near-field failure regime:

#   μ ∈ [0.5, 1],  kr/x ∈ [1.1, 2.3]   (DEVELOPMENT.md)
#
# Two tiers, same (μ, kr/x) grid:
#   Tier 1 — x = 3.64e5 (10 MHz Moon), D64 vs BF-256   (~30 s)
#   Tier 2 — x = 3.00e6 (82 MHz Moon), D64 vs Float128  (~15 min)
#
# Run Tier 2 with:   julia d64_failure_regime_check.jl --x3e6
#
# Interpretation:
#   rel_err < 1e-5   → D64 reliable at this point

#   rel_err ~ 1e-4   → D64 marginal (~4 significant digits), matches DEVELOPMENT
#   rel_err > 1e-2   → D64 unreliable, use BigFloat
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf
using DoubleFloats
using Quadmath

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

const RUN_TIER2 = "--x3e6" in ARGS

const M_REGOLITH = 2.92 + 0.0982im   # user-specified lunar regolith

# (μ, kr/x, label, in_failure_regime)
# Failure regime: μ ∈ [0.5, 1], kr/x ∈ [1.1, 2.3]  (DEVELOPMENT)
const PROBES = [
    # --- control points (outside failure regime) ---
    (-0.7,  1.2, "lit side",          false),
    ( 0.0,  1.2, "terminator",        false),
    ( 0.9,  5.0, "far shadow",        false),
    # --- failure regime grid ---
    ( 0.5,  1.2, "fail: μ=0.5 kr/x=1.2", true),
    ( 0.5,  1.7, "fail: μ=0.5 kr/x=1.7", true),
    ( 0.5,  2.2, "fail: μ=0.5 kr/x=2.2", true),
    ( 0.75, 1.2, "fail: μ=0.75 kr/x=1.2",true),
    ( 0.75, 1.7, "fail: μ=0.75 kr/x=1.7",true),
    ( 0.75, 2.2, "fail: μ=0.75 kr/x=2.2",true),
    ( 1.0,  1.2, "fail: μ=1.0 kr/x=1.2", true),
    ( 1.0,  1.7, "fail: μ=1.0 kr/x=1.7", true),
    ( 1.0,  2.2, "fail: μ=1.0 kr/x=2.2", true),
]

function intensity(x, m, μ_val, kr_x_ratio)
    T  = real(typeof(x))
    Tc = Complex{T}
    kr = x * T(kr_x_ratio)
    Er, Eθ, Eφ = mie_near_field(x, Tc(m), kr, T(μ_val), zero(T))
    return abs2(Er) + abs2(Eθ) + abs2(Eφ)
end

function run_tier(tier_label, x_d64, x_hi, m, OracleType)
    println("─"^90)
    println("$tier_label")
    println("  x_D64 = $(Float64(x_d64)),  oracle = $OracleType")
    println("─"^90)
    @printf "  %-28s  %-6s  %14s  %14s  %10s\n" "point" "fail?" "|E|²_D64" "|E|²_oracle" "rel_err"
    println("  " * "─"^82)

    for (μ, kr_x, label, is_fail) in PROBES
        t0 = time()
        I_d64   = Float64(intensity(x_d64, Complex{Double64}(m), μ, kr_x))
        t1 = time()
        I_oracle = Float64(intensity(x_hi,  Complex{OracleType}(m), μ, kr_x))
        t2 = time()

        rel = I_oracle > 0 ? abs(I_d64 - I_oracle) / I_oracle : NaN
        flag = is_fail ? "  *" : "   "
        @printf "  %-28s  %s   %14.6e  %14.6e  %10.3e  (D64 %.1fs, ora %.1fs)\n" label flag I_d64 I_oracle rel (t1-t0) (t2-t1)
    end
    println()
end

# ── Tier 1: 10 MHz Moon, D64 vs BF-256 ──────────────────────────────────────
const R_MOON = 1.737e6
const C_LIGHT = 2.99792458e8

freq1 = 10e6
x1_f64 = 2π * R_MOON * freq1 / C_LIGHT
x1_d64 = Double64(2) * Double64(π) * Double64(R_MOON) * Double64(freq1) / Double64(C_LIGHT)

setprecision(BigFloat, 256)
x1_bf  = 2 * big(π) * big(R_MOON) * big(freq1) / big(C_LIGHT)

println()
println("="^90)
println("D64 NEAR-FIELD FAILURE-REGIME CHECK")
println("="^90)
println()

run_tier("TIER 1 — 10 MHz Moon (x ≈ $(round(x1_f64, digits=0))), oracle = BigFloat-256",
         x1_d64, x1_bf, M_REGOLITH, BigFloat)

# ── Tier 2: 82 MHz Moon, D64 vs Float128 ─────────────────────────────────────
if RUN_TIER2
    freq2 = 82e6
    x2_f64 = 2π * R_MOON * freq2 / C_LIGHT
    x2_d64 = Double64(2) * Double64(π) * Double64(R_MOON) * Double64(freq2) / Double64(C_LIGHT)
    x2_f128 = Float128(2) * Float128(π) * Float128(R_MOON) * Float128(freq2) / Float128(C_LIGHT)

    println("Note: Tier 2 uses Float128 (39 digits) as oracle, not BF-256 (77 digits).")
    println("      Float128 has 39 - ~27_cancel ≈ 12 correct digits in the failure regime,")
    println("      vs D64's ~4. Sufficient to diagnose D64 accuracy.")
    println()
    run_tier("TIER 2 — 82 MHz Moon (x ≈ $(round(x2_f64, sigdigits=4))), oracle = Float128",
             x2_d64, x2_f128, M_REGOLITH, Float128)
else
    println("Tier 2 (x ≈ 3×10⁶, D64 vs Float128, ~15 min) skipped.")
    println("Run with:  julia d64_failure_regime_check.jl --x3e6")
    println()
end
