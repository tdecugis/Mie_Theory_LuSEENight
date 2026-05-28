#
# 1 MHz on-axis BigFloat-precision sweep at the Moon back-surface "28 km" point.
#
# Goal: settle whether the BigFloat-256 result |E|^2 ≈ 0.1023 at this point is
# real physics or precision-floor noise that gets amplified by catastrophic
# cancellation in the Mie series. The test is to repeat the calculation at
# BigFloat-512 (and optionally BigFloat-1024) and see whether the answer
# changes.
#
# Setup (held fixed, matches scripts/probe_1mhz_shadow_depth.jl conventions):
#   R       = 1.737e6 m (Moon radius)
#   λ       = 300 m (1 MHz)
#   k       = 2π/λ
#   x_mie   = k R ≈ 36379.64
#   m       = 2.2 + 0.02im
#   point   : x_pos = 0, z = R + 28 km = 1.765e6 m
#             so on +z axis behind the Moon, μ = 1, φ = 0
#             kr = k z ≈ 36966.07,   kr/x ≈ 1.01612
#
# Output (per precision):
#   - precision in bits, walltime
#   - |E|^2 (full BigFloat string, plus Float64 truncation)
#   - |E_r|, |E_theta|, |E_phi|
#
# Allowed file: this script (new). No edits elsewhere.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

# --- physical constants -----------------------------------------------------
const R_MOON  = 1.737e6   # m
const LAMBDA  = 300.0     # m  (1 MHz)
const DZ_BACK = 28.0e3    # m  (28 km behind the back surface, on +z axis)

"""
    probe_at_precision(prec_bits) -> NamedTuple

Sets BigFloat precision, big()-promotes all inputs, calls `mie_near_field`
once at the back-surface +z probe point, and returns timing + components.
"""
function probe_at_precision(prec_bits::Int)
    setprecision(BigFloat, prec_bits)

    # Promote everything fresh at the requested precision.
    R   = big(R_MOON)
    λ   = big(LAMBDA)
    k   = 2 * big(π) / λ
    x   = k * R
    m   = Complex{BigFloat}(big"2.2", big"0.02")

    z   = R + big(DZ_BACK)
    r   = z                     # on +z axis: x_pos = 0, y = 0
    kr  = k * r
    μ   = big(1.0)
    φ   = big(0.0)
    krx = kr / x

    # Warm-up not needed for honest timing of a single BigFloat call —
    # the kernel does not depend on @inbounds-amenable F64 codegen.
    t0 = time()
    Er, Eθ, Eφ = mie_near_field(x, m, kr, μ, φ)
    dt = time() - t0

    aEr = abs(Er)
    aEθ = abs(Eθ)
    aEφ = abs(Eφ)
    I   = abs2(Er) + abs2(Eθ) + abs2(Eφ)

    return (
        prec_bits = prec_bits,
        x         = x,
        kr        = kr,
        krx       = krx,
        Er        = Er,
        Eθ        = Eθ,
        Eφ        = Eφ,
        aEr       = aEr,
        aEθ       = aEθ,
        aEφ       = aEφ,
        I         = I,
        dt        = dt,
    )
end

function report(r::NamedTuple)
    println()
    println("="^78)
    @printf "BigFloat precision = %d bits   (walltime = %.2f s)\n" r.prec_bits r.dt
    println("-"^78)
    @printf "x_mie     = %s\n"  string(Float64(r.x))
    @printf "kr        = %s\n"  string(Float64(r.kr))
    @printf "kr / x    = %s\n"  string(Float64(r.krx))
    println()
    println("Components (BigFloat magnitudes; full precision):")
    println("  |E_r|     = ", r.aEr)
    println("  |E_theta| = ", r.aEθ)
    println("  |E_phi|   = ", r.aEφ)
    println()
    println("|E|^2 (BigFloat full precision):")
    println("  ", r.I)
    @printf "|E|^2 (Float64) = %.6e\n" Float64(r.I)
    I_f = Float64(r.I)
    if I_f > 0
        @printf "|E|^2 (dB)      = %.3f\n" (10 * log10(I_f))
    end
end

println("Probe: 1 MHz Moon, on-axis +z, 28 km behind back surface")
println("       R = ", R_MOON, " m,  λ = ", LAMBDA, " m,  Δz = ", DZ_BACK, " m")
println("       m = 2.2 + 0.02 im")
println()

# --- BF-256 (re-confirm prior result) --------------------------------------
r256 = probe_at_precision(256)
report(r256)

# --- BF-512 (the test) -----------------------------------------------------
r512 = probe_at_precision(512)
report(r512)

# Decide whether to also do BF-1024.
I256 = Float64(r256.I)
I512 = Float64(r512.I)
rel_change = abs(I512 - I256) / max(abs(I256), eps())

println()
println("="^78)
@printf "BF-256 |E|^2 = %.6e\n" I256
@printf "BF-512 |E|^2 = %.6e\n" I512
@printf "relative change = %.3e\n" rel_change

# If the two answers disagree by more than ~1e-10 (i.e. far above either
# precision floor), the result is precision-amplified noise. Run BF-1024
# to bracket convergence.
need_1024 = rel_change > 1e-10

if need_1024
    println()
    println("BF-256 and BF-512 disagree → running BF-1024 to bracket convergence...")
    r1024 = probe_at_precision(1024)
    report(r1024)

    I1024 = Float64(r1024.I)
    rel_512_1024 = abs(I1024 - I512) / max(abs(I512), eps())
    println()
    println("="^78)
    println("Convergence summary:")
    @printf "  BF-256  |E|^2 = %.6e\n" I256
    @printf "  BF-512  |E|^2 = %.6e\n" I512
    @printf "  BF-1024 |E|^2 = %.6e\n" I1024
    @printf "  rel change 256→512  = %.3e\n" rel_change
    @printf "  rel change 512→1024 = %.3e\n" rel_512_1024
    if I1024 > 0
        @printf "  BF-1024 |E|^2 (dB) = %.3f\n" (10 * log10(I1024))
    end
else
    println()
    println("BF-256 and BF-512 agree to better than 1e-10 → 0.1023 appears stable.")
end
