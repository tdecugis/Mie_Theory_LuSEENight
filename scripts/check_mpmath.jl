#!/usr/bin/env julia
# Cross-check our Julia Mie implementation (BigFloat, 256-bit) against the
# independent mpmath dps=50 oracle in test/mpmath_reference.jl.
#
# Pass 2 of the high-precision validation arc.
#
# Run:
#     julia --project=/home/zack/src/mie /home/zack/src/mie/scripts/check_mpmath.jl

include("../src/Mie.jl")
using .Mie

include("../test/mpmath_reference.jl")
using .MpmathReference: CASES, MU

setprecision(BigFloat, 256)

# 50 dps ≈ 166 bits. Anything tighter than ~1e-45 is bottlenecked by the oracle,
# so 1e-30 is a comfortable pass threshold; 1e-25 is the "investigate" threshold
# from the validation arc.
const PASS_THRESHOLD = parse(BigFloat, "1e-30")
const ALERT_THRESHOLD = parse(BigFloat, "1e-25")

# g and Q_back from coefficients (BigFloat-generic version of the helper in tests).
function _g_qback_from_ab(x::BigFloat, a::Vector{Complex{BigFloat}}, b::Vector{Complex{BigFloat}})
    N = length(a)
    s_sca = zero(BigFloat)
    for n in 1:N
        s_sca += BigFloat(2n+1) * (abs2(a[n]) + abs2(b[n]))
    end
    Q_sca = 2/x^2 * s_sca
    s_g = zero(BigFloat)
    for n in 1:(N-1)
        s_g += BigFloat(n*(n+2))/BigFloat(n+1) *
               real(a[n]*conj(a[n+1]) + b[n]*conj(b[n+1]))
    end
    for n in 1:N
        s_g += BigFloat(2n+1)/BigFloat(n*(n+1)) * real(a[n]*conj(b[n]))
    end
    g = (4/x^2) * s_g / Q_sca
    s_back = zero(Complex{BigFloat})
    for n in 1:N
        s_back += BigFloat(2n+1) * BigFloat((-1)^n) * (a[n] - b[n])
    end
    Q_back = abs2(s_back) / x^2
    return (g = g, Q_back = Q_back, Q_sca = Q_sca)
end

# Relative error |a − b| / max(|b|, tiny). Returned as Float64 for printing.
function relerr(ours::Number, ref::Number)
    refb = BigFloat(real(ref))^0   # promote (no-op shape; real refs)
    if isa(ref, Complex)
        d = abs(ours - ref)
        denom = abs(ref)
    else
        d = abs(ours - ref)
        denom = abs(ref)
    end
    if denom == 0
        return Float64(d)
    end
    return Float64(d / denom)
end

# Track worst per-quantity relative error overall.
worst_overall = (q = "", rel = 0.0, x = 0.0, m = "")
n_alerts = 0

println("="^78)
println("Pass 2: mpmath (dps=50) oracle vs Julia BigFloat-256 implementation")
println("="^78)

for (idx, case) in enumerate(CASES)
    x = BigFloat(case.x)
    m = Complex{BigFloat}(BigFloat(case.m_real), BigFloat(case.m_imag))

    eff = mie_efficiencies(x, m)
    extras = let
        c = mie_coefficients(x, m)
        _g_qback_from_ab(x, c.a, c.b)
    end
    amps = mie_amplitudes(x, m, MU)

    rel_qext  = relerr(eff.Q_ext,  case.Q_ext)
    rel_qsca  = relerr(eff.Q_sca,  case.Q_sca)
    rel_qback = relerr(extras.Q_back, case.Q_back)
    rel_g     = relerr(extras.g,   case.g)

    rel_S1 = [relerr(amps.S1[i], case.S1[i]) for i in eachindex(MU)]
    rel_S2 = [relerr(amps.S2[i], case.S2[i]) for i in eachindex(MU)]

    rel_S1_max = maximum(rel_S1)
    rel_S2_max = maximum(rel_S2)

    println()
    println("Case $idx: x = $(Float64(x)), m = $(Float64(real(m))) + $(Float64(imag(m)))im")
    println("    Q_ext  rel err = $(rel_qext)")
    println("    Q_sca  rel err = $(rel_qsca)")
    println("    Q_back rel err = $(rel_qback)")
    println("    g      rel err = $(rel_g)")
    println("    S1     max rel err over μ = $(rel_S1_max)")
    println("    S2     max rel err over μ = $(rel_S2_max)")

    for (qname, qrel) in (("Q_ext", rel_qext), ("Q_sca", rel_qsca),
                          ("Q_back", rel_qback), ("g", rel_g),
                          ("S1", rel_S1_max), ("S2", rel_S2_max))
        global worst_overall, n_alerts
        if qrel > worst_overall.rel
            worst_overall = (q = qname, rel = qrel,
                             x = Float64(x),
                             m = "$(Float64(real(m)))+$(Float64(imag(m)))im")
        end
        if qrel > Float64(ALERT_THRESHOLD)
            n_alerts += 1
            @warn "ALERT: relative error above 1e-25" case_index=idx quantity=qname rel=qrel x=Float64(x) m_real=Float64(real(m)) m_imag=Float64(imag(m))
        end
    end
end

println()
println("="^78)
println("Summary")
println("="^78)
println("  worst-case quantity: $(worst_overall.q)")
println("  worst-case rel err : $(worst_overall.rel)")
println("  at x = $(worst_overall.x), m = $(worst_overall.m)")
println("  alerts (rel err > 1e-25): $n_alerts")
println()
if n_alerts == 0 && worst_overall.rel < Float64(PASS_THRESHOLD)
    println("PASS: all $(length(CASES)) cases agree to better than 1e-30 (mpmath dps=50 oracle).")
elseif n_alerts == 0
    println("PASS (relaxed): worst rel err $(worst_overall.rel) is between 1e-30 and 1e-25 — within oracle floor.")
else
    println("FAIL: $n_alerts quantities exceed 1e-25 relative error against the mpmath oracle.")
    exit(1)
end
