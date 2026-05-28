#
# Precision-ladder check on `mie_near_field` at the antipode of the Moon
# at 10 MHz: F64 / Double64 / BigFloat-256.
#
# Setup:
#   x   = 2π · 1.737e6 / 30  ≈ 363,796.4
#   m   = 2.2 + 0.02im
#   kr  ≈ 369,617.2   (i.e. 28 km behind the back surface)
#   μ   = 1.0         (on-axis)
#   φ   = 0.0
#
# Float64 returns |E|² ≈ 9.2×10⁵ here. The Babinet/Poisson-spot expectation for
# a fully opaque sphere is |E|² ≈ 1. At μ = 1 the angle functions
# π_n(1) = τ_n(1) = n(n+1)/2 grow as fast as n², reaching ~6.5×10¹⁰ at the
# Wiscombe truncation. The scattered-field sum has terms of magnitude
# 10⁸–10¹¹ that must coherently cancel against the incident wave (magnitude 1)
# to give the small Poisson-spot answer. This script measures whether the
# cancellation is being lost to floating-point roundoff.
#
# scattnlay can't reach this x (silent stability bailout at x ≥ 1e4), so we
# use Julia's BigFloat as the oracle.
#
# Forbidden to touch src/, test/. Only this file is created.
#

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie
using DoubleFloats: Double64
using Printf: @printf, @sprintf

setprecision(BigFloat, 256)

# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------

const R_MOON_M  = 1.737e6        # Moon radius (m)
const LAMBDA_M  = 30.0           # wavelength at 10 MHz (m)
const X         = 2π * R_MOON_M / LAMBDA_M     # ≈ 363796.4
# Field point: 28 km behind the back surface, on the -z axis as seen from the
# +z propagation direction. "Antipode" here means μ = cos θ = 1 in our
# convention (θ is polar angle from +z): θ = 0 puts the field point on the +z
# axis, well beyond the sphere boundary in the *forward* direction. That is
# the geometry where the Poisson bright spot lives.
const KR        = 2π * (R_MOON_M + 28e3) / LAMBDA_M  # ≈ 369617.2
const MU        = 1.0
const PHI       = 0.0
const M_RE      = 2.2
const M_IM      = 0.02

# Soft cap on the BigFloat call. Memory says a BigFloat-256 evaluation at this
# scale takes ~20 min; the brief allows up to ~30 min before aborting.
const BIG_BUDGET_S   = 30 * 60.0
const BIG_HARD_ABORT = 60 * 60.0   # if it goes past 1 hour, give up entirely

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

# |E|² as a BigFloat from any complex 3-tuple.
function abs2_total(E)
    Er, Eθ, Eφ = E
    return abs2(big(Er)) + abs2(big(Eθ)) + abs2(big(Eφ))
end

# Component-wise relative error vs reference, computed in BigFloat.
function relerr_component(val::Complex, ref::Complex)
    d = abs(big(val) - big(ref))
    den = abs(big(ref))
    return den == 0 ? (d == 0 ? big(0) : big(Inf)) : d / den
end

# Pretty-print a complex number with enough precision to expose drift.
fmt_c(z) = @sprintf("(% .12e %+.12ei)", Float64(real(big(z))), Float64(imag(big(z))))

call_f64() = mie_near_field(Float64(X),
                            Complex{Float64}(M_RE, M_IM),
                            Float64(KR), Float64(MU), Float64(PHI))

call_d64() = mie_near_field(Double64(X),
                            Complex{Double64}(Double64(M_RE), Double64(M_IM)),
                            Double64(KR), Double64(MU), Double64(PHI))

call_big() = mie_near_field(big(X),
                            Complex{BigFloat}(big(M_RE), big(M_IM)),
                            big(KR), big(MU), big(PHI))

# Run a closure once to force JIT compile, then once more for timing.
function timed_run(name::String, f)
    @printf("  [%s] warmup...\n", name); flush(stdout)
    t0 = time()
    out = f()
    tw = time() - t0
    @printf("  [%s] warmup done (%.2f s); measuring...\n", name, tw); flush(stdout)
    t0 = time()
    out = f()
    t = time() - t0
    return out, t
end

# Run BigFloat in a background task and poll, so we can abort cleanly if the
# call exceeds the budget. Julia tasks don't have hard pre-emption, but if the
# main thread reports that the budget is blown we'll print the warning and
# leave the task to finish in its own time (or just exit when the script
# returns nothing else to do).
function run_big_with_budget(budget::Float64, hard_abort::Float64)
    ch = Channel{Any}(1)
    @async begin
        try
            put!(ch, call_big())
        catch err
            put!(ch, err)
        end
    end
    t0 = time()
    while true
        if isready(ch)
            return take!(ch), time() - t0
        end
        elapsed = time() - t0
        if elapsed > hard_abort
            return :hard_abort, elapsed
        end
        if elapsed > budget
            # Soft warning: keep going, but flag.
            @printf("  [BigFloat] WARNING: exceeded soft budget %.0f s (%.0f s elapsed); will keep waiting up to %.0f s\n",
                    budget, elapsed, hard_abort)
            flush(stdout)
            # Silence the warning by bumping the next checkpoint past hard_abort.
            budget = hard_abort + 1
        end
        sleep(15.0)
    end
end

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------

println("Moon antipode precision-ladder check")
println("=====================================")
@printf("x   = %.6e\n", X)
@printf("m   = %.4f + %.4fi\n", M_RE, M_IM)
@printf("kr  = %.6e   (kr/x = %.6f, depth = 28 km behind back surface)\n",
        KR, KR / X)
@printf("μ   = %.3f   (on-axis)\n", MU)
@printf("φ   = %.3f\n", PHI)

N_nf = Mie._default_nf_nmax(X, M_RE + M_IM*im)
N_mc = Mie._default_nmax(X, M_RE + M_IM*im)
@printf("default near-field nmax: %d\n", N_nf)
@printf("default Mie-coeff nmax:  %d\n", N_mc)
println()

# ----------------------------------------------------------------------------
# Float64
# ----------------------------------------------------------------------------

println("Float64")
println("-------")
Ef, tf = timed_run("Float64", call_f64)
ErF, EθF, EφF = Ef
println("E_r = ", fmt_c(ErF))
println("E_θ = ", fmt_c(EθF))
println("E_φ = ", fmt_c(EφF))
@printf("|E|² = %.6e\n", Float64(abs2_total(Ef)))
@printf("time = %.2f s\n", tf)
println()

# ----------------------------------------------------------------------------
# Double64
# ----------------------------------------------------------------------------

println("Double64")
println("--------")
Ed, td = timed_run("Double64", call_d64)
ErD, EθD, EφD = Ed
println("E_r = ", fmt_c(ErD))
println("E_θ = ", fmt_c(EθD))
println("E_φ = ", fmt_c(EφD))
@printf("|E|² = %.6e\n", Float64(abs2_total(Ed)))
@printf("time = %.2f s\n", td)
println()

# ----------------------------------------------------------------------------
# BigFloat-256 (oracle, may take ~20 min)
# ----------------------------------------------------------------------------

println("BigFloat (256-bit)")
println("------------------")
@printf("Launching BigFloat call. Soft budget %.0f s, hard abort %.0f s.\n",
        BIG_BUDGET_S, BIG_HARD_ABORT)
flush(stdout)

big_t0 = time()
big_result, big_t = run_big_with_budget(BIG_BUDGET_S, BIG_HARD_ABORT)

Eb = nothing
big_status = ""
if big_result === :hard_abort
    big_status = "hard-aborted"
    @printf("BigFloat call exceeded hard-abort budget (%.0f s elapsed). Skipping comparison.\n", big_t)
elseif big_result isa Exception
    big_status = "errored"
    @printf("BigFloat call errored: %s\n", big_result)
else
    Eb = big_result
    big_status = "ok"
    ErB, EθB, EφB = Eb
    println("E_r = ", fmt_c(ErB))
    println("E_θ = ", fmt_c(EθB))
    println("E_φ = ", fmt_c(EφB))
    @printf("|E|² = %.6e\n", Float64(abs2_total(Eb)))
    @printf("time = %.1f s\n", big_t)
    if big_t > BIG_BUDGET_S
        @printf("(exceeded soft %.0f-s budget by %.0f s)\n",
                BIG_BUDGET_S, big_t - BIG_BUDGET_S)
    end
end
println()

# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------

println("Comparison")
println("==========")

# |E|² at each precision.
e2_f64 = Float64(abs2_total(Ef))
e2_d64 = Float64(abs2_total(Ed))
e2_big = Eb === nothing ? NaN : Float64(abs2_total(Eb))

@printf("%-12s %-22s\n", "precision", "|E|²")
@printf("%-12s %-22.10e\n", "Float64",  e2_f64)
@printf("%-12s %-22.10e\n", "Double64", e2_d64)
if Eb === nothing
    @printf("%-12s %-22s\n", "BigFloat", "(unavailable: $big_status)")
else
    @printf("%-12s %-22.10e\n", "BigFloat", e2_big)
end
println()

if Eb !== nothing
    println("Per-component relative error vs BigFloat-256:")
    @printf("%-6s   %-14s %-14s\n", "comp", "|F64-Big|/|Big|", "|D64-Big|/|Big|")
    for (name, vf, vd, vb) in (("E_r", ErF, ErD, Eb[1]),
                               ("E_θ", EθF, EθD, Eb[2]),
                               ("E_φ", EφF, EφD, Eb[3]))
        eF = relerr_component(vf, vb)
        eD = relerr_component(vd, vb)
        @printf("%-6s   %-14.4g %-14.4g\n", name,
                Float64(eF), Float64(eD))
    end
    println()

    # Verdict.
    e2_rel_F = abs(e2_f64 - e2_big) / max(e2_big, eps())
    e2_rel_D = abs(e2_d64 - e2_big) / max(e2_big, eps())
    @printf("|E|² rel err: F64 %.4g, D64 %.4g\n", e2_rel_F, e2_rel_D)

    println()
    println("Verdict")
    println("-------")
    poisson_threshold = 10.0  # |E|² within ~order unity of BigFloat answer
    f64_ok = e2_rel_F ≤ 1e-3
    d64_ok = e2_rel_D ≤ 1e-3
    if f64_ok && d64_ok
        println("Both F64 and D64 agree with BigFloat-256: not a precision artifact.")
    elseif !f64_ok && d64_ok
        println("F64 disagrees, D64 matches BigFloat: bumping default precision based on x will fix this.")
    elseif !f64_ok && !d64_ok
        # Either both wrong AND BigFloat right → catastrophic-cancellation
        # squashes both finite precisions; or all three give similar wrong
        # answer → algorithmic bug.
        all_close = abs(e2_f64 - e2_d64) / max(e2_f64, eps()) < 1e-3 &&
                    abs(e2_f64 - e2_big) / max(e2_big, eps()) < 1e-3
        if all_close
            println("F64, D64, AND BigFloat all give the same answer:")
            println("  → NOT a precision artifact. Likely formulation/algorithmic bug.")
        else
            println("F64 and D64 both wrong; BigFloat differs:")
            println("  → confirmed precision artifact. Need either BigFloat internally")
            println("    for high-x near-field at μ=1, or a reformulation that avoids")
            println("    the |a_n|·n² cancellation against the incident wave.")
        end
    end
else
    println("Cannot render verdict without BigFloat reference.")
    println("F64 vs D64:")
    @printf("  rel diff in |E|²: %.4g\n",
            abs(e2_f64 - e2_d64) / max(e2_f64, eps()))
    if abs(e2_f64 - e2_d64) / max(e2_f64, eps()) < 1e-3
        println("  → F64 and D64 agree, so either both right or both wrong by the same artifact.")
    else
        println("  → F64 and D64 disagree, suggesting precision is the issue.")
    end
end

println()
println("Done.")
