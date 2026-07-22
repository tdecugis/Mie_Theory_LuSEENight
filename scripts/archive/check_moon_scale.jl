#
# Smoke test: mie_near_field at the Moon-at-10-MHz size parameter.
#
# Driving science target: Moon radius R = 1737 km, λ = 30 m at 10 MHz, so
#   x = 2π R / λ ≈ 3.638e5.
# Refractive index for lunar regolith at HF: real part ≈ 1.7–1.9 with a small
# imaginary part. We use m = 1.8 + 0.05im as a placeholder; user has not
# specified an exact value yet.
#
# Question: how many digits of agreement between Float64 and Double64 (and,
# where tractable, BigFloat) for `mie_near_field(x, m, kr, μ, φ)`? Where does
# the disagreement live (magnitude, phase, particular component)? Up to what
# kr/x is Float64 still trustworthy?
#
# Method: 3 × 3 grid in (kr/x, μ) at φ = 0. Single field call per (T, point);
# warmup once per type so the JIT compile cost is excluded from the timings.
#
# Forbidden to touch src/. Only this file is created.
#

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie
using DoubleFloats: Double64
using Printf: @printf, @sprintf

const X = 3.638e5
const M_REAL = 1.8
const M_IMAG = 0.05

const KR_OVER_X = (1.001, 1.5, 5.0)
const MU_VALS   = (-0.5, 0.0, 0.7)
const PHI       = 0.0

# Pick a small subset for BigFloat (cap at ~5 min wallclock per memory).
# At x ≈ 3.6e5 BigFloat-256 is expected to be ~130× slower than Float64; if a
# Float64 call costs ~30 ms, a BigFloat call would cost ~4 s — but the cubic
# Riccati-Bessel cost may dominate. We will *attempt* one BigFloat sample; if
# the warmup blows past 4 minutes we abort it.
const BIGFLOAT_SAMPLES = ((1.5, 0.0),)   # one mid-grid point
const BIG_BUDGET_S = 300.0               # 5-minute soft cap on BigFloat call

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

# Floor under floating-point relative error to avoid Inf when components agree
# exactly at the level of the working precision.
function reldiff(a::Complex, ref::Complex)
    denom = abs(ref)
    denom == 0 && return abs(a) == 0 ? 0.0 : Inf
    return Float64(abs(big(a) - big(ref)) / big(denom))
end

# How many decimals of agreement: -log10(rel). Returns a Float64.
agreed_digits(rel) = rel == 0 ? Inf : -log10(rel)

# Phase difference, wrapped to [-π, π].
function phasediff(a::Complex, ref::Complex)
    abs(a) == 0 && return 0.0
    abs(ref) == 0 && return 0.0
    Δ = Float64(angle(a) - angle(ref))
    while Δ > π;  Δ -= 2π; end
    while Δ ≤ -π; Δ += 2π; end
    return Δ
end

call_f64(x, m, kr, μ, φ) = mie_near_field(Float64(x), Complex{Float64}(m),
                                           Float64(kr), Float64(μ), Float64(φ))

call_d64(x, m, kr, μ, φ) = mie_near_field(Double64(x),
                                           Complex{Double64}(Double64(real(m)),
                                                              Double64(imag(m))),
                                           Double64(kr), Double64(μ), Double64(φ))

call_big(x, m, kr, μ, φ) = mie_near_field(big(x),
                                           Complex{BigFloat}(big(real(m)),
                                                              big(imag(m))),
                                           big(kr), big(μ), big(φ))

# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------

println("Moon-at-10-MHz smoke test")
println("=========================")
println("x = $X    m = $M_REAL + $(M_IMAG)im    φ = $PHI")
println()

# Default Mie truncation, just for visibility.
N_nf = Mie._default_nf_nmax(X, M_REAL + M_IMAG*im)
N_mc = Mie._default_nmax(X, M_REAL + M_IMAG*im)
println("Default near-field nmax: ", N_nf)
println("Default Mie-coeff nmax:  ", N_mc)
println()

# --- Warmup so JIT compile is not in the timings. ---
print("Warmup Float64...");  flush(stdout)
let t0 = time()
    call_f64(X, M_REAL + M_IMAG*im, X * 1.001, 0.0, 0.0)
    @printf(" %.2f s\n", time() - t0)
end

print("Warmup Double64..."); flush(stdout)
let t0 = time()
    call_d64(X, M_REAL + M_IMAG*im, X * 1.001, 0.0, 0.0)
    @printf(" %.2f s\n", time() - t0)
end
println()

# --- 3 × 3 grid: Float64 vs Double64. ---
println("Per-point Float64 / Double64 results")
println("------------------------------------")
@printf("%-10s %-7s %-12s %-12s %-12s %-12s %-12s %-12s\n",
        "kr/x", "μ",
        "|Er| F64", "|Er| D64",
        "rel(Er)", "rel(Eθ)", "rel(Eφ)", "Δarg(Er)")
println(repeat("-", 96))

# Aggregate over points.
all_rel = Vector{Tuple{Float64,Float64,Float64,Float64,Float64,Float64}}()
times_f64 = Float64[]
times_d64 = Float64[]

for ratio in KR_OVER_X, μ in MU_VALS
    kr = X * ratio
    mc = M_REAL + M_IMAG*im

    # Time Float64
    t0 = time()
    Ef = call_f64(X, mc, kr, μ, PHI)
    tf = time() - t0
    push!(times_f64, tf)

    # Time Double64
    t0 = time()
    Ed = call_d64(X, mc, kr, μ, PHI)
    td = time() - t0
    push!(times_d64, td)

    # Cast Double64 components to Complex{Float64} for printing magnitude;
    # keep BigFloat-promoted relerr from the helper.
    ErF, EθF, EφF = Ef
    ErD, EθD, EφD = Ed

    relEr = reldiff(ErF, ErD)
    relEθ = reldiff(EθF, EθD)
    relEφ = reldiff(EφF, EφD)
    dargEr = phasediff(ErF, ErD)
    dargEθ = phasediff(EθF, EθD)
    dargEφ = phasediff(EφF, EφD)

    push!(all_rel, (ratio, μ, relEr, relEθ, relEφ, max(abs(dargEr),
                                                       abs(dargEθ),
                                                       abs(dargEφ))))

    @printf("%-10.4g %-7.2f %-12.4g %-12.4g %-12.3g %-12.3g %-12.3g %-12.3g\n",
            ratio, μ,
            abs(ErF), Float64(abs(big(ErD))),
            relEr, relEθ, relEφ, dargEr)
end
println()

@printf("Per-point timings (median): F64 %.3f s, D64 %.3f s\n",
        sort(times_f64)[1 + length(times_f64)÷2],
        sort(times_d64)[1 + length(times_d64)÷2])
@printf("Total wall:                  F64 %.1f s, D64 %.1f s\n",
        sum(times_f64), sum(times_d64))
println()

# --- Digit-bucket summary across the grid. ---
println("Digit-of-agreement summary (-log10 of rel error per component):")
@printf("%-10s %-7s   %-8s %-8s %-8s\n", "kr/x", "μ", "Er", "Eθ", "Eφ")
for (ratio, μ, rEr, rEθ, rEφ, _) in all_rel
    @printf("%-10.4g %-7.2f   %-8.2f %-8.2f %-8.2f\n",
            ratio, μ, agreed_digits(rEr),
            agreed_digits(rEθ), agreed_digits(rEφ))
end
println()

# --- Bucket-by-precision report (6 / 9 / 12 / 15 decimals). ---
println("Float64-vs-Double64 component-level pass/fail:")
println("(✓ = relerr below threshold for ALL 3 components at that point)")
@printf("%-10s %-7s   %-8s %-8s %-8s %-8s\n", "kr/x", "μ",
        "≤1e-6", "≤1e-9", "≤1e-12", "≤1e-15")
for (ratio, μ, rEr, rEθ, rEφ, _) in all_rel
    worst = max(rEr, rEθ, rEφ)
    @printf("%-10.4g %-7.2f   %-8s %-8s %-8s %-8s\n",
            ratio, μ,
            worst ≤ 1e-6  ? "yes" : "no",
            worst ≤ 1e-9  ? "yes" : "no",
            worst ≤ 1e-12 ? "yes" : "no",
            worst ≤ 1e-15 ? "yes" : "no")
end
println()

# ----------------------------------------------------------------------------
# Optional BigFloat oracle for one point.
# ----------------------------------------------------------------------------
println("BigFloat (256-bit) oracle attempt")
println("---------------------------------")
setprecision(BigFloat, 256)

bf_done = false
for (ratio, μ) in BIGFLOAT_SAMPLES
    kr = X * ratio
    mc = M_REAL + M_IMAG*im
    @printf("Point (kr/x=%g, μ=%g, φ=%g): launching BigFloat-256...\n",
            ratio, μ, PHI)
    flush(stdout)

    # We can't pre-empt a long Julia call cleanly from inside the script; the
    # best we can do is *measure* the elapsed time and warn loudly if it
    # exceeded the budget. The user's wallclock will be the actual cap.
    t0 = time()
    local Eb
    try
        Eb = call_big(X, mc, kr, μ, PHI)
    catch err
        @printf("  BigFloat attempt failed: %s\n", err)
        continue
    end
    tb = time() - t0
    @printf("  BigFloat call: %.1f s\n", tb)
    if tb > BIG_BUDGET_S
        @printf("  WARNING: exceeded %.0f-s budget (%.1f s); reporting anyway.\n",
                BIG_BUDGET_S, tb)
    end

    # Compare F64 and D64 against BigFloat.
    Ef = call_f64(X, mc, kr, μ, PHI)
    Ed = call_d64(X, mc, kr, μ, PHI)
    @printf("%-12s %-12s %-12s %-12s\n", "comp", "rel(F64)", "rel(D64)",
            "|E (BigFloat)|")
    for (name, f, d, b) in (("Er", Ef[1], Ed[1], Eb[1]),
                            ("Eθ", Ef[2], Ed[2], Eb[2]),
                            ("Eφ", Ef[3], Ed[3], Eb[3]))
        @printf("%-12s %-12.3g %-12.3g %-12.6g\n",
                name, reldiff(f, b), reldiff(d, b),
                Float64(abs(b)))
    end
    bf_done = true
end
if !bf_done
    println("  (no BigFloat sample completed)")
end

println()
println("Done.")
