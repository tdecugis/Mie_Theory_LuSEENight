#
# Diagnostic 5 — Per-term divergence: where does BF-256 vs BF-512 first
# disagree on the n-by-n contribution to E_theta at the Moon-100 kHz
# antipode?
#
# Setup (high-precision inputs computed at the requested precision, NOT
# cast from Float64):
#   R   = 1.737e6 m
#   λ   = 3000 m            (100 kHz)
#   k   = 2π/λ
#   x   = k R               (≈ 3637.96)
#   m   = 2.2 + 0.02 i
#   kr  = 1.0001 · x        (μ = 1 antipode, just outside the sphere)
#   μ   = 1, φ = 0          → sinθ = 0  ⇒ E_r channel vanishes
#                              (per-term magnitudes for Er are reported,
#                               but Eθ is the carrier of the bug)
#
# Reproduces |E|^2 ≈ 0.0028 at BF-256 and ≈ 505 at BF-512 (DEVELOPMENT.md).
#
# Records, for each n in 1..N_mie:
#   delta_E{r,θ,φ}(n) — the scattered contribution this term adds
#   E{r,θ,φ}^(n)      — running cumulative (incl. incident wave)
#
# Then locates:
#   (a) divergence point n*  : smallest n where rel-error of |δEθ| between
#                              BF-256 and BF-512 exceeds 1e-50
#   (b) cancellation onset   : smallest n where |Eθ^(n)| drops below |δEθ(n)|
#
# Dumps figures/per_term_divergence.csv with one row per n in 1..N_mie.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf, @sprintf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie
using .Mie: _default_nf_nmax, _default_nmax, _realtype, mie_coefficients
using .Mie.RiccatiBessel: riccati_bessel

# ---------------------------------------------------------------------------
# Inlined re-implementation of mie_near_field that records per-iteration
# deltas + cumulative sums. Mirrors src/Mie.jl:381-474 line-for-line, only
# adding the recording arrays. No source modification.
# ---------------------------------------------------------------------------
function mie_near_field_recorded(x::Real, m::Number, kr::Real, μ::Real, φ::Real;
                                 N::Integer = _default_nf_nmax(x, m))
    N ≥ 1 || throw(ArgumentError("N must be positive"))
    kr ≥ x || throw(DomainError(kr, "near-field requires kr ≥ x (outside sphere)"))

    T  = _realtype(x, m)
    Tc = Complex{T}
    xf = T(x)
    mc = Tc(m)
    krf = T(kr)
    μf  = T(μ)
    φf  = T(φ)

    # NOTE: original mie_near_field caps N at _default_nmax(xf, mc), which is
    # precision-dependent. For an apples-to-apples per-term comparison between
    # BF-256 and BF-512 we override that cap and use the caller's N directly.
    N_mie  = N
    coeffs = mie_coefficients(xf, mc, N_mie)
    a, b   = coeffs.a, coeffs.b

    rb = riccati_bessel(krf, N_mie)
    ψ  = rb.psi
    ψp = rb.psi_prime
    χ  = rb.chi
    χp = rb.chi_prime

    inv_kr = one(T) / krf
    cosφ = cos(φf)
    sinφ = sin(φf)
    sinθ = sqrt(max(zero(T), one(T) - μf*μf))

    # --- Analytic incident plane wave ---
    phase_inc = exp(Tc(0, krf * μf))
    Er = sinθ * cosφ * phase_inc
    Eθ = μf   * cosφ * phase_inc
    Eφ = -sinφ        * phase_inc

    # Recording buffers (all length N_mie).
    dEr     = Vector{Tc}(undef, N_mie)
    dEθ     = Vector{Tc}(undef, N_mie)
    dEφ     = Vector{Tc}(undef, N_mie)
    cumEr   = Vector{Tc}(undef, N_mie)
    cumEθ   = Vector{Tc}(undef, N_mie)
    cumEφ   = Vector{Tc}(undef, N_mie)

    π_nm1 = zero(T)
    π_n   = one(T)
    i_pow = Tc(0, 1)   # i^1

    @inbounds for n in 1:N_mie
        Tn = T(n)
        τ_n = Tn * μf * π_n - T(n + 1) * π_nm1

        En = i_pow * (T(2n + 1) / (Tn * T(n + 1)))

        ψn  = ψ[n + 1]
        ψpn = ψp[n + 1]
        χn  = χ[n + 1]
        χpn = χp[n + 1]
        ξn  = complex(ψn,  -χn)
        ξpn = complex(ψpn, -χpn)

        z3   = ξn  * inv_kr
        dz3  = ξpn * inv_kr

        nnp1 = Tn * T(n + 1)
        cosφ_πn = cosφ * π_n
        cosφ_τn = cosφ * τ_n
        sinφ_πn = sinφ * π_n
        sinφ_τn = sinφ * τ_n
        sinθ_πn = sinθ * π_n

        an = a[n]
        bn = b[n]
        δEr =  En * (Tc(0, 1) * an * nnp1 * cosφ * sinθ_πn * z3 * inv_kr)
        δEθ =  En * (Tc(0, 1) * an * cosφ_τn * dz3 - bn * cosφ_πn * z3)
        δEφ =  En * (-Tc(0, 1) * an * sinφ_πn * dz3 + bn * sinφ_τn * z3)

        Er += δEr
        Eθ += δEθ
        Eφ += δEφ

        dEr[n]   = δEr
        dEθ[n]   = δEθ
        dEφ[n]   = δEφ
        cumEr[n] = Er
        cumEθ[n] = Eθ
        cumEφ[n] = Eφ

        if n < N_mie
            π_np1 = (T(2n + 1) / Tn) * μf * π_n - (T(n + 1) / Tn) * π_nm1
            π_nm1 = π_n
            π_n   = π_np1
            i_pow *= Tc(0, 1)
        end
    end

    return (
        N_mie = N_mie,
        Er = Er, Eθ = Eθ, Eφ = Eφ,
        dEr = dEr, dEθ = dEθ, dEφ = dEφ,
        cumEr = cumEr, cumEθ = cumEθ, cumEφ = cumEφ,
    )
end

# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
const R_MOON = 1.737e6
const LAMBDA = 3000.0  # 100 kHz

"Build the BF inputs at the *current* BigFloat precision."
function inputs()
    R   = big(R_MOON)
    λ   = big(LAMBDA)
    k   = 2 * big(π) / λ
    x   = k * R
    m   = Complex{BigFloat}(big"2.2", big"0.02")
    kr  = big"1.0001" * x
    μ   = big(1.0)
    φ   = big(0.0)
    return (x = x, m = m, kr = kr, μ = μ, φ = φ)
end

println("="^78)
println("Diagnostic 5 — per-term divergence (Moon 100 kHz, μ=1, kr/x=1.0001)")
println("="^78)
println()

# First, probe each precision's natural N_mie so we can report it, then
# re-run forcing both to the LARGER cap so the per-term diff is apples-to-apples.
function probe_natural_N(prec::Int)
    setprecision(BigFloat, prec)
    inp = inputs()
    T = _realtype(inp.x, inp.m)
    return min(_default_nf_nmax(inp.x, inp.m), _default_nmax(T(inp.x), Complex{T}(inp.m)))
end
N256_nat = probe_natural_N(256)
N512_nat = probe_natural_N(512)
@printf "Natural N_mie: BF-256=%d, BF-512=%d\n" N256_nat N512_nat

# Force both runs to the same N so the recorded arrays have matching lengths
# and indices line up term-by-term. Use BF-512's larger cap.
# Use BF-256's natural cap so neither precision is pushed past where its own
# Mie-coefficient backward recurrence is stable. (BF-512 will simply produce
# very small a_n past n≈3968, which is fine; BF-256 at N>3968 was producing
# corrupted a_n at *all* n.)
N_force = min(N256_nat, N512_nat)
@printf "Forcing both runs to N=%d for term-by-term comparison.\n" N_force
@printf "(BF-256's natural cap; BF-512's natural cap is %d.)\n\n" N512_nat

function run_at_forced(prec::Int, N::Int)
    setprecision(BigFloat, prec)
    inp = inputs()
    @printf "BF-%d (N=%d): computing... " prec N
    t0 = time()
    rec = mie_near_field_recorded(inp.x, inp.m, inp.kr, inp.μ, inp.φ; N = N)
    dt = time() - t0
    I = abs2(rec.Er) + abs2(rec.Eθ) + abs2(rec.Eφ)
    @printf "done (%.2f s)   N_mie=%d   |E|^2 = %.6e\n" dt rec.N_mie Float64(I)
    return rec, I
end

rec256, I256 = run_at_forced(256, N_force)
rec512, I512 = run_at_forced(512, N_force)
@assert rec256.N_mie == rec512.N_mie "N_mie mismatch even after forcing — internal cap intervened."
N = rec256.N_mie

println()
@printf "BF-256 |E|^2 = %.6e   (target ≈ 0.0028)\n" Float64(I256)
@printf "BF-512 |E|^2 = %.6e   (target ≈ 505)\n"   Float64(I512)
println()

# ---------------------------------------------------------------------------
# Find divergence point: smallest n where |δEθ_512 - δEθ_256| / |δEθ_512| > 1e-50.
# Falls back to Eφ, then to a tighter threshold, if Eθ never crosses 1e-50.
# ---------------------------------------------------------------------------
function rel_diff(a::Complex, b::Complex)
    d = abs(b - a)
    s = max(abs(b), abs(a))
    return s == 0 ? zero(d) : d / s
end

function first_above(thresh::Real, dvec_a::Vector, dvec_b::Vector)
    for n in eachindex(dvec_a)
        if rel_diff(dvec_a[n], dvec_b[n]) > thresh
            return n
        end
    end
    return -1
end

# Compute relative-difference profile (Float64 view of BigFloat arithmetic).
relprof_Eθ = [Float64(rel_diff(rec256.dEθ[n], rec512.dEθ[n])) for n in 1:N]
relprof_Eφ = [Float64(rel_diff(rec256.dEφ[n], rec512.dEφ[n])) for n in 1:N]

n_star_Eθ_50  = first_above(1e-50, rec256.dEθ, rec512.dEθ)
n_star_Eθ_70  = first_above(1e-70, rec256.dEθ, rec512.dEθ)
n_star_Eφ_50  = first_above(1e-50, rec256.dEφ, rec512.dEφ)

println("Divergence point n* (BF-256 vs BF-512, rel error in δ-term):")
@printf "  channel=Eθ, threshold 1e-50 : n* = %s\n" (n_star_Eθ_50 < 0 ? "(never crosses)" : string(n_star_Eθ_50))
@printf "  channel=Eθ, threshold 1e-70 : n* = %s\n" (n_star_Eθ_70 < 0 ? "(never crosses)" : string(n_star_Eθ_70))
@printf "  channel=Eφ, threshold 1e-50 : n* = %s\n" (n_star_Eφ_50 < 0 ? "(never crosses)" : string(n_star_Eφ_50))

# Pick the channel/threshold that gave a sensible answer.
n_star = -1
chan_label = ""
if n_star_Eθ_50 > 0
    n_star = n_star_Eθ_50; chan_label = "Eθ@1e-50"
elseif n_star_Eθ_70 > 0
    n_star = n_star_Eθ_70; chan_label = "Eθ@1e-70"
elseif n_star_Eφ_50 > 0
    n_star = n_star_Eφ_50; chan_label = "Eφ@1e-50"
end
println()
@printf "→ using divergence point n* = %d (channel %s)\n" n_star chan_label
println()

# ---------------------------------------------------------------------------
# Cancellation regime: smallest n where |Eθ^(n)| < |δEθ(n)|
# (cumulative magnitude drops below the next term being added).
# ---------------------------------------------------------------------------
n_cancel = -1
for n in 1:N
    if abs(rec512.cumEθ[n]) < abs(rec512.dEθ[n])
        global n_cancel = n
        break
    end
end
println("Cancellation onset (|Eθ^(n)| < |δEθ(n)|):")
@printf "  BF-512 first n where cumulative drops below per-term : %s\n" (n_cancel < 0 ? "(never)" : string(n_cancel))

n_cancel_256 = -1
for n in 1:N
    if abs(rec256.cumEθ[n]) < abs(rec256.dEθ[n])
        global n_cancel_256 = n
        break
    end
end
@printf "  BF-256 (for comparison)                              : %s\n" (n_cancel_256 < 0 ? "(never)" : string(n_cancel_256))
println()

# ---------------------------------------------------------------------------
# Sample table at standard probe points + neighbourhood of n*.
# ---------------------------------------------------------------------------
W = wiscombe_nmax(Float64(inputs().x))      # ≈ 3700
samples = Int[]
for n in [1, 100, 1000, W, N]
    if 1 ≤ n ≤ N
        push!(samples, n)
    end
end
if n_star > 0
    for δ in (-5, -2, -1, 0, 1, 2, 5)
        n = n_star + δ
        if 1 ≤ n ≤ N
            push!(samples, n)
        end
    end
end
sort!(unique!(samples))

println("Per-term magnitudes and cumulative |Eθ^(n)| at sample n:")
println(repeat("-", 110))
@printf "%6s  %14s  %14s  %12s  %14s  %14s\n" "n" "|δEθ|_256" "|δEθ|_512" "rel_diff" "|Eθ_cum|_256" "|Eθ_cum|_512"
println(repeat("-", 110))
for n in samples
    @printf "%6d  %14.6e  %14.6e  %12.3e  %14.6e  %14.6e\n" n Float64(abs(rec256.dEθ[n])) Float64(abs(rec512.dEθ[n])) Float64(rel_diff(rec256.dEθ[n], rec512.dEθ[n])) Float64(abs(rec256.cumEθ[n])) Float64(abs(rec512.cumEθ[n]))
end
println(repeat("-", 110))
println()

# Also show full rel-diff profile in coarse buckets so a "gradual divergence"
# can be visualised even if there is no sharp n*.
println("Coarse rel-diff profile (max over each bucket):")
buckets = [(1, 100), (101, 500), (501, 1000), (1001, 2000), (2001, 3000),
           (3001, 3500), (3501, 3700), (3701, 3800), (3801, 3900), (3901, N)]
for (lo, hi) in buckets
    hi2 = min(hi, N)
    if lo > hi2; continue; end
    block = relprof_Eθ[lo:hi2]
    @printf "  n∈[%4d, %4d]  max rel_diff(δEθ) = %.3e\n" lo hi2 maximum(block)
end
println()

# ---------------------------------------------------------------------------
# CSV dump (full per-n).
# ---------------------------------------------------------------------------
csv_path = joinpath(@__DIR__, "..", "figures", "per_term_divergence.csv")
open(csv_path, "w") do io
    println(io, "n,abs_dEth_256,abs_dEth_512,rel_diff_dEth,abs_Eth_cum_256,abs_Eth_cum_512,abs_dEphi_256,abs_dEphi_512,rel_diff_dEphi,abs_Ephi_cum_256,abs_Ephi_cum_512")
    for n in 1:N
        row = string(
            n, ",",
            @sprintf("%.6e", Float64(abs(rec256.dEθ[n]))), ",",
            @sprintf("%.6e", Float64(abs(rec512.dEθ[n]))), ",",
            @sprintf("%.6e", Float64(rel_diff(rec256.dEθ[n], rec512.dEθ[n]))), ",",
            @sprintf("%.6e", Float64(abs(rec256.cumEθ[n]))), ",",
            @sprintf("%.6e", Float64(abs(rec512.cumEθ[n]))), ",",
            @sprintf("%.6e", Float64(abs(rec256.dEφ[n]))), ",",
            @sprintf("%.6e", Float64(abs(rec512.dEφ[n]))), ",",
            @sprintf("%.6e", Float64(rel_diff(rec256.dEφ[n], rec512.dEφ[n]))), ",",
            @sprintf("%.6e", Float64(abs(rec256.cumEφ[n]))), ",",
            @sprintf("%.6e", Float64(abs(rec512.cumEφ[n]))),
        )
        println(io, row)
    end
end
@printf "Wrote %s (rows: %d)\n" csv_path N
println()

println("="^78)
println("Summary:")
@printf "  BF-256 |E|^2          = %.6e\n" Float64(I256)
@printf "  BF-512 |E|^2          = %.6e\n" Float64(I512)
@printf "  N_mie                 = %d\n" N
@printf "  Wiscombe(x)           = %d\n" W
@printf "  divergence n*         = %s   (%s)\n" string(n_star) chan_label
@printf "  cancellation onset    = %s   (BF-512 |Eθ_cum| < |δEθ|)\n" string(n_cancel)
println("="^78)
