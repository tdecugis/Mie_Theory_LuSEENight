#
# Diagnostic 1 — Force-N experiment.
#
# Tests suspect #1: `mie_near_field` line 398 caps user-requested N at
# `_default_nmax(x, m)` (far-field truncation), silently dropping near-field
# coefficients. We compare three configs at x=3640, kr=1.0001*x, BF-256.
#
#   (a) Default call — N kwarg unset, line 398 caps at _default_nmax.
#   (b) N = _default_nmax(x, m) — same as (a), sanity check.
#   (c) N = _default_nf_nmax(x, m) BUT bypassing the cap by re-implementing
#       mie_near_field's body inline with N_mie = N (no min(...)).
#
# Reports |E|^2 = |E_r|^2 + |E_theta|^2 + |E_phi|^2 for each, plus N_mie.
#
# No source mutation: (c) is implemented here as a local copy of the
# mie_near_field body without the cap.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie
using .Mie: _default_nmax, _default_nf_nmax, _realtype
using .Mie.RiccatiBessel: riccati_bessel

# ---------------------------------------------------------------------------
# Local re-implementation of mie_near_field that does NOT cap N at the
# far-field truncation. Otherwise byte-identical to src/Mie.jl mie_near_field.
# ---------------------------------------------------------------------------
function mie_near_field_uncapped(x::Real, m::Number, kr::Real, μ::Real, φ::Real;
                                 N::Integer)
    N ≥ 1 || throw(ArgumentError("N must be positive"))
    kr ≥ x || throw(DomainError(kr, "near-field requires kr ≥ x"))

    T  = _realtype(x, m)
    Tc = Complex{T}
    xf = T(x)
    mc = Tc(m)
    krf = T(kr)
    μf  = T(μ)
    φf  = T(φ)

    N_mie  = N                        # <<< the change: no min() cap
    coeffs = Mie.mie_coefficients(xf, mc, N_mie)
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

    phase_inc = exp(Tc(0, krf * μf))
    Er = sinθ * cosφ * phase_inc
    Eθ = μf   * cosφ * phase_inc
    Eφ = -sinφ        * phase_inc

    π_nm1 = zero(T)
    π_n   = one(T)
    i_pow = Tc(0, 1)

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
        Er += En * (Tc(0, 1) * an * nnp1 * cosφ * sinθ_πn * z3 * inv_kr)
        Eθ += En * (Tc(0, 1) * an * cosφ_τn * dz3 - bn * cosφ_πn * z3)
        Eφ += En * (-Tc(0, 1) * an * sinφ_πn * dz3 + bn * sinφ_τn * z3)

        if n < N_mie
            π_np1 = (T(2n + 1) / Tn) * μf * π_n - (T(n + 1) / Tn) * π_nm1
            π_nm1 = π_n
            π_n   = π_np1
            i_pow *= Tc(0, 1)
        end
    end

    return (Er, Eθ, Eφ)
end

# ---------------------------------------------------------------------------
function run()
    setprecision(BigFloat, 256) do
        x  = big(3640.0)
        m  = Complex{BigFloat}(big"2.2", big"0.02")
        # kr/x = 1.0162: Moon antipode 28 km above back surface at 100 kHz —
        # actual failing point per DEVELOPMENT.md
        kr = big"1.0162" * x
        μ  = big(1.0)
        φ  = big(0.0)

        N_ff = _default_nmax(x, m)
        N_nf = _default_nf_nmax(x, m)

        println("="^78)
        println("Diagnostic 1 — Force-N experiment, BF-256")
        println("x  = ", Float64(x))
        println("kr = ", Float64(kr), "  (kr/x = ", Float64(kr/x), ")")
        println("|m| = 2.2 + 0.02im,  μ = 1, φ = 0")
        println("_default_nmax    (far-field cap) = ", N_ff)
        println("_default_nf_nmax (near-field)    = ", N_nf)
        println("Δ (terms dropped by cap)          = ", N_nf - N_ff)
        println("="^78)
        println()

        # ---- (a) Default call ---------------------------------------------
        println("(a) DEFAULT call: mie_near_field(x, m, kr, μ, φ) [no kwarg]")
        t0 = time()
        Er_a, Eθ_a, Eφ_a = mie_near_field(x, m, kr, μ, φ)
        dt_a = time() - t0
        # In the current code, default N kwarg = _default_nf_nmax, then capped
        # at _default_nmax → so effective N_mie = _default_nmax.
        Nmie_a = min(N_nf, N_ff)
        I_a = abs2(Er_a) + abs2(Eθ_a) + abs2(Eφ_a)
        @printf "  N_mie effective = %d   (%.2f s)\n" Nmie_a dt_a
        @printf "  |E|^2 (F64)     = %.6e\n" Float64(I_a)
        println("  |E|^2 (BF full) = ", I_a)
        println()

        # ---- (b) Explicit N = _default_nmax -------------------------------
        println("(b) EXPLICIT N = _default_nmax(x, m) = $N_ff")
        t0 = time()
        Er_b, Eθ_b, Eφ_b = mie_near_field(x, m, kr, μ, φ; N = N_ff)
        dt_b = time() - t0
        Nmie_b = min(N_ff, N_ff)
        I_b = abs2(Er_b) + abs2(Eθ_b) + abs2(Eφ_b)
        @printf "  N_mie effective = %d   (%.2f s)\n" Nmie_b dt_b
        @printf "  |E|^2 (F64)     = %.6e\n" Float64(I_b)
        println("  |E|^2 (BF full) = ", I_b)
        println()

        # ---- (c) Uncapped, N = _default_nf_nmax ---------------------------
        println("(c) UNCAPPED N = _default_nf_nmax(x, m) = $N_nf  (line 398 bypassed)")
        t0 = time()
        Er_c, Eθ_c, Eφ_c = mie_near_field_uncapped(x, m, kr, μ, φ; N = N_nf)
        dt_c = time() - t0
        Nmie_c = N_nf
        I_c = abs2(Er_c) + abs2(Eθ_c) + abs2(Eφ_c)
        @printf "  N_mie effective = %d   (%.2f s)\n" Nmie_c dt_c
        @printf "  |E|^2 (F64)     = %.6e\n" Float64(I_c)
        println("  |E|^2 (BF full) = ", I_c)
        println()

        println("="^78)
        println("Summary:")
        @printf "  (a) default        : N_mie=%5d   |E|^2 = %.6e\n" Nmie_a Float64(I_a)
        @printf "  (b) explicit N_ff  : N_mie=%5d   |E|^2 = %.6e\n" Nmie_b Float64(I_b)
        @printf "  (c) uncapped N_nf  : N_mie=%5d   |E|^2 = %.6e\n" Nmie_c Float64(I_c)
        println("="^78)
        if Float64(I_c) < Float64(I_a) / 10
            println("VERDICT: suspect #1 likely CONFIRMED — uncapped N gives much smaller |E|^2.")
        elseif Float64(I_c) ≈ Float64(I_a)
            println("VERDICT: suspect #1 REFUTED — uncapped N gives same |E|^2.")
        else
            println("VERDICT: ambiguous; uncapped result differs but not dramatically.")
        end
    end
end

run()
