include("../src/Mie.jl")
using .Mie
using Test

# ---------------------------------------------------------------------------
# RiccatiBessel — closed forms, normalization, Wronskian
# ---------------------------------------------------------------------------

@testset "RiccatiBessel" begin

    @testset "closed-form ψ_n, χ_n (n = 0, 1, 2)" begin
        for x in (0.5, 1.0, 5.0, 100.0, 1000.0)
            rb = riccati_bessel(x, 2)
            @test isapprox(rb.psi[1], sin(x);                            rtol = 1e-13, atol = 1e-15)
            @test isapprox(rb.psi[2], sin(x)/x - cos(x);                 rtol = 1e-12, atol = 1e-14)
            @test isapprox(rb.psi[3], (3/x^2 - 1)*sin(x) - 3*cos(x)/x;   rtol = 1e-11, atol = 1e-13)
            @test isapprox(rb.chi[1], cos(x);                            rtol = 1e-13, atol = 1e-15)
            @test isapprox(rb.chi[2], cos(x)/x + sin(x);                 rtol = 1e-12, atol = 1e-14)
            @test isapprox(rb.chi[3], (3/x^2 - 1)*cos(x) + 3*sin(x)/x;   rtol = 1e-11, atol = 1e-13)
        end
    end

    @testset "ψ_0 ≈ sin(x) (normalized seed, ≤ 1 ULP)" begin
        for x in (0.1, 1.0, 5.0, 100.0, 10000.0)
            rb = riccati_bessel(x, 5)
            # scale = sin(x)/psi_unnorm[1] then ·psi_unnorm[1] re-rounds, so
            # ψ_0 may differ by at most one ULP from sin(x).
            @test abs(rb.psi[1] - sin(x)) ≤ eps(sin(x))
        end
    end

    @testset "derivatives via identity" begin
        # ψ_n'(x) = ψ_{n-1}(x) − (n/x) ψ_n(x); same for χ.
        for x in (1.0, 10.0, 100.0)
            N = 30
            rb = riccati_bessel(x, N)
            @test rb.psi_prime[1] === cos(x)
            @test rb.chi_prime[1] === -sin(x)
            for n in 1:N
                @test rb.psi_prime[n+1] ≈ rb.psi[n] - n/x * rb.psi[n+1]
                @test rb.chi_prime[n+1] ≈ rb.chi[n] - n/x * rb.chi[n+1]
            end
        end
    end

    @testset "Wronskian to full Wiscombe N_max" begin
        # Identity: ψ_n χ_n' − ψ_n' χ_n = −1 exactly. With ψ via downward and
        # χ via forward, this holds to near-machine-precision at every order.
        for (x, tol) in [(1.0, 1e-14), (10.0, 1e-14), (100.0, 1e-13),
                         (1000.0, 1e-12), (10000.0, 1e-10)]
            N = Mie.wiscombe_nmax(x)
            rb = riccati_bessel(x, N)
            max_err = 0.0
            for n in 0:N
                W = rb.psi[n+1] * rb.chi_prime[n+1] -
                    rb.psi_prime[n+1] * rb.chi[n+1]
                max_err = max(max_err, abs(W + 1))
            end
            @test max_err < tol
        end
    end

    @testset "ψ recurrence relation holds (consistency)" begin
        # ψ_{n+1} = (2n+1)/x · ψ_n − ψ_{n−1}.  Verifying this on the *output*
        # checks that downward → renormalized ψ also satisfies the recurrence.
        for x in (0.5, 5.0, 100.0, 1000.0)
            N = max(10, Mie.wiscombe_nmax(x))
            rb = riccati_bessel(x, N)
            for n in 1:(N-1)
                lhs = rb.psi[n+2]
                rhs = (2n+1)/x * rb.psi[n+1] - rb.psi[n]
                @test isapprox(lhs, rhs; rtol=1e-10, atol=1e-12)
            end
        end
    end

end

# ---------------------------------------------------------------------------
# log_derivative — Lentz seed + downward recurrence
# ---------------------------------------------------------------------------

@testset "log_derivative" begin

    @testset "matches ψ'/ψ for real y" begin
        for y in (5.0, 50.0, 200.0)
            N = max(20, ceil(Int, y) + 5)
            D = log_derivative(complex(y, 0.0), N)
            rb = riccati_bessel(y, N)
            for n in 1:N
                ratio = rb.psi_prime[n+1] / rb.psi[n+1]
                @test isapprox(real(D[n]), ratio; rtol = 1e-11, atol = 1e-13)
                @test abs(imag(D[n])) < 1e-12
            end
        end
    end

    @testset "downward-recurrence relation D_{n-1} = n/y − 1/(D_n + n/y)" begin
        for y in (complex(5.0, 0.0), complex(50.0, 0.0),
                  complex(2.2, 50.0), complex(13300.0, 0.1),
                  complex(20.0, -10.0), complex(1.33e6, 0.0))
            N = max(10, ceil(Int, abs(y)) + 5)
            D = log_derivative(y, N)
            # Sample ~200 indices (every n for small N, strided for large) to keep CI fast.
            stride = max(1, fld(N, 200))
            for n in 2:stride:N
                pred = n/y - 1/(D[n] + n/y)
                @test isapprox(D[n-1], pred; rtol = 1e-12, atol = 1e-14)
            end
        end
    end

    @testset "log_derivative seed convergence (large |y|)" begin
        # Calling with N=1 (only D_1) at large |y|: Lentz must converge to the
        # value reproducible at any larger N.
        for y in (complex(50.0, 0.0), complex(2.2, 50.0), complex(13300.0, 0.1))
            D_short = log_derivative(y, 1)
            D_long  = log_derivative(y, 200)
            @test isapprox(D_short[1], D_long[1]; rtol = 1e-13, atol = 1e-15)
        end
    end

    @testset "argument errors" begin
        @test_throws ArgumentError log_derivative(1.0 + 0im, 0)
        @test_throws ArgumentError riccati_bessel(1.0, -1)
    end

end

# ---------------------------------------------------------------------------
# Mie — analytic limits, energy conservation, benchmarks
# ---------------------------------------------------------------------------

@testset "Mie efficiencies" begin

    @testset "Rayleigh limit (multiple cases)" begin
        for (x, m) in [(0.001, complex(1.5,  0.0)),
                       (0.005, complex(1.33, 0.0)),
                       (0.01,  complex(1.5,  0.0)),
                       (0.01,  complex(1.5,  0.01))]   # weakly absorbing
            ray = (m^2 - 1) / (m^2 + 2)
            a1_ref   = -(2im/3) * x^3 * ray
            Qsca_ref = (8/3)    * x^4 * abs2(ray)
            c = mie_coefficients(x, m, 5)
            @test isapprox(c.a[1], a1_ref; rtol = 1e-3)
            eff = mie_efficiencies(x, m)
            @test isapprox(eff.Q_sca, Qsca_ref; rtol = 1e-3)
        end
    end

    @testset "Q_ext = Q_sca for non-absorbing across (x, m)" begin
        for x in (0.5, 1.0, 10.0, 100.0, 1000.0)
            for m in (complex(1.33, 0.0), complex(1.5, 0.0), complex(0.75, 0.0))
                eff = mie_efficiencies(x, m)
                @test abs(eff.Q_abs) / max(eff.Q_ext, 1e-30) < 1e-10
            end
        end
    end

    @testset "Q_abs = Q_ext − Q_sca exactly" begin
        eff = mie_efficiencies(10.0, complex(1.5, 0.1))
        @test eff.Q_abs == eff.Q_ext - eff.Q_sca
    end

    @testset "Wiscombe x=10 m=1.5" begin
        eff = mie_efficiencies(10.0, complex(1.5, 0.0))
        # Standard benchmark: Q_ext ≈ 2.8820
        @test isapprox(eff.Q_ext, 2.8820; rtol = 1e-4)
    end

    @testset "extinction paradox at large x" begin
        for x in (1e3, 1e4, 1e5)
            eff = mie_efficiencies(x, complex(1.33, 0.0))
            @test abs(eff.Q_ext - 2) < 0.05
        end
    end

    @testset "extreme x = 1e6 (perf + correctness)" begin
        t = @elapsed eff = mie_efficiencies(1e6, complex(1.33, 0.0))
        @test abs(eff.Q_ext - 2) < 0.01
        @info "x=1e6 Mie efficiency" elapsed_seconds=t Q_ext=eff.Q_ext N=eff.nmax
    end

    # Skip-by-default ultra-large stress (gated on env: MIE_STRESS=1).
    # x=1e7 needs ~760 MB; x=1e8 needs ~8 GB. Run manually when probing scaling.
    if get(ENV, "MIE_STRESS", "") == "1"
        @testset "ultra-large x stress (env MIE_STRESS=1)" begin
            for x in (1e7, 1e8)
                t = @elapsed eff = mie_efficiencies(x, complex(1.5, 0.0))
                @test abs(eff.Q_ext - 2) < 0.001
                @test abs(eff.Q_abs) / eff.Q_ext < 1e-10   # exact non-absorbing
                @info "stress" x=x elapsed_seconds=t Q_ext=eff.Q_ext N=eff.nmax
            end
        end
    end

end

# ---------------------------------------------------------------------------
# miepython reference suite (cross-check vs miepython documentation)
# ---------------------------------------------------------------------------

include("miepython_reference_cases.jl")
using .MiepythonReferenceCases: EFFICIENCY_CASES, AN_BN_CASES, PHASE_FUNCTION_CASES

# miepython uses m = n − ik; Bohren-Huffman (our code) uses m = n + ik.
to_bh(m) = conj(m)

# g and Q_back from precomputed (a, b). Used for both general and PEC paths.
function _g_qback_from_ab(x::Real, a::Vector{ComplexF64}, b::Vector{ComplexF64})
    N = length(a)
    s_sca = 0.0
    for n in 1:N
        s_sca += (2n+1) * (abs2(a[n]) + abs2(b[n]))
    end
    Q_sca = 2/x^2 * s_sca
    s_g = 0.0
    for n in 1:(N-1)
        s_g += (n*(n+2)/(n+1)) * real(a[n]*conj(a[n+1]) + b[n]*conj(b[n+1]))
    end
    for n in 1:N
        s_g += ((2n+1)/(n*(n+1))) * real(a[n]*conj(b[n]))
    end
    g = (4/x^2) * s_g / Q_sca
    s_back = zero(ComplexF64)
    for n in 1:N
        s_back += (2n+1) * (-1)^n * (a[n] - b[n])
    end
    Q_back = abs2(s_back) / x^2
    return (g = g, Q_back = Q_back, Q_sca = Q_sca)
end

function _g_qback(x::Real, m::Number)
    c = mie_coefficients(x, m)   # use library default (precision-aware N)
    return _g_qback_from_ab(x, c.a, c.b)
end

function _g_qback_pec(x::Real)
    c = mie_pec_coefficients(x)
    return _g_qback_from_ab(x, c.a, c.b)
end

# miepython uses m=0 and m ~ 1e-10 ± 1e10 im as a PEC sentinel.
_is_pec(m) = (abs(real(m)) < 1e-8 && abs(imag(m)) < 1e-8) || abs(imag(m)) > 1e8

@testset "miepython reference suite" begin

@testset "miepython efficiencies" begin
    for case in EFFICIENCY_CASES
        x = case.x
        if _is_pec(case.m)
            eff    = mie_pec_efficiencies(x)
            extras = _g_qback_pec(x)
        else
            m_bh   = to_bh(case.m)
            eff    = mie_efficiencies(x, m_bh)
            extras = _g_qback(x, m_bh)
        end

        default_tol = hasproperty(case, :delta) ? case.delta : 1e-5

        if hasproperty(case, :Q_ext)
            tol = hasproperty(case, :Q_ext_delta) ? case.Q_ext_delta : default_tol
            @test isapprox(eff.Q_ext, case.Q_ext; atol = tol, rtol = tol)
        end
        if hasproperty(case, :Q_sca)
            tol = hasproperty(case, :Q_sca_delta) ? case.Q_sca_delta : default_tol
            @test isapprox(eff.Q_sca, case.Q_sca; atol = tol, rtol = tol)
        end
        if hasproperty(case, :Q_back)
            tol = hasproperty(case, :Q_back_delta) ? case.Q_back_delta : default_tol
            @test isapprox(extras.Q_back, case.Q_back; atol = tol, rtol = tol)
        end
        if hasproperty(case, :g)
            tol = hasproperty(case, :g_delta) ? case.g_delta : default_tol
            @test isapprox(extras.g, case.g; atol = tol, rtol = tol)
        end
    end
end

@testset "miepython an/bn coefficients" begin
    for case in AN_BN_CASES
        m_bh = to_bh(case.m)
        N = max(case.index, Mie.wiscombe_nmax(case.x))
        c = mie_coefficients(case.x, m_bh, N)
        @test isapprox(c.a[case.index], case.a; atol = case.a_delta, rtol = case.a_delta)
        @test isapprox(c.b[case.index], case.b; atol = case.b_delta, rtol = case.b_delta)
    end
end

@testset "miepython phase function" begin
    # miepython's amplitude functions are normalized so ∫(|S1|²+|S2|²)/2 dΩ = 1.
    # Multiplying by sqrt(π·x²·Q_ext) recovers the BH-conventional far-field
    # amplitude (in magnitude). The m sign flip (BH = conj(m_miepython)) makes
    # the BH amplitudes the complex conjugate of the miepython values.
    #
    # PHASE_FUNCTION_CASES encodes the page's two normalizations:
    # - test_12 stores ref already × sqrt(π·x²·Q_ext)  → BH form = conj(ref)
    # - test_13 stores raw miepython amplitudes        → BH form = sqrt(π·x²·Q_ext)·conj(ref)
    for case in PHASE_FUNCTION_CASES
        m_bh = to_bh(case.m)
        x = case.x
        amps = mie_amplitudes(x, m_bh, case.mu)
        scale = if occursin("test_12", String(case.section))
            1.0
        else
            sqrt(π * x^2 * mie_efficiencies(x, m_bh).Q_ext)
        end
        for i in eachindex(case.mu)
            @test isapprox(amps.S1[i], scale * conj(case.S1[i]); atol = case.delta, rtol = case.delta)
            @test isapprox(amps.S2[i], scale * conj(case.S2[i]); atol = case.delta, rtol = case.delta)
        end
    end
end

end  # outer "miepython reference suite"

# ---------------------------------------------------------------------------
# Internal consistency between mie_efficiencies and the helper used in tests
# ---------------------------------------------------------------------------

@testset "Mie amplitudes — symmetries and consistency" begin

    @testset "forward S1(1) = S2(1)" begin
        for x in (0.5, 5.0, 100.0)
            for m in (complex(1.5, 0.0), complex(1.5, 0.5), complex(0.75, 0.0))
                S1, S2 = mie_amplitudes(x, m, 1.0)
                @test isapprox(S1, S2; rtol = 1e-12, atol = 1e-14)
            end
        end
    end

    @testset "backscatter S1(-1) = -S2(-1)" begin
        for x in (0.5, 5.0, 100.0)
            for m in (complex(1.5, 0.0), complex(1.5, 0.5), complex(0.75, 0.0))
                S1, S2 = mie_amplitudes(x, m, -1.0)
                @test isapprox(S1, -S2; rtol = 1e-11, atol = 1e-13)
            end
        end
    end

    @testset "Q_back = 4 |S1(-1)|² / x²" begin
        for (x, m) in [(0.5, complex(1.5, 0.0)),
                       (10.0, complex(1.33, 0.01)),
                       (100.0, complex(1.5, 0.0))]
            S1, _ = mie_amplitudes(x, m, -1.0)
            Q_back_from_S = 4 * abs2(S1) / x^2
            Q_back_ref = _g_qback(x, m).Q_back
            @test isapprox(Q_back_from_S, Q_back_ref; rtol = 1e-12, atol = 1e-14)
        end
    end

    @testset "Q_ext from forward scattering theorem" begin
        # Q_ext = (4/x²) Re[S(0°)]   (Bohren-Huffman 4.76).
        for (x, m) in [(0.5, complex(1.5, 0.0)),
                       (10.0, complex(1.33, 0.01)),
                       (100.0, complex(1.5, 0.0))]
            S1, _ = mie_amplitudes(x, m, 1.0)
            Q_ext_from_S = (4 / x^2) * real(S1)
            Q_ext_ref = mie_efficiencies(x, m).Q_ext
            @test isapprox(Q_ext_from_S, Q_ext_ref; rtol = 1e-12, atol = 1e-14)
        end
    end

    @testset "vector mie_amplitudes matches scalar" begin
        x = 5.0; m = complex(1.5, 0.1)
        mus = [-1.0, -0.5, 0.0, 0.5, 1.0]
        amps = mie_amplitudes(x, m, mus)
        for (i, μ) in enumerate(mus)
            s1, s2 = mie_amplitudes(x, m, μ)
            @test amps.S1[i] === s1
            @test amps.S2[i] === s2
        end
    end

end

@testset "external library cross-check (miepython + PyMieScatt)" begin
    # Auto-generated reference data via scripts/gen_external_references.py.
    # miepython 3.x uses modern numerics — we agree with it to ~1e-9.
    # PyMieScatt uses simpler recurrences — drifts to ~1e-7 for x ≳ 50, so we
    # accept a looser tolerance against it. The tight test catches real bugs;
    # the loose one is a sanity check that we're in the same ballpark.
    include("external_references.jl")
    using .ExternalReferences: CASES, MU

    # Per-library tolerances chosen so genuine bugs fail but each library's
    # own precision floor doesn't trip. The tight comparison lives in the
    # miepython_reference_cases.jl suite — this is broad coverage. Q_back is
    # excluded here because (a) PyMieScatt's drift on it reaches 0.3% at
    # x=100 and (b) the original miepython suite already covers it tightly.
    MIEP_RTOL, MIEP_ATOL = 1e-5, 1e-9
    PMS_RTOL,  PMS_ATOL  = 1e-4, 1e-7

    for case in CASES
        x, m = case.x, case.m
        eff = mie_efficiencies(x, m)
        extras = _g_qback(x, m)

        for (name, lib, rtol, atol) in (("miepython",  case.miep, MIEP_RTOL, MIEP_ATOL),
                                        ("PyMieScatt", case.pms,  PMS_RTOL,  PMS_ATOL))
            @testset "$(name) x=$x m=$m" begin
                @test isapprox(eff.Q_ext, lib.Q_ext; rtol = rtol, atol = atol)
                @test isapprox(eff.Q_sca, lib.Q_sca; rtol = rtol, atol = atol)
                @test isapprox(extras.g,  lib.g;     rtol = rtol, atol = atol)
            end
        end

        if hasproperty(case, :miep_S1)
            amps = mie_amplitudes(x, m, MU)
            for (i, μ) in enumerate(MU)
                @testset "S1/S2 x=$x m=$m μ=$μ" begin
                    @test isapprox(amps.S1[i], case.miep_S1[i]; rtol = MIEP_RTOL, atol = MIEP_ATOL)
                    @test isapprox(amps.S2[i], case.miep_S2[i]; rtol = MIEP_RTOL, atol = MIEP_ATOL)
                    @test isapprox(amps.S1[i], case.pms_S1[i];  rtol = PMS_RTOL,  atol = PMS_ATOL)
                    @test isapprox(amps.S2[i], case.pms_S2[i];  rtol = PMS_RTOL,  atol = PMS_ATOL)
                end
            end
        end
    end
end

@testset "internal consistency: Q_sca via efficiencies vs helper sum" begin
    for (x, m) in [(0.5, complex(1.5, 0)), (10.0, complex(1.33, -0.01)),
                   (100.0, complex(1.5, 0)), (1000.0, complex(1.33, 0))]
        eff = mie_efficiencies(x, m)
        ref = _g_qback(x, m).Q_sca
        @test isapprox(eff.Q_sca, ref; rtol = 1e-13, atol = 1e-15)
    end
end

# ---------------------------------------------------------------------------
# Extended-precision dispatch: Double64 (DoubleFloats.jl) and BigFloat.
# Confirms the generic numeric pipeline accepts higher-precision inputs and
# that results converge well below the Float64 roundoff floor.
# ---------------------------------------------------------------------------

using DoubleFloats: Double64

@testset "extended-precision dispatch" begin
    @testset "type flow: Double64" begin
        x = Double64(10); m = Double64("1.33") + 0im
        eff = mie_efficiencies(x, m)
        @test eff.Q_ext isa Double64
        @test eff.Q_sca isa Double64
        c = mie_coefficients(x, m)
        @test eltype(c.a) === Complex{Double64}
        S1, S2 = mie_amplitudes(x, m, Double64("0.5"))
        @test S1 isa Complex{Double64}
        @test S2 isa Complex{Double64}
    end

    @testset "type flow: BigFloat" begin
        setprecision(BigFloat, 256) do
            x = big(10.0); m = parse(BigFloat, "1.33") + 0im
            eff = mie_efficiencies(x, m)
            @test eff.Q_ext isa BigFloat
            c = mie_coefficients(x, m)
            @test eltype(c.a) === Complex{BigFloat}
            S1, _ = mie_amplitudes(x, m, big(0.5))
            @test S1 isa Complex{BigFloat}
        end
    end

    @testset "Double64 beats Float64 by ~16 orders vs BigFloat oracle" begin
        # Float64 typically O(eps · x²); Double64 should be O(eps_DD · x²).
        # We require Double64 at least 1e10 better than Float64 at the same case.
        setprecision(BigFloat, 256) do
            for (x, m) in [(100.0,    1.33 + 0.01im),
                           (1_000.0,  1.33 + 0.0im),
                           (10_000.0, 1.33 + 0.0im)]
                qf = mie_efficiencies(x, m).Q_ext
                qd = mie_efficiencies(Double64(x),
                                       Complex{Double64}(Double64(real(m)), Double64(imag(m)))).Q_ext
                qb = mie_efficiencies(big(x), Complex{BigFloat}(m)).Q_ext
                relF = Float64(abs(big(qf) - qb) / abs(qb))
                relD = Float64(abs(big(qd) - qb) / abs(qb))
                @test relD < relF * 1e-10
                @test relD < 1e-26    # well above Double64 eps (~5e-32) for safety
            end
        end
    end
end

@testset "Optical Theorem" begin
    for (r, m) in [(100.0,    1.33 + 0.0im),
                    (100.0,    1.33 + 0.01im),
                    (100.0,    1.33 + 0.1im)
                    (1_000.0,  1.33 + 0.0im),
                    (1_000.0,  1.33 + 0.01im),
                    (1_000.0,  1.33 + 0.1im),
                    (10_000.0, 1.33 + 0.0im),
                    (10_000.0, 1.33 + 0.01im),
                    (10_000.0, 1.33 + 0.1im)]
            k = 1.0
            x = k*r
            A = mie_amplitudes(x, m, 1.0; _default_nmax(x, m))
            im_amplitude = imag(A)
            sigma =  π*(r^2) #cross-section
            pred_amplitude = sigma*k/(4*pi)
            @test isapprox(A, , rtol = 1e-12, atol = 1e-14)
    end
end
include("near_field_tests.jl")
