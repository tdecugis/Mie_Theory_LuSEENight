#
# Physics-sanity tests for the Mie infrastructure.
#
# 1. Far-field limit recovery from near-field
# 2. Optical theorem (extinction): Q_ext = (4/x^2) Re[S(0)]
# 3. Wronskian residual at deep-shadow geometry
# 4. Symmetry under phi -> phi + pi
# 5. Q_ext sanity at Moon-100kHz
#
# All in BigFloat-256 unless noted.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf, @sprintf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

# Recreate _default_nf_nmax (not exported)
_realtype(x::Real, m::Number) = float(promote_type(typeof(x), real(typeof(m))))
_default_nf_nmax(x::Real, m::Number) =
    max(wiscombe_nmax(x), near_field_nmax(x, _realtype(x, m)))

println("="^72)
println("Mie physics sanity tests")
println("="^72)

# ---------------------------------------------------------------------------
# Test 1: Far-field limit recovery from near-field
# ---------------------------------------------------------------------------
println()
println("Test 1 - Far-field limit recovery from near-field")
println("-"^72)

setprecision(BigFloat, 256) do
    x = BigFloat(5)
    m = Complex{BigFloat}(BigFloat("1.5"), BigFloat("0.01"))
    μ = BigFloat("0.7")
    φ = BigFloat("0.3")

    # Far-field amplitudes
    S1, S2 = mie_amplitudes(x, m, μ)
    target = abs2(S1) * sin(φ)^2 + abs2(S2) * cos(φ)^2
    println("  Far-field target |S1|^2 sin^2 phi + |S2|^2 cos^2 phi = ",
            Float64(target))

    krs_over_x = [BigFloat(2), BigFloat(5), BigFloat(10),
                  BigFloat(50), BigFloat(100), BigFloat(1000)]

    sinθ = sqrt(1 - μ^2)
    cosθ = μ
    cosφ = cos(φ)
    sinφ = sin(φ)

    println()
    @printf("  %12s  %14s  %14s  %12s\n",
            "kr/x", "(kr)^2|E_sca|^2", "target", "ratio")

    for ratio_x in krs_over_x
        kr = ratio_x * x
        Er, Eθ, Eφ = mie_near_field(x, m, kr, μ, φ)

        # Subtract analytic incident field
        phase_inc = exp(Complex{BigFloat}(0, kr * μ))
        Er_inc = sinθ * cosφ * phase_inc
        Eθ_inc = cosθ * cosφ * phase_inc
        Eφ_inc = -sinφ        * phase_inc

        Er_s = Er - Er_inc
        Eθ_s = Eθ - Eθ_inc
        Eφ_s = Eφ - Eφ_inc

        E_sca2 = abs2(Er_s) + abs2(Eθ_s) + abs2(Eφ_s)
        scaled = kr^2 * E_sca2
        rel = scaled / target

        @printf("  %12.1f  %14.6e  %14.6e  %12.6f\n",
                Float64(ratio_x), Float64(scaled),
                Float64(target), Float64(rel))
    end
end

# ---------------------------------------------------------------------------
# Test 2: Optical theorem
# ---------------------------------------------------------------------------
println()
println("Test 2 - Optical theorem")
println("-"^72)

setprecision(BigFloat, 256) do
    x = BigFloat(5)
    m = Complex{BigFloat}(BigFloat("1.5"), BigFloat("0.01"))

    eff = mie_efficiencies(x, m)
    Q_ext = eff.Q_ext

    S1_fwd, S2_fwd = mie_amplitudes(x, m, BigFloat(1))
    Q_ext_OT_S1 = (4 / x^2) * real(S1_fwd)
    Q_ext_OT_S2 = (4 / x^2) * real(S2_fwd)

    println("  Q_ext from mie_efficiencies = ", Float64(Q_ext))
    println("  Q_ext from optical thm (S1) = ", Float64(Q_ext_OT_S1))
    println("  Q_ext from optical thm (S2) = ", Float64(Q_ext_OT_S2))

    rel_err_S1 = abs(Q_ext - Q_ext_OT_S1) / abs(Q_ext)
    rel_err_S2 = abs(Q_ext - Q_ext_OT_S2) / abs(Q_ext)
    rel_S1S2   = abs(S1_fwd - S2_fwd) / abs(S1_fwd)

    @printf("  rel error |Q - (4/x^2)Re S1| / |Q| = %.3e\n",
            Float64(rel_err_S1))
    @printf("  rel error |Q - (4/x^2)Re S2| / |Q| = %.3e\n",
            Float64(rel_err_S2))
    @printf("  |S1(1) - S2(1)| / |S1(1)|         = %.3e\n",
            Float64(rel_S1S2))
end

# ---------------------------------------------------------------------------
# Test 3: Wronskian residual at the failing geometry
# ---------------------------------------------------------------------------
println()
println("Test 3 - Wronskian residual at Moon-100kHz")
println("-"^72)

# psi_n chi_n' - psi_n' chi_n = -1 with chi_n = -x y_n.
# Standard identity is psi_n y_n' - psi_n' y_n = 1/x. Here chi = -x y, so
# chi' = -y - x y' which gives psi_n*chi_n' - psi_n'*chi_n = -1.

function wronskian_residuals(rb, ns)
    psi  = rb.psi
    chi  = rb.chi
    psip = rb.psi_prime
    chip = rb.chi_prime
    [psi[n+1]*chip[n+1] - psip[n+1]*chi[n+1] + 1 for n in ns]
end

function run_test3(prec_bits)
    setprecision(BigFloat, prec_bits) do
        x = BigFloat(1158) * BigFloat(π)
        kr = BigFloat("1.0001") * x
        m = Complex{BigFloat}(BigFloat("2.2"), BigFloat("0.02"))

        N = _default_nf_nmax(x, m)
        N_w = wiscombe_nmax(x)

        println("  prec=", prec_bits,
                "  x=", Float64(x),
                "  kr=", Float64(kr),
                "  N=", N, "  N_wisc=", N_w)

        eps_T = eps(BigFloat)

        rb_x = riccati_bessel(x, N)
        rb_kr = riccati_bessel(kr, N)

        ns = [1, 100, 1000, 2000, N_w, N_w + 200, N]
        ns_x = filter(n -> n ≤ N, ns)

        res_x  = wronskian_residuals(rb_x,  ns_x)
        res_kr = wronskian_residuals(rb_kr, ns_x)

        @printf("    %8s  %14s  %14s  %12s  %12s\n",
                "n", "|W(x)+1|", "|W(kr)+1|", "ulp(x)", "ulp(kr)")
        for (i, n) in enumerate(ns_x)
            @printf("    %8d  %14.4e  %14.4e  %12.2f  %12.2f\n",
                    n,
                    Float64(abs(res_x[i])),
                    Float64(abs(res_kr[i])),
                    Float64(abs(res_x[i])  / eps_T),
                    Float64(abs(res_kr[i]) / eps_T))
        end
    end
end

run_test3(256)
println()
run_test3(512)

# ---------------------------------------------------------------------------
# Test 4: Symmetry phi -> phi + pi
# ---------------------------------------------------------------------------
println()
println("Test 4 - Symmetry phi -> phi + pi")
println("-"^72)

setprecision(BigFloat, 256) do
    x = BigFloat(50)
    m = Complex{BigFloat}(BigFloat("1.5"), BigFloat("0.01"))
    kr = BigFloat("1.05") * x
    μ = BigFloat("0.5")
    φ1 = BigFloat("0.4")
    φ2 = φ1 + BigFloat(π)

    Er1, Eθ1, Eφ1 = mie_near_field(x, m, kr, μ, φ1)
    Er2, Eθ2, Eφ2 = mie_near_field(x, m, kr, μ, φ2)

    # Expectation: each component flips sign under phi -> phi + pi.
    # Compare |E2 + E1| / |E1|
    rel_r = abs(Er2 + Er1) / abs(Er1)
    rel_θ = abs(Eθ2 + Eθ1) / abs(Eθ1)
    rel_φ = abs(Eφ2 + Eφ1) / abs(Eφ1)

    println("  |E_r1| = ", Float64(abs(Er1)),
            "  |E_r2| = ", Float64(abs(Er2)))
    println("  |E_θ1| = ", Float64(abs(Eθ1)),
            "  |E_θ2| = ", Float64(abs(Eθ2)))
    println("  |E_φ1| = ", Float64(abs(Eφ1)),
            "  |E_φ2| = ", Float64(abs(Eφ2)))
    @printf("  rel residual |E_r2 + E_r1|/|E_r1| = %.3e\n", Float64(rel_r))
    @printf("  rel residual |E_θ2 + E_θ1|/|E_θ1| = %.3e\n", Float64(rel_θ))
    @printf("  rel residual |E_φ2 + E_φ1|/|E_φ1| = %.3e\n", Float64(rel_φ))
end

# ---------------------------------------------------------------------------
# Test 5: Q_ext at Moon-100kHz
# ---------------------------------------------------------------------------
println()
println("Test 5 - Q_ext at Moon-100kHz")
println("-"^72)

setprecision(BigFloat, 256) do
    x = BigFloat(1158) * BigFloat(π)
    m = Complex{BigFloat}(BigFloat("2.2"), BigFloat("0.02"))

    eff = mie_efficiencies(x, m)
    println("  x = ", Float64(x))
    println("  Q_ext = ", Float64(eff.Q_ext))
    println("  Q_sca = ", Float64(eff.Q_sca))
    println("  Q_abs = ", Float64(eff.Q_abs))
    println("  N used = ", eff.nmax)
end

println()
println("="^72)
println("Done.")
println("="^72)
