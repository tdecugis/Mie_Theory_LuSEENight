#
# Diagnostic 3 — Miller derivative comparison.
#
# Tests suspect #3: the derivative identity at line 82 of RiccatiBessel.jl
#       psi_prime[n+1] = psi[n] - n * inv_x * psi[n+1]
# is a difference of two large quantities for n >> kr; if their cancellation
# leaves only ~25 BF-256 digits, psi_prime loses relative accuracy even
# though psi itself is correct.
#
# We compute psi/psi_prime/chi/chi_prime at BF-256 and BF-512, downcast the
# 512 values to BF-256, and compute relative errors at sample n's spanning
# kr_int down to n=N_NF.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie
using .Mie: _default_nf_nmax
using .Mie.RiccatiBessel: riccati_bessel

function run()
    x_real = 3640.0
    m_real = 2.2 + 0.02im
    # kr/x = 1.0162: Moon antipode 28 km above back surface at 100 kHz —
    # actual failing point per DEVELOPMENT.md
    kr_real = 1.0162 * x_real

    # Determine N_NF and Wiscombe at BF-256 (these depend only on x and ε).
    N_NF, N_W = setprecision(BigFloat, 256) do
        x  = big(x_real)
        m  = Complex{BigFloat}(big"2.2", big"0.02")
        return _default_nf_nmax(x, m), wiscombe_nmax(x)
    end
    kr_int = floor(Int, kr_real)

    println("="^88)
    println("Diagnostic 3 — Miller / derivative-identity comparison")
    println("x = ", x_real, "   kr = ", kr_real, "   m = ", m_real)
    println("N_NF (BF-256) = ", N_NF, "   Wiscombe = ", N_W, "   kr_int = ", kr_int)
    println("="^88)

    # --- Compute BF-256 ----------------------------------------------------
    println()
    println("Computing riccati_bessel at BF-256 ...")
    rb_256 = setprecision(BigFloat, 256) do
        kr = big"1.0162" * big(x_real)
        t0 = time()
        rb = riccati_bessel(kr, N_NF)
        @printf "  done (%.2f s)\n" (time()-t0)
        rb
    end

    # --- Compute BF-512 (the slow one) -------------------------------------
    println("Computing riccati_bessel at BF-512 ...")
    rb_512 = setprecision(BigFloat, 512) do
        kr = big"1.0162" * big(x_real)
        t0 = time()
        rb = riccati_bessel(kr, N_NF)
        @printf "  done (%.2f s)\n" (time()-t0)
        rb
    end

    # Downcast 512 to 256 for comparison.
    cast_256(z) = setprecision(BigFloat, 256) do
        BigFloat(z)
    end

    function relerr(a256, a512_cast)
        d = abs(a256 - a512_cast)
        s = abs(a512_cast)
        s == 0 && return Float64(d)
        return Float64(d / s)
    end

    sample_ns = sort!(unique!(filter(n -> 1 ≤ n ≤ N_NF, [
        N_NF, N_NF - 10, N_NF - 50, N_NF - 100,
        N_W, kr_int, kr_int - 100, kr_int - 500
    ])))

    println()
    println(repeat("-", 110))
    @printf "%6s  %14s  %14s  %14s  %14s  %14s  %14s  %14s  %14s\n"  "n"  "|psi|"  "rel_err_psi"  "|psi'|"  "rel_err_psi'"  "|chi|"  "rel_err_chi"  "|chi'|"  "rel_err_chi'"
    println(repeat("-", 110))
    for n in sample_ns
        idx = n + 1   # storage index for order n
        psi_256 = rb_256.psi[idx]
        psi_512c = cast_256(rb_512.psi[idx])
        psip_256 = rb_256.psi_prime[idx]
        psip_512c = cast_256(rb_512.psi_prime[idx])
        chi_256 = rb_256.chi[idx]
        chi_512c = cast_256(rb_512.chi[idx])
        chip_256 = rb_256.chi_prime[idx]
        chip_512c = cast_256(rb_512.chi_prime[idx])

        @printf "%6d  %14.4e  %14.4e  %14.4e  %14.4e  %14.4e  %14.4e  %14.4e  %14.4e\n"  n  Float64(abs(psi_256))  relerr(psi_256, psi_512c)  Float64(abs(psip_256))  relerr(psip_256, psip_512c)  Float64(abs(chi_256))  relerr(chi_256, chi_512c)  Float64(abs(chip_256))  relerr(chip_256, chip_512c)
    end
    println(repeat("-", 110))

    # --- |psi[n]| / |psi_prime[n+1]| at n = N_NF ---------------------------
    n = N_NF
    ratio = setprecision(BigFloat, 256) do
        Float64(abs(rb_256.psi[n]) / abs(rb_256.psi_prime[n + 1]))
    end
    println()
    @printf "ratio |psi[N_NF]| / |psi_prime[N_NF+1]| = %.4e\n" ratio
    @printf "log10 of that ratio = %.2f  (=> approx %.1f BF-256 digits lost in psi_prime)\n" log10(ratio) (log10(ratio))

    # --- Also report at every order the relative error in psi_prime to find
    # --- where it crosses 1e-30, 1e-10, 1e-3 ---------------------------------
    cross_30 = -1
    cross_10 = -1
    cross_3  = -1
    cross_1  = -1
    for nn in 1:N_NF
        idx = nn + 1
        re = relerr(rb_256.psi_prime[idx], cast_256(rb_512.psi_prime[idx]))
        if cross_30 < 0 && re > 1e-30; cross_30 = nn; end
        if cross_10 < 0 && re > 1e-10; cross_10 = nn; end
        if cross_3  < 0 && re > 1e-3;  cross_3  = nn; end
        if cross_1  < 0 && re > 1e-1;  cross_1  = nn; end
    end
    @printf "psi_prime rel_err first crosses 1e-30  at n = %d\n" cross_30
    @printf "psi_prime rel_err first crosses 1e-10  at n = %d\n" cross_10
    @printf "psi_prime rel_err first crosses 1e-3   at n = %d\n" cross_3
    @printf "psi_prime rel_err first crosses 1e-1   at n = %d\n" cross_1

    cross_30 = -1; cross_10 = -1; cross_3 = -1; cross_1 = -1
    for nn in 1:N_NF
        idx = nn + 1
        re = relerr(rb_256.chi_prime[idx], cast_256(rb_512.chi_prime[idx]))
        if cross_30 < 0 && re > 1e-30; cross_30 = nn; end
        if cross_10 < 0 && re > 1e-10; cross_10 = nn; end
        if cross_3  < 0 && re > 1e-3;  cross_3  = nn; end
        if cross_1  < 0 && re > 1e-1;  cross_1  = nn; end
    end
    @printf "chi_prime rel_err first crosses 1e-30  at n = %d\n" cross_30
    @printf "chi_prime rel_err first crosses 1e-10  at n = %d\n" cross_10
    @printf "chi_prime rel_err first crosses 1e-3   at n = %d\n" cross_3
    @printf "chi_prime rel_err first crosses 1e-1   at n = %d\n" cross_1

    println()
    println("Verdict:")
    println("  Suspect #3 is CONFIRMED if psi_prime rel_err >> psi rel_err at large n,")
    println("  e.g. rel_err(psi_prime) reaches O(1) while rel_err(psi) stays near eps(BF-256).")
end

run()
