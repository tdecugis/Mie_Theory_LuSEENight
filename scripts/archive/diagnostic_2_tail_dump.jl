#
# Diagnostic 2 — Tail dump: a_n / b_n decay, Riccati-Bessel magnitudes,
# and per-term contribution to E_r as a function of n at BF-256.
#
# Tests:
#   suspect #2  — χ_n forward recurrence amplifies eps(T) noise past n=kr,
#                 which can cause |a_n · ξ_n / kr| to grow back at high n
#                 even as |a_n| decays.
#   suspect #5  — coefficient floor never reaches eps(T): if |a_n| stalls at
#                 a value much larger than eps(T), the tail sum is dominated
#                 by precision noise.
#
# Setup: x = 3640, m = 2.2 + 0.02im, kr = 1.0001*x, BF-256.
# Truncation: N_NF = _default_nf_nmax(x, m).
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie
using .Mie: _default_nmax, _default_nf_nmax
using .Mie.RiccatiBessel: riccati_bessel

function run()
    setprecision(BigFloat, 256) do
        x  = big(3640.0)
        m  = Complex{BigFloat}(big"2.2", big"0.02")
        # kr/x = 1.0162: Moon antipode 28 km above back surface at 100 kHz —
        # actual failing point per DEVELOPMENT.md
        kr = big"1.0162" * x

        N_NF = _default_nf_nmax(x, m)
        N_FF = _default_nmax(x, m)
        N_W  = wiscombe_nmax(x)

        println("="^88)
        println("Diagnostic 2 — Tail dump (BF-256)")
        println("x = ", Float64(x), "   kr = ", Float64(kr), "   m = 2.2 + 0.02im")
        println("Wiscombe N_W              = ", N_W)
        println("_default_nmax  N_FF       = ", N_FF)
        println("_default_nf_nmax N_NF     = ", N_NF)
        println("eps(BigFloat) at 256 bits = ", eps(BigFloat))
        println("="^88)
        println()

        @printf "Computing mie_coefficients with N = %d ...\n" N_NF
        t0 = time()
        coeffs = mie_coefficients(x, m, N_NF)
        @printf "  done (%.2f s)\n" (time()-t0)
        a, b = coeffs.a, coeffs.b

        @printf "Computing riccati_bessel(kr, %d) ...\n" N_NF
        t0 = time()
        rb = riccati_bessel(kr, N_NF)
        @printf "  done (%.2f s)\n" (time()-t0)

        ψ  = rb.psi
        χ  = rb.chi
        # NOTE: the dominant Er term has factor sinθ * π_n. With μ=1, sinθ=0
        # — Er channel vanishes by symmetry. To make the per-term diagnostic
        # meaningful we instead sum the magnitude of the i*a_n*N_e1n^(3)
        # contribution as if cos φ sin θ π_n were of order unity — i.e. we
        # report the SCALAR  | i^n (2n+1)/(n(n+1)) · a_n · ξ_n(kr) / kr |,
        # which represents the dimensionless growth/decay of the radial
        # coefficient times its angular prefactor envelope. This is the
        # quantity called "|E_n · a_n · ξ_n(kr)/kr|" in the prompt.

        Tbig = BigFloat
        inv_kr = one(Tbig) / kr

        # Build i^n table on demand using straightforward modular arithmetic.
        function i_pow(n::Int)
            r = mod(n, 4)
            r == 0 ? Complex{Tbig}( 1,  0) :
            r == 1 ? Complex{Tbig}( 0,  1) :
            r == 2 ? Complex{Tbig}(-1,  0) :
                     Complex{Tbig}( 0, -1)
        end

        function per_term_mag(n::Int)
            ψn  = ψ[n + 1]
            χn  = χ[n + 1]
            ξn  = complex(ψn, -χn)
            En  = i_pow(n) * (Tbig(2n + 1) / (Tbig(n) * Tbig(n + 1)))
            return abs(En * a[n] * ξn * inv_kr)
        end

        ns = sort!(unique!(filter(n -> 1 ≤ n ≤ N_NF, [
            1, 100, 1000, 2000, 3000, 3500,
            N_W, N_W + 10, N_W + 50, N_W + 100, N_W + 200,
            N_NF - 50, N_NF - 10, N_NF
        ])))

        println()
        println(repeat("-", 132))
        @printf "%6s  %12s  %12s  %12s  %12s  %12s  %14s\n" "n" "|a_n|" "|b_n|" "|psi_n(kr)|" "|chi_n(kr)|" "|xi_n(kr)|" "|En*a_n*xi/kr|"
        println(repeat("-", 132))
        for n in ns
            ψn = ψ[n+1]; χn = χ[n+1]
            ξn = complex(ψn, -χn)
            @printf "%6d  %12.4e  %12.4e  %12.4e  %12.4e  %12.4e  %14.6e\n" n Float64(abs(a[n])) Float64(abs(b[n])) Float64(abs(ψn)) Float64(abs(χn)) Float64(abs(ξn)) Float64(per_term_mag(n))
        end
        println(repeat("-", 132))
        println()

        # --- Find at what n |a_n| crosses 1e-50, 1e-77 ---------------------
        thresh_floor_50 = -1
        thresh_floor_eps = -1
        eps_bf = Float64(eps(BigFloat))     # ≈ 2.6e-77 at 256 bits
        min_a = Inf
        argmin_a = -1
        for n in 1:N_NF
            an = Float64(abs(a[n]))
            if an < min_a
                min_a = an
                argmin_a = n
            end
            if thresh_floor_50 < 0 && an < 1e-50
                thresh_floor_50 = n
            end
            if thresh_floor_eps < 0 && an < eps_bf
                thresh_floor_eps = n
            end
        end
        @printf "min_n |a_n| over 1..N_NF = %.4e at n = %d\n" min_a argmin_a
        if thresh_floor_50 > 0
            @printf "first n with |a_n| < 1e-50  : %d\n" thresh_floor_50
        else
            println("|a_n| never drops below 1e-50  (suspect #5 floor not reached)")
        end
        if thresh_floor_eps > 0
            @printf "first n with |a_n| < eps(BF) ≈ %.2e  : %d\n" eps_bf thresh_floor_eps
        else
            @printf "|a_n| never drops below eps(BF) ≈ %.2e   (suspect #5 likely)\n" eps_bf
        end

        # --- Per-term magnitude minimum + late growth ----------------------
        ptm_arr = [Float64(per_term_mag(n)) for n in 1:N_NF]
        minptm, argmin_ptm = findmin(ptm_arr)
        max_after = -1.0
        argmax_after = -1
        for n in (argmin_ptm + 1):N_NF
            if ptm_arr[n] > max_after
                max_after = ptm_arr[n]
                argmax_after = n
            end
        end
        println()
        @printf "min per-term |E_n a_n xi/kr| = %.4e at n = %d\n" minptm argmin_ptm
        if argmax_after > 0
            @printf "max per-term magnitude after the minimum : %.4e at n = %d\n" max_after argmax_after
            @printf "growth ratio (max_after / min)           : %.3e\n" (max_after / minptm)
        end

        # --- |a_n| decay + last-term value ----------------------------------
        @printf "|a_n| at N_NF      = %.4e\n" Float64(abs(a[N_NF]))
        @printf "|chi_n| at N_NF    = %.4e\n" Float64(abs(χ[N_NF + 1]))
        @printf "|xi_n| at N_NF     = %.4e\n" Float64(abs(complex(ψ[N_NF+1], -χ[N_NF+1])))
        @printf "per-term at N_NF   = %.4e\n" ptm_arr[N_NF]

        println()
        println("Verdict heuristics:")
        if argmax_after > 0 && max_after > 10 * minptm
            println("  suspect #2  CONFIRMED — per-term magnitude grows back after minimum.")
        elseif argmax_after > 0 && max_after > minptm
            println("  suspect #2  weak: per-term grows after minimum, but only by ", round(max_after/minptm, sigdigits=3), "x")
        else
            println("  suspect #2  REFUTED — per-term magnitude monotonically decays after minimum.")
        end
        if min_a > 1e-50
            println("  suspect #5  CONFIRMED — |a_n| floors above 1e-50.")
        else
            println("  suspect #5  REFUTED — |a_n| reaches deep into the tail.")
        end
    end
end

run()
