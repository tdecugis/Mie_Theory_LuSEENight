#
# Poisson-spot x-scaling test: is on-axis |E|² behind a PEC-like sphere
# x-independent (geometric-optics / disk Babinet limit) or does it scale
# with Fresnel number?
#
# Setup:
#   - Plane wave on +z, x-polarized, BH convention (exp(-iωt), h_n^(1) outgoing).
#   - PEC-like proxy: m = 100 + 100i.
#   - Evaluate mie_near_field(x, m, kr, μ=1, φ=0) at fixed kr/x ratios.
#   - kr/x ∈ {5, 10, 20}; x ∈ {1e2, 1e3, 1e4, 1e5, 363796 (Moon)}.
#
# We use BigFloat-256 to defeat the catastrophic cancellation in the +z
# direction at large x. Float64 results are reported alongside for comparison.
#
# Allowed: scripts/poisson_spot_x_scaling.jl (new). No edits to src/ or test/.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf, @sprintf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

const M_PEC      = 100.0 + 100.0im
const X_VALUES   = [100.0, 1_000.0, 10_000.0, 100_000.0, 363796.0]
const KR_RATIOS  = [5.0, 10.0, 20.0]

"Compute |E|² at (x, m, kr, μ=1, φ=0) at the requested precision."
function intensity_at(x::Real, m::Number, kr::Real; bigprec::Bool = false)
    if bigprec
        xb = big(x)
        mb = Complex{BigFloat}(big(real(m)), big(imag(m)))
        krb = big(kr)
        μb  = big(1.0)
        φb  = big(0.0)
        Er, Eθ, Eφ = mie_near_field(xb, mb, krb, μb, φb)
        return Float64(abs2(Er) + abs2(Eθ) + abs2(Eφ))
    else
        Er, Eθ, Eφ = mie_near_field(x, m, kr, 1.0, 0.0)
        return abs2(Er) + abs2(Eθ) + abs2(Eφ)
    end
end

println("=" ^ 100)
println("Poisson-spot x-scaling (PEC-like, m = $M_PEC, μ=1, φ=0)")
println("BigFloat precision: $(precision(BigFloat)) bits")
println("=" ^ 100)

# Storage: results[i, j, k] where i=x, j=ratio, k ∈ {1=F64, 2=BigFloat}.
results = fill(NaN, length(X_VALUES), length(KR_RATIOS), 2)
times   = fill(NaN, length(X_VALUES), length(KR_RATIOS), 2)

for (i, x) in enumerate(X_VALUES)
    for (j, ratio) in enumerate(KR_RATIOS)
        kr = ratio * x

        # Float64
        @printf "  [F64 ] x=%-9.0f kr/x=%-5.1f ... " x ratio
        flush(stdout)
        t0 = time()
        I_f64 = try
            intensity_at(x, M_PEC, kr; bigprec = false)
        catch err
            @printf "ERROR: %s\n" sprint(showerror, err)
            NaN
        end
        dt = time() - t0
        results[i, j, 1] = I_f64
        times[i, j, 1]   = dt
        @printf "|E|²=%-13.6e  (%.2f s)\n" I_f64 dt
        flush(stdout)

        # BigFloat-256
        @printf "  [Big ] x=%-9.0f kr/x=%-5.1f ... " x ratio
        flush(stdout)
        t0 = time()
        I_big = try
            intensity_at(x, M_PEC, kr; bigprec = true)
        catch err
            @printf "ERROR: %s\n" sprint(showerror, err)
            NaN
        end
        dt = time() - t0
        results[i, j, 2] = I_big
        times[i, j, 2]   = dt
        @printf "|E|²=%-13.6e  (%.2f s)\n" I_big dt
        flush(stdout)
    end
end

# --- table ---------------------------------------------------------------------
println()
println("=" ^ 110)
println("Result table: |E|² behind PEC-like sphere at (μ=1, φ=0)")
println("=" ^ 110)

# Header
@printf "%-10s" "x"
for ratio in KR_RATIOS
    @printf " | %-23s" @sprintf("kr/x = %.0f  (F64 / Big)", ratio)
end
println()
println("-" ^ 110)

for (i, x) in enumerate(X_VALUES)
    @printf "%-10.0f" x
    for (j, _) in enumerate(KR_RATIOS)
        I_f64 = results[i, j, 1]
        I_big = results[i, j, 2]
        @printf " | %10.3e / %10.3e" I_f64 I_big
    end
    println()
end

# Timings
println()
println("Wall-clock timings (s):")
@printf "%-10s" "x"
for ratio in KR_RATIOS
    @printf " | %-23s" @sprintf("kr/x = %.0f  (F64 / Big)", ratio)
end
println()
println("-" ^ 110)
for (i, x) in enumerate(X_VALUES)
    @printf "%-10.0f" x
    for (j, _) in enumerate(KR_RATIOS)
        t_f64 = times[i, j, 1]
        t_big = times[i, j, 2]
        @printf " | %10.2f / %10.2f" t_f64 t_big
    end
    println()
end

# --- analysis -----------------------------------------------------------------
println()
println("=" ^ 110)
println("Analysis")
println("=" ^ 110)

# Convergence at fixed ratio (BigFloat column)
for (j, ratio) in enumerate(KR_RATIOS)
    println()
    @printf "Convergence at kr/x = %.0f (BigFloat oracle):\n" ratio
    for (i, x) in enumerate(X_VALUES)
        I_big = results[i, j, 2]
        @printf "  x = %-9.0f  |E|² = %.6e\n" x I_big
    end
end

# F64-vs-Big residual
println()
println("Float64-vs-BigFloat absolute residual (where F64 still works):")
for (i, x) in enumerate(X_VALUES)
    for (j, ratio) in enumerate(KR_RATIOS)
        I_f64 = results[i, j, 1]
        I_big = results[i, j, 2]
        if isfinite(I_f64) && isfinite(I_big) && I_big > 0
            rel = abs(I_f64 - I_big) / abs(I_big)
            @printf "  x=%-9.0f  kr/x=%-5.1f   |E|²_F64 = %-12.4e  Δrel = %.3e\n" x ratio I_f64 rel
        else
            @printf "  x=%-9.0f  kr/x=%-5.1f   F64 or Big invalid (F64=%.3e, Big=%.3e)\n" x ratio I_f64 I_big
        end
    end
end

println()
println("Done.")
