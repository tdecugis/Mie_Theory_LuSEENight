#
# Small-x diagnostic for the on-axis "antipode" intensity in 3D Mie scattering.
#
# Goal: at small enough x for Float64 to be precision-clean, measure |E|² at
# the analogous Moon-scale field point (kr/x ≈ 1.016, μ = 1, φ = 0) and sweep
# the refractive index from low-loss dielectric to nearly-PEC. This tells us
# what |E|² *should* be at the Moon-scale antipode where our F64/D64/BigFloat
# results sit on their respective precision floors.
#
# Grid:
#   x   ∈ {1, 5, 10, 50, 100}
#   m   ∈ {1.5+0.0im, 1.5+0.5im, 2.2+0.02im, 2.2+1.0im, 10+10im, 100+100im}
#   kr/x ∈ {1.01, 1.016, 1.1, 1.5}    (1.016 is the Moon-scale point)
#   μ = 1, φ = 0                       (on-axis behind sphere)
#
# Total = 5 × 6 × 4 = 120 evaluations, all Float64 — should run in well under
# 30 s.
#
# Forbidden to touch src/, test/, or any other script. Only this file.
#

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie
using Printf: @printf, @sprintf

const X_LIST = (1.0, 5.0, 10.0, 50.0, 100.0)
const M_LIST = (
    1.5 + 0.0im,
    1.5 + 0.5im,
    2.2 + 0.02im,
    2.2 + 1.0im,
    10.0 + 10.0im,
    100.0 + 100.0im,
)
# 1.016 is the Moon-scale ratio (28 km behind a 1737-km sphere).
const KR_RATIOS = (1.01, 1.016, 1.1, 1.5)
const MU  = 1.0
const PHI = 0.0

# |E|² as a Float64 from a complex 3-tuple.
abs2_total(E) = abs2(E[1]) + abs2(E[2]) + abs2(E[3])

# Evaluate |E|² and time it. Returns (e2, t_seconds).
function eval_intensity(x, m, kr)
    t0 = time()
    E = mie_near_field(x, m, kr, MU, PHI)
    t = time() - t0
    return abs2_total(E), t
end

m_label(m::ComplexF64) = @sprintf("%g%+gim", real(m), imag(m))

println("Small-x antipode diagnostic")
println("===========================")
@printf("μ = %.3f (on +z axis), φ = %.3f\n", MU, PHI)
@printf("x grid:        %s\n", join(X_LIST, ", "))
@printf("m grid:        %s\n", join(map(m_label, M_LIST), "  "))
@printf("kr/x grid:     %s\n", join(KR_RATIOS, ", "))
println()

# Warm-up to absorb compile time before timing the sweep.
print("Warming up... "); flush(stdout)
_ = eval_intensity(1.0, 1.5 + 0.0im, 1.01)
println("done.")
println()

# ---------------------------------------------------------------------------
# Build the result table: results[(x, ratio)][m_index] = |E|².
# ---------------------------------------------------------------------------

results = Dict{Tuple{Float64, Float64}, Vector{Float64}}()
times   = Dict{Tuple{Float64, Float64}, Vector{Float64}}()

t_start = time()
for x in X_LIST
    for ratio in KR_RATIOS
        kr = ratio * x
        e2_row = Float64[]
        t_row  = Float64[]
        for m in M_LIST
            e2, t = eval_intensity(x, m, kr)
            push!(e2_row, e2)
            push!(t_row, t)
        end
        results[(x, ratio)] = e2_row
        times[(x, ratio)]   = t_row
    end
end
total_t = time() - t_start
@printf("Sweep complete in %.2f s (%d evaluations).\n",
        total_t, length(X_LIST) * length(KR_RATIOS) * length(M_LIST))
println()

# ---------------------------------------------------------------------------
# Compact table: rows = m, columns = (x, kr/x). One block per kr/x ratio so
# rows fit in a normal terminal.
# ---------------------------------------------------------------------------

println("|E|² table  (rows = m, columns = x; one block per kr/x ratio)")
println("=" ^ 70)
for ratio in KR_RATIOS
    @printf("\nkr/x = %.3f\n", ratio)
    @printf("%-18s", "m \\ x")
    for x in X_LIST
        @printf("  %-12s", @sprintf("x=%g", x))
    end
    println()
    println("-" ^ (18 + length(X_LIST) * 14))
    for (im_idx, m) in enumerate(M_LIST)
        @printf("%-18s", m_label(ComplexF64(m)))
        for x in X_LIST
            e2 = results[(x, ratio)][im_idx]
            @printf("  %-12.4e", e2)
        end
        println()
    end
end
println()

# ---------------------------------------------------------------------------
# Highlight the Moon-scale ratio (1.016) and the per-m trends.
# ---------------------------------------------------------------------------

println()
println("Moon-scale ratio (kr/x = 1.016): trend with x for each m")
println("-" ^ 70)
@printf("%-18s", "m")
for x in X_LIST
    @printf("  %-12s", @sprintf("x=%g", x))
end
println()
for (im_idx, m) in enumerate(M_LIST)
    @printf("%-18s", m_label(ComplexF64(m)))
    for x in X_LIST
        e2 = results[(x, 1.016)][im_idx]
        @printf("  %-12.4e", e2)
    end
    println()
end
println()

# ---------------------------------------------------------------------------
# Trend with kr/x at fixed (x, m): is |E|² oscillating (Fresnel) or monotonic
# (Babinet/far-field)?
# ---------------------------------------------------------------------------

println("kr/x trend at x = 100 (largest, deepest in shadow):")
println("-" ^ 70)
@printf("%-18s", "m")
for ratio in KR_RATIOS
    @printf("  %-12s", @sprintf("kr/x=%.3f", ratio))
end
println()
for (im_idx, m) in enumerate(M_LIST)
    @printf("%-18s", m_label(ComplexF64(m)))
    for ratio in KR_RATIOS
        e2 = results[(100.0, ratio)][im_idx]
        @printf("  %-12.4e", e2)
    end
    println()
end
println()

# ---------------------------------------------------------------------------
# Quick numerical answers to the four questions in the brief.
# ---------------------------------------------------------------------------

println("Quick takeaways")
println("===============")

# (1) Babinet test: does |E|² → 1 for the most absorbing m, at the largest x,
#     at the Moon-scale ratio?
m_pec = 100.0 + 100.0im
m_pec_idx = findfirst(==(m_pec), collect(M_LIST))
e2_pec_x100 = results[(100.0, 1.016)][m_pec_idx]
@printf("(1) Babinet test: |E|² at m = %s, x = 100, kr/x = 1.016 = %.4e\n",
        m_label(ComplexF64(m_pec)), e2_pec_x100)
if 0.3 ≤ e2_pec_x100 ≤ 3.0
    println("    → consistent with |E|² ≈ 1 (Babinet/Poisson regime).")
elseif e2_pec_x100 > 3.0
    println("    → significantly above 1 (forward focusing or undeveloped antipode).")
else
    println("    → significantly below 1 (very-near-zone shadow, no Babinet here).")
end

# (2) Actual Moon m: |E|² at small x, Moon ratio.
m_moon = 2.2 + 0.02im
m_moon_idx = findfirst(==(m_moon), collect(M_LIST))
e2_moon_vals = [results[(x, 1.016)][m_moon_idx] for x in X_LIST]
println()
@printf("(2) Moon m = %s at kr/x = 1.016:\n", m_label(ComplexF64(m_moon)))
for (x, e2) in zip(X_LIST, e2_moon_vals)
    @printf("      x = %5g    |E|² = %.4e\n", x, e2)
end

# (3) x-trend at fixed m (Moon m and PEC-like m).
println()
println("(3) x-trend (Moon m and nearly-PEC m at kr/x = 1.016):")
moon_min = minimum(e2_moon_vals); moon_max = maximum(e2_moon_vals)
@printf("    Moon m: |E|² spans %.4e .. %.4e (ratio %.2f)\n",
        moon_min, moon_max, moon_max / max(moon_min, eps()))
e2_pec_vals = [results[(x, 1.016)][m_pec_idx] for x in X_LIST]
pec_min = minimum(e2_pec_vals); pec_max = maximum(e2_pec_vals)
@printf("    PEC-ish: |E|² spans %.4e .. %.4e (ratio %.2f)\n",
        pec_min, pec_max, pec_max / max(pec_min, eps()))

# (4) kr/x trend at largest x.
println()
println("(4) kr/x sweep at x = 100, all m (Fresnel vs. monotonic Babinet rise):")
for (im_idx, m) in enumerate(M_LIST)
    vals = [results[(100.0, ratio)][im_idx] for ratio in KR_RATIOS]
    monotonic = all(vals[i] ≤ vals[i+1] + 1e-12 for i in 1:length(vals)-1) ||
                all(vals[i] ≥ vals[i+1] - 1e-12 for i in 1:length(vals)-1)
    @printf("    m = %-15s vals = [%s]   %s\n",
            m_label(ComplexF64(m)),
            join((@sprintf("%.3e", v) for v in vals), ", "),
            monotonic ? "monotonic" : "non-monotonic (Fresnel-like)")
end

println()
println("Done.")
