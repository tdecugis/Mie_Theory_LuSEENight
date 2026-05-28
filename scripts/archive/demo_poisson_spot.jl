#
# Demo: Poisson/Arago bright spot for an opaque (PEC-like) sphere.
#
# Physics: behind an opaque obstacle, on the geometric shadow axis, the
# diffracted wave focuses to |E|² ≈ 1 (relative to the unobstructed plane wave)
# in the Fresnel zone. We test this by scanning kr/x along +z (μ = 1, φ = 0)
# for a strongly absorbing/reflecting sphere with x = ka = 100, m = 100 + 100i.
#
# Optional comparison curves: a transparent dielectric (m = 1.5) and the Moon
# regolith case (m = 2.2 + 0.02i).
#
# Output:
#   - stdout table for the PEC-like scan
#   - figures/poisson_spot_demo.png with three curves
#
# Allowed: scripts/demo_poisson_spot.jl (new), figures/poisson_spot_demo.png (new).
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using CairoMakie
using Printf: @printf, @sprintf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

# --- scan setup -------------------------------------------------------------
const X_SIZE = 100.0
const M_PEC  = 100.0 + 100.0im        # opaque proxy
const M_DIEL = 1.5 + 0.0im            # transparent dielectric
const M_MOON = 2.2 + 0.02im           # Moon regolith

const RATIOS = [1.001, 1.01, 1.05, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0,
                7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 70.0, 100.0, 200.0]

# --- compute scan -----------------------------------------------------------
function scan_intensity(x_size::Real, m::Number, ratios::AbstractVector{<:Real};
                        μ::Real = 1.0, φ::Real = 0.0)
    intensity = similar(ratios, Float64)
    components = Vector{NTuple{3, ComplexF64}}(undef, length(ratios))
    for (i, ratio) in enumerate(ratios)
        kr = ratio * x_size
        Er, Eθ, Eφ = mie_near_field(x_size, m, kr, μ, φ)
        intensity[i] = abs2(Er) + abs2(Eθ) + abs2(Eφ)
        components[i] = (ComplexF64(Er), ComplexF64(Eθ), ComplexF64(Eφ))
    end
    return intensity, components
end

println("=" ^ 78)
println("On-axis intensity scan: x = $X_SIZE, m_PEC = $M_PEC, μ = 1.0, φ = 0.0")
println("=" ^ 78)
t0 = time()
I_pec, comps_pec = scan_intensity(X_SIZE, M_PEC, RATIOS)
@printf "PEC-like scan done in %.2f s (N = %d points)\n" (time() - t0) length(RATIOS)

# --- print table ------------------------------------------------------------
@printf "\n%-9s | %-10s | %-13s | %-50s\n" "kr/x" "kr" "|E|^2" "(E_r, E_θ, E_φ) magnitudes"
println("-" ^ 100)
for i in eachindex(RATIOS)
    Er, Eθ, Eφ = comps_pec[i]
    @printf "%-9.4f | %-10.3f | %-13.6e | (|Er|=%.3e, |Eθ|=%.3e, |Eφ|=%.3e)\n" (
        RATIOS[i]) (RATIOS[i]*X_SIZE) I_pec[i] abs(Er) abs(Eθ) abs(Eφ)
end

# --- locate closest-to-unity -----------------------------------------------
diffs = abs.(I_pec .- 1.0)
i_best = argmin(diffs)
@printf "\nClosest to |E|² = 1: kr/x = %.4f, |E|² = %.6e (Δ = %.3e)\n" (
    RATIOS[i_best]) I_pec[i_best] diffs[i_best]

# Verdict
peak_late = maximum(I_pec[end-4:end])
min_late  = minimum(I_pec[end-4:end])
near_one  = any(0.7 .≤ I_pec .≤ 1.3)
println("\nVerdict:")
if near_one
    println("  PEC-like sphere DOES produce |E|² ≈ 1 (Poisson-spot signature).")
    @printf "  At the largest kr/x values: range [%.3e, %.3e] (last 5 points).\n" (
        min_late) peak_late
else
    println("  PEC-like sphere does NOT (yet) approach |E|² ≈ 1 in this scan.")
    @printf "  Peak in scan: |E|²_max = %.3e at kr/x = %.4f\n" maximum(I_pec) RATIOS[argmax(I_pec)]
end

# --- comparison scans -------------------------------------------------------
println("\nComparison scans...")
t0 = time()
I_diel, _ = scan_intensity(X_SIZE, M_DIEL, RATIOS)
@printf "  m = %s done in %.2f s\n" string(M_DIEL) (time() - t0)
t0 = time()
I_moon, _ = scan_intensity(X_SIZE, M_MOON, RATIOS)
@printf "  m = %s done in %.2f s\n" string(M_MOON) (time() - t0)

# --- plot -------------------------------------------------------------------
fig = Figure(size = (820, 540))
ax = Axis(fig[1, 1];
    title  = "On-axis intensity behind PEC-like sphere (x=100, m=100+100i)",
    xlabel = "kr/x (distance from sphere center, in units of R)",
    ylabel = "|E|² (relative to incident)",
    xscale = log10,
    yscale = log10,
)

# Reference line at |E|² = 1
hlines!(ax, [1.0]; color = :gray, linestyle = :dash, label = "|E|² = 1 (Poisson-spot ref)")

scatterlines!(ax, RATIOS, I_pec;
    color = :crimson, label = "m = 100 + 100i (PEC-like)", markersize = 8)
scatterlines!(ax, RATIOS, I_diel;
    color = :royalblue, label = "m = 1.5 (transparent)", markersize = 8)
scatterlines!(ax, RATIOS, I_moon;
    color = :darkgreen, label = "m = 2.2 + 0.02i (Moon regolith)", markersize = 8)

axislegend(ax; position = :rb)

outdir = joinpath(@__DIR__, "..", "figures")
mkpath(outdir)
outpath = abspath(joinpath(outdir, "poisson_spot_demo.png"))
save(outpath, fig)
println("\nwrote: ", outpath)
