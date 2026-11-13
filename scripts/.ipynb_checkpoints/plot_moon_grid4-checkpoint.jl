#
# Moon near-field 2D grid — coefficient-cached, threaded.
#
# Computes mie_coefficients once per frequency, then evaluates each pixel in
# parallel using Threads.@threads. 
# Check resolution before running, performance is dependent on the number of pixels, and number of available cores.
# Run with:  julia --threads=auto scripts/plot_moon_grid.jl
#
# Configurable constants below: FREQS, M, NX, NZ, CLIP_DB.
#

using Pkg
Pkg.instantiate()

using Printf: @printf
using DelimitedFiles
using DoubleFloats
using CairoMakie

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

const R_MOON  = 1.737e6
const C_LIGHT = 2.99792458e8

# ── configuration ────────────────────────────────────────────────────────────
# Refractive index: Lunar Sourcebook (Carrier et al. 1991), ρ = 3.34 g/cm³
#   ε_r = (1.919)^3.34 ≈ 8.83 → Re(n) ≈ 2.97; physically valid at ≲ 1 MHz.
#   At 10–100 MHz the skin depth is 2–24 m; surface regolith (Re ≈ 1.5) is
#   more appropriate — update M accordingly for higher-frequency runs.
const M = Complex{Double64}(Double64(2.92), Double64(0.0982))

const FREQS = [
    (0.1e6,  "0.1 MHz",  "0.1mhz")
    #(10e6,  "10 MHz",  "10mhz"),
    #(100e6, "100 MHz", "100mhz")
]

const NX           = 2000
const NZ           = 3737
const SHADOW_DEPTH = 2e6     # metres — depth of domain from lunar surface
const CLIP_DB      = -200.0  # dB floor; D64 reliable above this at 10–100 MHz

# ── grid geometry ────────────────────────────────────────────────────────────
# x: transverse distance from shadow axis, 0 → 2000 km  (one quadrant; rotate
#    around z for the full 3D picture)
# z: along propagation (+z = shadow), 0 → R_MOON + 2000 km = 3737 km
# Points inside the Moon (r < R_MOON) are filtered out below.
const X_MAX = SHADOW_DEPTH                  # 2000 km
const Z_MAX = R_MOON + SHADOW_DEPTH         # 3737 km

const xs = collect(range(0.0, X_MAX; length = NX))
const zs = collect(range(0.0, Z_MAX; length = NZ))

# pre-compute valid pixel list (outside sphere) so the thread loop is clean
const PIXELS = [(i, j)
                for i in 1:NX, j in 1:NZ
                if sqrt(xs[i]^2 + zs[j]^2) >= R_MOON]

# ── per-frequency computation ─────────────────────────────────────────────────
function compute_grid(freq_hz::Float64)
    λ   = C_LIGHT / freq_hz
    k   = Double64(2π) / Double64(λ)
    x   = k * Double64(R_MOON)

    println("  x = $(round(Float64(x), digits=1)),  N threads = $(Threads.nthreads())")
    flush(stdout)

    # ── coefficient computation (once) ──
    print("  mie_coefficients ... ")
    flush(stdout)
    t0     = time()
    coeffs = mie_coefficients(x, M)
    a, b   = coeffs.a, coeffs.b
    @printf "done in %.2f s  (N = %d)\n" (time() - t0) length(a)
    flush(stdout)

    # ── per-pixel near-field (threaded) ──
    intensity = fill(NaN32, NX, NZ)

    print("  field evaluation ... ")
    flush(stdout)
    t1 = time()
    Threads.@threads for idx in eachindex(PIXELS)
        i, j   = PIXELS[idx]
        xv, zv = xs[i], zs[j]
        rD     = sqrt(Double64(xv)^2 + Double64(zv)^2)
        krD    = k * rD
        muD    = Double64(zv) / rD
        Er, Eθ, Eφ = mie_near_field(a, b, krD, muD, Double64(0))
        intensity[i, j] = Float32(abs2(Er) + abs2(Eθ) + abs2(Eφ))
    end
    elapsed = time() - t1
    @printf "done in %.2f s  (%.3f s/pixel)\n" elapsed (elapsed / length(PIXELS))
    flush(stdout)

    return (intensity = intensity, x = Float64(x), freq = freq_hz, k = k)
end

# ── plotting ──────────────────────────────────────────────────────────────────
function plot_grid!(ax, res)
    clip_floor = 10.0^(CLIP_DB / 10)
    # intensity[i,j] = [x_index, z_index]; transpose so heatmap gets [z_index, x_index]
    # giving z (shadow depth) on horizontal axis, x (transverse) on vertical axis.
    log10I = [isnan(res.intensity[i, j]) ? NaN32 :
              log10(max(res.intensity[i, j], Float32(clip_floor)))
              for j in 1:NZ, i in 1:NX]   # NZ × NX

    xs_km = xs ./ 1000
    zs_km = zs ./ 1000

    hm = heatmap!(ax, zs_km, xs_km, log10I;
                  colormap   = :viridis,
                  colorrange = (CLIP_DB / 10, 0.5),
                  nan_color  = RGBAf(0.15, 0.15, 0.15, 1.0))

    # Shadow quadrant arc: θ ∈ [π/2, π] → z from 0 to R_MOON, x from R_MOON to 0
    theta = range(π/2, π; length = 200)
    arc_z = (R_MOON/1000) .* (-cos.(theta))   # horizontal
    arc_x = (R_MOON/1000) .* sin.(theta)       # vertical
    lines!(ax, arc_z, arc_x; color = :white, linewidth = 1.5)

    ax.aspect = DataAspect()
    xlims!(ax, 0, Z_MAX / 1000)
    ylims!(ax, 0, X_MAX / 1000)

    return hm
end

# ── main ──────────────────────────────────────────────────────────────────────
println("="^70)
println("Moon near-field grid  ($(NX)×$(NZ), D64, clip = $(CLIP_DB) dB)")
println("m = $M  (Lunar Sourcebook, ρ = 3.34 g/cm³)")
println("="^70)
flush(stdout)

results = []
for (freq, label, slug) in FREQS
    println("\n── $label ──")
    res = compute_grid(freq)
    push!(results, (label = label, slug = slug, res = res))

    # save raw intensity to CSV immediately — survives a Slurm timeout
    csv_path = joinpath(@__DIR__, "..", "figures", "moon_$(slug)_intensity.csv")
    writedlm(csv_path, res.intensity, ',')
    println("wrote $csv_path")
    flush(stdout)

    # save individual figure immediately so a timeout mid-run still yields partial results
    fig = Figure(size = (1000, 550))
    ax  = Axis(fig[1, 1];
               title  = "|E|² Moon @ $label  (x = $(round(res.x, digits=0)),  m = $M)",
               xlabel = "z (km)",
               ylabel = "x (km)")
    hm  = plot_grid!(ax, res)
    Colorbar(fig[1, 2], hm; label = "log₁₀ |E|² / |E₀|²")
    outpath = joinpath(@__DIR__, "..", "figures", "moon_$(slug)_d64.png")
    save(outpath, fig)
    println("wrote $outpath")
    flush(stdout)
end

# combined figure (one panel per frequency)
if length(results) > 1
    fig = Figure(size = (1000 * length(results), 550))
    local hm
    for (idx, r) in enumerate(results)
        ax = Axis(fig[1, idx];
                  title  = "$(r.label)  (x = $(round(r.res.x, digits=0)))",
                  xlabel = "z (km)",
                  ylabel = idx == 1 ? "x (km)" : "")
        hm = plot_grid!(ax, r.res)
    end
    Colorbar(fig[1, length(results) + 1], hm; label = "log₁₀ |E|² / |E₀|²")
    Label(fig[0, :],
          "Moon near-field |E|²  (m = $M,  clip = $(CLIP_DB) dB,  D64)",
          fontsize = 16, halign = :center)
    outpath = joinpath(@__DIR__, "..", "figures", "moon_grid_combined.png")
    save(outpath, fig)
    println("wrote $outpath")
end
