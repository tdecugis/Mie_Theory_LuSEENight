#
# Moon near-field angular scan — coefficient-cached, threaded.
#
# For each frequency, computes mie_coefficients once, then sweeps the
# scattering angle θ ∈ [0°, 90°] (0° = forward/shadow axis, 90° = limb)
# at each of several fixed radial distances above the lunar surface.
#
# Precision per frequency:
#   1 MHz, 50 MHz  → BigFloat (256-bit, ~77 decimal digits)
#   100 MHz        → Float128 (128-bit, ~39 decimal digits)
#
# No dB floor is applied — results are plotted at full computed dynamic range.
#
# Run with:  julia --threads=auto scripts/plot_moon_angular.jl
#
# Configurable constants below: FREQS, DISTANCES_KM, N_ANGLES.
#

using Pkg
Pkg.instantiate()

using Printf: @printf
using DelimitedFiles
<<<<<<< HEAD
using DoubleFloats
=======
using Quadmath
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6
using CairoMakie

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

const R_MOON  = 1.737e6
const C_LIGHT = 2.99792458e8

# Refractive index: Lunar Sourcebook (Carrier et al. 1991), ρ = 3.34 g/cm³
<<<<<<< HEAD
const M = Complex{Double64}(Double64(2.92), Double64(0.0982))

const FREQS = [
    (1e6,   "1 MHz",   "1mhz"),
    (50e6,  "50 MHz",  "50mhz"),
    (100e6, "100 MHz", "100mhz"),
=======
# M is constructed per-frequency inside compute_angular at the appropriate precision.
const M_RE = 2.92
const M_IM = 0.0982

const FREQS = [
    (0.1e6, "0.1 MHz", "0p1mhz", BigFloat),
    (1e6,   "1 MHz",   "1mhz",   BigFloat),
    (50e6,  "50 MHz",  "50mhz",  Float128),
    (100e6, "100 MHz", "100mhz", Float128),
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6
]

const DISTANCES_KM = [200.0, 1000.0, 2000.0]   # above lunar surface
const N_ANGLES      = 1000                      # 0° (forward) to 90° (limb)
<<<<<<< HEAD
const CLIP_DB       = -200.0                    # dB floor; D64 reliable above this
=======
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6

const theta_deg = collect(range(0.0, 90.0; length = N_ANGLES))

# flat (distance_index, angle_index) grid so the thread loop is clean
const POINTS = [(d, t) for d in 1:length(DISTANCES_KM), t in 1:N_ANGLES]

mkpath(joinpath(@__DIR__, "..", "figures"))

# ── per-frequency computation ─────────────────────────────────────────────────
<<<<<<< HEAD
function compute_angular(freq_hz::Float64)
    λ = C_LIGHT / freq_hz
    k = Double64(2π) / Double64(λ)
    x = k * Double64(R_MOON)

=======
function compute_angular(freq_hz::Float64, ::Type{T}) where {T <: AbstractFloat}
    λ  = C_LIGHT / freq_hz
    # Use BigFloat(π) as intermediate so π is represented at full precision for both T
    k  = T(2) * T(BigFloat(π)) / T(λ)
    x  = k * T(R_MOON)
    M_T = Complex{T}(T(M_RE), T(M_IM))

    println("  precision = $T")
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6
    println("  x = $(round(Float64(x), digits=1)),  N threads = $(Threads.nthreads())")
    flush(stdout)

    print("  mie_coefficients ... ")
    flush(stdout)
    t0     = time()
<<<<<<< HEAD
    coeffs = mie_coefficients(x, M)
=======
    coeffs = mie_coefficients(x, M_T)
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6
    a, b   = coeffs.a, coeffs.b
    @printf "done in %.2f s  (N = %d)\n" (time() - t0) length(a)
    flush(stdout)

    intensity = Matrix{Float64}(undef, length(DISTANCES_KM), N_ANGLES)

    print("  angular evaluation ... ")
    flush(stdout)
    t1 = time()
    Threads.@threads for idx in eachindex(POINTS)
<<<<<<< HEAD
        d, t = POINTS[idx]
        r   = Double64(R_MOON) + Double64(DISTANCES_KM[d]) * Double64(1000)
        kr  = k * r
        mu  = cos(Double64(deg2rad(theta_deg[t])))
        Er, Eθ, Eφ = mie_near_field(a, b, kr, mu, Double64(0))
=======
        d, t  = POINTS[idx]
        r     = T(R_MOON) + T(DISTANCES_KM[d]) * T(1000)
        kr    = k * r
        mu    = cos(T(theta_deg[t]) * T(BigFloat(π)) / T(180))
        Er, Eθ, Eφ = mie_near_field(a, b, kr, mu, T(0))
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6
        intensity[d, t] = Float64(abs2(Er) + abs2(Eθ) + abs2(Eφ))
    end
    elapsed = time() - t1
    @printf "done in %.2f s  (%.4f s/point)\n" elapsed (elapsed / length(POINTS))
    flush(stdout)

<<<<<<< HEAD
    return (intensity = intensity, x = Float64(x), freq = freq_hz, k = k)
=======
    return (intensity = intensity, x = Float64(x), freq = freq_hz)
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6
end

# ── plotting ──────────────────────────────────────────────────────────────────
function plot_angular!(fig, res, label)
<<<<<<< HEAD
    clip_floor = 10.0^(CLIP_DB / 10)
    for (d, dist_km) in enumerate(DISTANCES_KM)
        I = max.(res.intensity[d, :], clip_floor)
=======
    for (d, dist_km) in enumerate(DISTANCES_KM)
        I_raw = res.intensity[d, :]
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6

        ax_lin = Axis(fig[1, d];
            title  = "$(label): $(Int(dist_km)) km above surface",
            xlabel = "angle from forward direction θ (deg)",
            ylabel = "|E|²")
<<<<<<< HEAD
        lines!(ax_lin, theta_deg, I; color = :crimson, linewidth = 2.5)
        vlines!(ax_lin, [90]; color = :gray, linestyle = :dot, linewidth = 1.5)

=======
        lines!(ax_lin, theta_deg, I_raw; color = :crimson, linewidth = 2.5)
        vlines!(ax_lin, [90]; color = :gray, linestyle = :dot, linewidth = 1.5)

        # dB — replace non-positive values with NaN so lines skip without clipping
        I_db = [v > 0 ? 10 * log10(v) : NaN32 for v in I_raw]
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6
        ax_db = Axis(fig[2, d];
            title  = "(dB)",
            xlabel = "angle from forward direction θ (deg)",
            ylabel = "|E|² (dB)")
<<<<<<< HEAD
        lines!(ax_db, theta_deg, 10 .* log10.(I); color = :crimson, linewidth = 2.5)
        vlines!(ax_db, [90]; color = :gray, linestyle = :dot, linewidth = 1.5)
        ylims!(ax_db, CLIP_DB, 10)
=======
        lines!(ax_db, theta_deg, I_db; color = :crimson, linewidth = 2.5)
        vlines!(ax_db, [90]; color = :gray, linestyle = :dot, linewidth = 1.5)
        ylims!(ax_db, -500, 10)
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6
    end
end

# ── main ──────────────────────────────────────────────────────────────────────
println("="^70)
<<<<<<< HEAD
println("Moon near-field angular scan  (D64, N_ANGLES=$N_ANGLES, clip = $(CLIP_DB) dB)")
println("m = $M  (Lunar Sourcebook, ρ = 3.34 g/cm³)")
=======
println("Moon near-field angular scan  (N_ANGLES=$N_ANGLES, no dB floor)")
println("m = $(M_RE) + $(M_IM)im  (Lunar Sourcebook, ρ = 3.34 g/cm³)")
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6
println("Distances above surface: $(DISTANCES_KM) km")
println("="^70)
flush(stdout)

<<<<<<< HEAD
for (freq, label, slug) in FREQS
    println("\n── $label ──")
    res = compute_angular(freq)
=======
for (freq, label, slug, T) in FREQS
    println("\n── $label  [$T] ──")
    res = compute_angular(freq, T)
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6

    # save raw intensity to CSV immediately — survives a Slurm timeout
    csv_path = joinpath(@__DIR__, "..", "figures", "moon_angular_$(slug)_intensity.csv")
    open(csv_path, "w") do io
        println(io, "theta_deg," * join(["I_$(Int(d))km" for d in DISTANCES_KM], ","))
        writedlm(io, hcat(theta_deg, permutedims(res.intensity)), ',')
    end
    println("wrote $csv_path")
    flush(stdout)

    fig = Figure(size = (1400, 950))
    plot_angular!(fig, res, label)
    Label(fig[0, :],
<<<<<<< HEAD
          "Moon near-field |E|² vs angle  ($label, x = $(round(res.x, digits=0)), m = $M)",
=======
          "Moon near-field |E|² vs angle  ($label, x = $(round(res.x, digits=0)), m = $(M_RE)+$(M_IM)im, $T)",
>>>>>>> c3825c77ea0a19a3ab7f061384508735bd05c4d6
          fontsize = 16, halign = :center)
    outpath = joinpath(@__DIR__, "..", "figures", "moon_angular_$(slug).png")
    save(outpath, fig)
    println("wrote $outpath")
    flush(stdout)
end

println("\nAll angular scans complete.")
