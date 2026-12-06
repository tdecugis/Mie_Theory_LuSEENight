#
# Moon near-field quick scan — BigFloat only, coefficient-cached.
#
# For each frequency, computes mie_coefficients once, then evaluates the
# near field at a handful of scattering angles at a single orbital altitude.
#
#   Altitude : 1000 km above the lunar surface
#   Angles   : 90°, 60°, 45°, 30°, 15°   (0° = forward/shadow axis, 90° = limb)
#   Freqs    : 1, 25, 50, 75, 100 MHz
#   Precision: BigFloat, 256-bit (~77 decimal digits) for everything
#
# Outputs (in ../figures):
#   moon_angular_quick.csv   — freq, angle, |E|², |E|² in dB
#   moon_angular_quick.png   — |E|² (dB) vs angle, one curve per frequency
#
# Run with:  julia --threads=auto scripts/quick_angles_calculation.jl
#

using Pkg
Pkg.instantiate()

using Printf: @printf
using DelimitedFiles
using CairoMakie

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

const R_MOON  = 1.737e6
const C_LIGHT = 2.99792458e8

# Refractive index: Lunar Sourcebook (Carrier et al. 1991), ρ = 3.34 g/cm³
const M_RE = 2.92
const M_IM = 0.0982

const FREQS_MHZ = [75.0, 100.0]
const ANGLES_DEG = [90.0, 60.0, 45.0, 30.0, 15.0]
const ALTITUDE_KM = 1000.0

mkpath(joinpath(@__DIR__, "..", "figures"))

# ── per-frequency computation ─────────────────────────────────────────────────
function compute_angles(freq_hz::Float64)
    T   = BigFloat
    π_T = T(π)

    λ   = T(C_LIGHT) / T(freq_hz)
    k   = 2 * π_T / λ
    x   = k * T(R_MOON)
    M_T = Complex{T}(T(M_RE), T(M_IM))
    r   = T(R_MOON) + T(ALTITUDE_KM) * 1000
    kr  = k * r

    @printf "  x = %.1f,  threads = %d\n" Float64(x) Threads.nthreads()
    flush(stdout)

    print("  mie_coefficients ... ")
    flush(stdout)
    t0     = time()
    coeffs = mie_coefficients(x, M_T)
    a, b   = coeffs.a, coeffs.b
    @printf "done in %.2f s  (N = %d)\n" (time() - t0) length(a)
    flush(stdout)

    n_ang     = length(ANGLES_DEG)
    intensity = Vector{Float64}(undef, n_ang)   # |E|² as Float64
    intens_db = Vector{Float64}(undef, n_ang)   # 10·log10|E|², computed in BigFloat

    print("  angular evaluation ... ")
    flush(stdout)
    t1 = time()
    Threads.@threads for i in 1:n_ang
        mu = cos(T(ANGLES_DEG[i]) * π_T / 180)
        Er, Eθ, Eφ = mie_near_field(a, b, kr, mu, T(0))
        I = abs2(Er) + abs2(Eθ) + abs2(Eφ)
        intensity[i] = Float64(I)
        # dB taken in BigFloat so values below the Float64 range don't underflow to 0
        intens_db[i] = I > 0 ? Float64(10 * log10(I)) : NaN
    end
    @printf "done in %.2f s\n" (time() - t1)
    flush(stdout)

    return (intensity = intensity, db = intens_db, x = Float64(x), freq = freq_hz)
end

# ── main ──────────────────────────────────────────────────────────────────────
println("="^70)
println("Moon near-field quick scan  (BigFloat, 256-bit)")
println("m = $(M_RE) + $(M_IM)im  (Lunar Sourcebook, ρ = 3.34 g/cm³)")
println("Altitude: $(ALTITUDE_KM) km   Angles: $(ANGLES_DEG)°")
println("Frequencies: $(FREQS_MHZ) MHz")
println("="^70)
flush(stdout)

results = Dict{Float64, Any}()

for f_mhz in FREQS_MHZ
    println("\n── $(f_mhz) MHz ──")
    results[f_mhz] = compute_angles(f_mhz * 1e6)
end

# ── CSV ───────────────────────────────────────────────────────────────────────
csv_path = joinpath(@__DIR__, "..", "figures", "moon_angular_quick.csv")
open(csv_path, "w") do io
    println(io, "freq_MHz,theta_deg,x,I,I_dB")
    for f_mhz in FREQS_MHZ, (i, θ) in enumerate(ANGLES_DEG)
        res = results[f_mhz]
        println(io, join([f_mhz, θ, res.x, res.intensity[i], res.db[i]], ","))
    end
end
println("\nwrote $csv_path")

# ── summary table ─────────────────────────────────────────────────────────────
println("\n|E|² (dB) at $(ALTITUDE_KM) km altitude")
@printf "%10s" "f \\ θ"
for θ in ANGLES_DEG
    @printf "%12s" "$(Int(θ))°"
end
println()
for f_mhz in FREQS_MHZ
    @printf "%7.0f MHz" f_mhz
    for v in results[f_mhz].db
        @printf "%12.2f" v
    end
    println()
end

# ── plot ──────────────────────────────────────────────────────────────────────
fig = Figure(size = (900, 600))
ax = Axis(fig[1, 1];
    title  = "Moon near-field |E|² vs angle  ($(Int(ALTITUDE_KM)) km altitude, m = $(M_RE)+$(M_IM)im, BigFloat)",
    xlabel = "angle from forward direction θ (deg)",
    ylabel = "|E|² (dB)",
    xticks = sort(ANGLES_DEG))

for f_mhz in FREQS_MHZ
    res  = results[f_mhz]
    perm = sortperm(ANGLES_DEG)
    scatterlines!(ax, ANGLES_DEG[perm], res.db[perm];
        linewidth = 2.5, markersize = 10, label = "$(f_mhz) MHz")
end
axislegend(ax; position = :rb)

outpath = joinpath(@__DIR__, "..", "figures", "moon_angular_quick.png")
save(outpath, fig)
println("wrote $outpath")

println("\nQuick angular scan complete.")