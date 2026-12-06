#
# Moon near-field angular scan — precision comparison.
#
# For each frequency, at a single altitude above the lunar surface (200 km), computes the
# near-field |E|² versus angle θ ∈ [0°, 90°] (0° = forward/shadow axis, 90° = limb)
# in FOUR arithmetic types — BigFloat (256-bit, reference), Float128 (~34 digits),
# Double64 (~32 digits), Float64 — and overlays them on the same axes, together
# with the dB difference of Float128, Double64 and Float64 relative to BigFloat.
# One combined figure with a column per frequency is written to
# figures/moon_precision_all_frequencies.pdf (rewritten after each frequency).
#
# Design choices (so the comparison measures arithmetic, not set-up differences):
#   * Identical inputs: x, kr and μ = cos θ are computed ONCE in 256-bit
#     BigFloat, rounded to Float64, and then fed unchanged (exactly) to all
#     four types. m = M_RE + i·M_IM uses the same Float64 literals.
#   * Identical N (default): all four types use the series length that the
#     BigFloat near-field criterion asks for, so truncation is the same and the
#     differences are roundoff/instability only. Set N_POLICY=per_type to give
#     each type its own near_field_nmax instead.
#   * Calls mie_near_field(a, b, kr, μ, φ) directly. This method does NOT clamp N
#     (unlike mie_near_field(x, m, ...), which applies min(N, _default_nmax)).
#   * Intensities are kept as BigFloat so dB differences far below 1e-14 dB are
#     not destroyed by conversion to Float64.
#   * The BigFloat reference is itself checked for convergence in N at a few
#     points (REF_CHECK=1, default).
#
# Run (all frequencies):    julia --project=. --threads=auto scripts/plot_moon_precision_compare.jl
# Run selected frequencies: julia --project=. --threads=auto scripts/plot_moon_precision_compare.jl 0.1 1 10
#                           (arguments are frequencies in MHz)
# Environment overrides:    N_ANGLES (default 100), N_POLICY (common|per_type),
#                           REF_CHECK (1|0)
#
# COST WARNING: every point is an O(N) series, and N ≈ x ≈ 3.6e3 × f[MHz].
# BigFloat at 50–100 MHz (N of a few million) with N_ANGLES points per type
# will be very slow. Run one frequency at a time (see the per-point timings printed).
#

using Pkg
Pkg.instantiate()

using Printf: @printf
using DelimitedFiles
using DoubleFloats
using Quadmath
using CairoMakie

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

const R_MOON  = 1.737e6
const C_LIGHT = 2.99792458e8

# Refractive index: Lunar Sourcebook (Carrier et al. 1991), ρ = 3.34 g/cm³
const M_RE = 2.92
const M_IM = 0.0982

# (frequency [Hz], label, file slug)
const FREQS = [
    (0.1e6, "0.1 MHz", "0p1mhz"),
    (1e6,   "1 MHz",   "1mhz"),
    (10e6,  "10 MHz",  "10mhz"),
    (50e6,  "50 MHz",  "50mhz"),
    (100e6, "100 MHz", "100mhz"),
]

# (type, name). BigFloat first: it is the reference.
const TYPES = [(BigFloat, "BigFloat"), (Float128, "Float128"),
               (Double64, "Double64"), (Float64, "Float64")]

const STYLE = Dict(
    "BigFloat" => (color = (:gray, 0.6), linewidth = 7.0, linestyle = :solid),
    "Float128" => (color = :darkgreen,   linewidth = 4.5, linestyle = :dashdot),
    "Double64" => (color = :royalblue,   linewidth = 3.0, linestyle = :dash),
    "Float64"  => (color = :crimson,     linewidth = 1.5, linestyle = :dot),
)

const DISTANCES_KM = [200.0]                            # above lunar surface (single altitude)
const N_ANGLES     = parse(Int, get(ENV, "N_ANGLES", "100"))
const N_POLICY     = Symbol(get(ENV, "N_POLICY", "common"))
const REF_CHECK    = get(ENV, "REF_CHECK", "1") == "1"

const theta_deg = collect(range(0.0, 90.0; length = N_ANGLES))
# μ = cos θ computed in BigFloat, rounded once to Float64
const MUS = [Float64(cos(BigFloat(t) * BigFloat(π) / 180)) for t in theta_deg]

const POINTS = [(d, t) for d in 1:length(DISTANCES_KM), t in 1:N_ANGLES]

mkpath(joinpath(@__DIR__, "..", "figures"))

# ── helpers ───────────────────────────────────────────────────────────────────
nterms(::Type{T}, x64) where {T} = max(wiscombe_nmax(x64), near_field_nmax(x64, T))

# Exact conversion to BigFloat. Float128 is split into three Float64 pieces
# (3 × 53 bits ≥ 113 bits), so the conversion does not depend on a
# Float128 → BigFloat method being available and loses nothing.
tobig(v) = BigFloat(v)
function tobig(v::Float128)
    isfinite(v) || return BigFloat(Float64(v))
    hi = Float64(v);  r1 = v - Float128(hi)
    mi = Float64(r1); r2 = r1 - Float128(mi)
    lo = Float64(r2)
    return BigFloat(hi) + BigFloat(mi) + BigFloat(lo)
end

todb(v::BigFloat) = (isfinite(v) && v > 0) ? Float64(10 * log10(v)) : NaN

# Difference of the dB scales: dB(I) − dB(I_ref) = 10·log10(I) − 10·log10(I_ref).
# Computed in BigFloat (as 10·log10(I/I_ref)) BEFORE converting to Float64, so
# differences far below 1e-14 dB are not lost to rounding of the dB values.
# Signed: positive = type T is louder than the reference.
function ddb(I::BigFloat, Iref::BigFloat)
    (isfinite(I) && isfinite(Iref) && I > 0 && Iref > 0) || return NaN
    return Float64(10 * log10(I / Iref))
end

# ── one precision, one frequency ──────────────────────────────────────────────
function run_type(::Type{T}, x64::Float64, kr64s::Vector{Float64}, N::Int) where {T <: AbstractFloat}
    M = Complex{T}(T(M_RE), T(M_IM))

    print("    mie_coefficients (N = $N) ... ")
    flush(stdout)
    t0     = time()
    coeffs = mie_coefficients(T(x64), M, N)
    a, b   = coeffs.a, coeffs.b
    @printf "done in %.2f s\n" (time() - t0)
    flush(stdout)

    I = Matrix{BigFloat}(undef, length(DISTANCES_KM), N_ANGLES)

    print("    angular evaluation ($(length(POINTS)) points, $(Threads.nthreads()) threads) ... ")
    flush(stdout)
    t1 = time()
    Threads.@threads for idx in eachindex(POINTS)
        d, t = POINTS[idx]
        Er, Eθ, Eφ = mie_near_field(a, b, T(kr64s[d]), T(MUS[t]), zero(T))
        I[d, t] = tobig(abs2(Er) + abs2(Eθ) + abs2(Eφ))
    end
    el = time() - t1
    @printf "done in %.2f s  (%.4f s/point)\n" el (el / length(POINTS))
    flush(stdout)
    return I
end

# Re-evaluate the BigFloat reference with 50 % more evanescent-tail terms at a
# few angles; returns the worst |ΔdB| in |E|².
function check_reference(x64, kr64s, N, I_bf)
    N2 = N + max(2000, (N - ceil(Int, x64)) ÷ 2)
    c2 = mie_coefficients(BigFloat(x64), Complex{BigFloat}(M_RE, M_IM), N2)
    ts = unique(round.(Int, range(1, N_ANGLES; length = 5)))
    worst = 0.0
    for d in eachindex(kr64s), t in ts
        Er, Eθ, Eφ = mie_near_field(c2.a, c2.b, BigFloat(kr64s[d]), BigFloat(MUS[t]), BigFloat(0))
        I2 = abs2(Er) + abs2(Eθ) + abs2(Eφ)
        worst = max(worst, Float64(abs(10 * log10(I2 / I_bf[d, t]))))
    end
    return worst, N2
end

# ── plotting ──────────────────────────────────────────────────────────────────
# One figure for all frequencies: one column per frequency (single altitude,
# DISTANCES_KM[1]), three rows: |E|² linear, |E|² dB, dB difference vs BigFloat.
# `done` is a vector of (label, x64, res) for the frequencies finished so far.
function plot_all(done)
    d = 1
    h = DISTANCES_KM[d]
    ncol = length(done)
    fig = Figure(size = (450 * ncol + 100, 1200))
    for (c, (label, x64, res)) in enumerate(done)
        ref = res["BigFloat"]
        ax1 = Axis(fig[1, c]; title = "$(label)  (x ≈ $(round(Int, x64)))",
                   xlabel = "angle from forward direction θ (deg)", ylabel = "|E|²")
        ax2 = Axis(fig[2, c]; title = "(dB)",
                   xlabel = "angle from forward direction θ (deg)", ylabel = "|E|² (dB)")
        ax3 = Axis(fig[3, c]; title = "dB difference vs BigFloat",
                   xlabel = "angle from forward direction θ (deg)",
                   ylabel = "dB(type) − dB(BigFloat)  (dB)")
        for (_, name) in TYPES
            I  = res[name][d, :]
            st = STYLE[name]
            lines!(ax1, theta_deg, Float64.(I); label = name, st...)
            lines!(ax2, theta_deg, todb.(I);    label = name, st...)
            name == "BigFloat" && continue
            lines!(ax3, theta_deg, ddb.(I, ref[d, :]); label = name, st...)
        end
        if c == 1
            axislegend(ax2; position = :rb)
            axislegend(ax3; position = :rt)
        end
    end
    Label(fig[0, :],
          "Moon near-field |E|² at $(Int(h)) km above surface — Float64 vs Double64 vs Float128 vs BigFloat  (m = $(M_RE)+$(M_IM)im)",
          fontsize = 16, halign = :center)
    return fig
end

# ── main ──────────────────────────────────────────────────────────────────────
want  = parse.(Float64, ARGS)   # MHz
freqs = isempty(want) ? FREQS : filter(f -> any(w -> isapprox(f[1] / 1e6, w), want), FREQS)

println("="^70)
println("Moon near-field precision comparison  (N_ANGLES=$N_ANGLES, N_POLICY=$N_POLICY)")
println("m = $(M_RE) + $(M_IM)im   Distances above surface: $(DISTANCES_KM) km")
println("="^70)
flush(stdout)

done = Tuple{String, Float64, Dict{String, Matrix{BigFloat}}}[]
ALL_PDF = joinpath(@__DIR__, "..", "figures", "moon_precision_all_frequencies.pdf")

for (hz, label, slug) in freqs
    println("\n── $label ──")
    pi_big = BigFloat(π)
    x64   = Float64(2 * pi_big * BigFloat(R_MOON) * BigFloat(hz) / BigFloat(C_LIGHT))
    kr64s = [Float64(2 * pi_big * BigFloat(R_MOON + h * 1000) * BigFloat(hz) / BigFloat(C_LIGHT))
             for h in DISTANCES_KM]
    println("  x = $(round(x64, digits = 2))")

    N_common = maximum(nterms(T, x64) for (T, _) in TYPES)
    res = Dict{String, Matrix{BigFloat}}()

    for (T, name) in TYPES
        N = N_POLICY == :per_type ? nterms(T, x64) : N_common
        println("  [$name]")
        I = run_type(T, x64, kr64s, N)
        res[name] = I

        # save immediately — survives a Slurm timeout
        csv_path = joinpath(@__DIR__, "..", "figures", "moon_precision_$(slug)_$(name)_intensity.csv")
        open(csv_path, "w") do io
            println(io, "theta_deg," * join(["I_$(Int(h))km" for h in DISTANCES_KM], ","))
            writedlm(io, hcat(theta_deg, permutedims(Float64.(I))), ',')
        end
        println("    wrote $csv_path")
        flush(stdout)

        if name == "BigFloat" && REF_CHECK
            print("    reference convergence check (more terms) ... ")
            flush(stdout)
            worst, N2 = check_reference(x64, kr64s, N, I)
            @printf "max |ΔdB| in |E|² with N → %d: %.3e dB\n" N2 worst
            flush(stdout)
        end
    end

    # summary of errors vs BigFloat
    println("  |dB(type) − dB(BigFloat)| (dB):")
    for (_, name) in TYPES
        name == "BigFloat" && continue
        for (d, h) in enumerate(DISTANCES_KM)
            e = abs.(filter(isfinite, ddb.(res[name][d, :], res["BigFloat"][d, :])))
            isempty(e) && (println("    $name @ $(Int(h)) km: no finite values"); continue)
            sort!(e)
            @printf "    %-8s @ %4d km: median %8.1f dB   max %8.1f dB\n" name Int(h) e[(length(e) + 1) ÷ 2] e[end]
        end
    end

    # combined figure, rewritten after every frequency so partial results survive a timeout
    push!(done, (label, x64, res))
    save(ALL_PDF, plot_all(done))
    println("  wrote $ALL_PDF  ($(length(done)) frequenc$(length(done) == 1 ? "y" : "ies"))")
    flush(stdout)
end

println("\nAll precision-comparison scans complete.")