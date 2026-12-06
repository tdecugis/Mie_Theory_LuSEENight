#
# Moon near-field frequency sweep — BigFloat only, threaded over frequency.
# Used to determine scaling law
# For each of 100 frequencies, computes mie_coefficients once and evaluates the
# near field at a single scattering angle and orbital altitude.
#
#   Altitude : 1000 km above the lunar surface
#   Angle    : 30°   (0° = forward/shadow axis, 90° = limb)
#   Freqs    : 100 points, linearly spaced from 1 to 100 MHz
#   Precision: BigFloat, 256-bit (~77 decimal digits)
#
# Outputs (in ../figures):
#   moon_freq_sweep_partial.csv — appended after every point; rerunning resumes from it
#   moon_freq_sweep.csv   — freq_MHz, x, I, I_dB  (complete, sorted; written at the end)
#   moon_freq_sweep.png   — |E|² (dB) and |E|² (linear) vs frequency
#
# Run with:  julia --project=. --threads=auto scripts/plot_moon_freq_sweep.jl
#

using Pkg
Pkg.instantiate()

using Printf: @printf
using CairoMakie

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

const R_MOON  = 1.737e6
const C_LIGHT = 2.99792458e8

# Refractive index: Lunar Sourcebook (Carrier et al. 1991), ρ = 3.34 g/cm³
const M_RE = 2.92
const M_IM = 0.0982

const ANGLE_DEG   = 30.0
const ALTITUDE_KM = 1000.0
const N_FREQS     = 100
const FREQS_MHZ   = collect(range(1.0, 100.0; length = N_FREQS))

mkpath(joinpath(@__DIR__, "..", "figures"))

const print_lock = ReentrantLock()

# ── single-frequency computation ──────────────────────────────────────────────
function compute_point(freq_hz::Float64)
    T   = BigFloat
    π_T = T(π)

    λ   = T(C_LIGHT) / T(freq_hz)
    k   = 2 * π_T / λ
    x   = k * T(R_MOON)
    M_T = Complex{T}(T(M_RE), T(M_IM))
    r   = T(R_MOON) + T(ALTITUDE_KM) * 1000
    kr  = k * r
    mu  = cos(T(ANGLE_DEG) * π_T / 180)

    coeffs = mie_coefficients(x, M_T)
    a, b   = coeffs.a, coeffs.b

    Er, Eθ, Eφ = mie_near_field(a, b, kr, mu, T(0))
    I = abs2(Er) + abs2(Eθ) + abs2(Eφ)

    # dB taken in BigFloat so values below the Float64 range don't underflow to 0
    I_db = I > 0 ? Float64(10 * log10(I)) : NaN

    return (x = Float64(x), I = Float64(I), db = I_db, N = length(a))
end

# ── main ──────────────────────────────────────────────────────────────────────
println("="^70)
println("Moon near-field frequency sweep  (BigFloat, 256-bit)")
println("m = $(M_RE) + $(M_IM)im  (Lunar Sourcebook, ρ = 3.34 g/cm³)")
println("Altitude: $(ALTITUDE_KM) km   Angle: $(ANGLE_DEG)°")
@printf "Frequencies: %d points, %.1f–%.1f MHz   threads = %d\n" N_FREQS FREQS_MHZ[1] FREQS_MHZ[end] Threads.nthreads()
println("="^70)
flush(stdout)

partial_path = joinpath(@__DIR__, "..", "figures", "moon_freq_sweep_partial.csv")

xs   = fill(NaN, N_FREQS)
Is   = fill(NaN, N_FREQS)
dbs  = fill(NaN, N_FREQS)
have = falses(N_FREQS)

# ── resume: reload any points saved by a previous (killed) run ────────────────
if isfile(partial_path)
    for ln in Iterators.drop(eachline(partial_path), 1)
        p = split(ln, ",")
        length(p) == 4 || continue
        f = tryparse(Float64, p[1])
        f === nothing && continue
        i = findfirst(==(f), FREQS_MHZ)
        i === nothing && continue
        xs[i]  = parse(Float64, p[2])
        Is[i]  = parse(Float64, p[3])
        dbs[i] = parse(Float64, p[4])
        have[i] = true
    end
    println("Resumed: $(count(have)) of $N_FREQS points already in $partial_path")
else
    open(partial_path, "w") do io
        println(io, "freq_MHz,x,I,I_dB")
    end
end

# Highest frequency first: the biggest (slowest, most memory-hungry) points start
# immediately, so a memory problem shows up in minutes rather than hours, and the
# threads stay busy to the end instead of one thread finishing a big point alone.
todo = [i for i in sortperm(FREQS_MHZ; rev = true) if !have[i]]
println("$(length(todo)) points to compute")
flush(stdout)

# Return memory between points. BigFloat data is GC-managed, but Julia's GC is lazy
# and glibc rarely hands freed memory back to the OS, so RSS keeps climbing across
# frequencies. A full GC plus malloc_trim releases it.
function free_memory!()
    GC.gc()
    if Sys.islinux()
        try
            ccall(:malloc_trim, Cint, (Cint,), 0)
        catch
        end
    end
    return nothing
end

t0   = time()
done = Threads.Atomic{Int}(0)

# dynamic scheduling: threads pull the next point as they free up
Threads.@threads :dynamic for j in eachindex(todo)
    i   = todo[j]
    res = compute_point(FREQS_MHZ[i] * 1e6)
    xs[i], Is[i], dbs[i] = res.x, res.I, res.db
    n = Threads.atomic_add!(done, 1) + 1
    lock(print_lock) do
        # save immediately so a kill/timeout loses at most the in-flight points
        open(partial_path, "a") do io
            println(io, join([FREQS_MHZ[i], res.x, res.I, res.db], ","))
        end
        @printf "  [%3d/%d] %7.2f MHz  x = %9.1f  N = %8d  |E|² = %10.3f dB  peak RSS = %.1f GiB\n" n length(todo) FREQS_MHZ[i] res.x res.N res.db (Sys.maxrss() / 2^30)
        flush(stdout)
    end
    free_memory!()
end
@printf "\nAll %d new frequencies done in %.2f s\n" length(todo) (time() - t0)

# ── CSV ───────────────────────────────────────────────────────────────────────
csv_path = joinpath(@__DIR__, "..", "figures", "moon_freq_sweep.csv")
open(csv_path, "w") do io
    println(io, "freq_MHz,x,I,I_dB")
    for i in 1:N_FREQS
        println(io, join([FREQS_MHZ[i], xs[i], Is[i], dbs[i]], ","))
    end
end
println("wrote $csv_path")

# ── plot ──────────────────────────────────────────────────────────────────────
fig = Figure(size = (1000, 800))
Label(fig[0, 1],
      "Moon near-field |E|² vs frequency  ($(Int(ALTITUDE_KM)) km altitude, θ = $(Int(ANGLE_DEG))°, m = $(M_RE)+$(M_IM)im, BigFloat)",
      fontsize = 16, halign = :center)

ax_db = Axis(fig[1, 1]; xlabel = "frequency (MHz)", ylabel = "|E|² (dB)")
lines!(ax_db, FREQS_MHZ, dbs; color = :crimson, linewidth = 2.5)

ax_lin = Axis(fig[2, 1]; xlabel = "frequency (MHz)", ylabel = "|E|²")
lines!(ax_lin, FREQS_MHZ, Is; color = :royalblue, linewidth = 2.5)

outpath = joinpath(@__DIR__, "..", "figures", "moon_freq_sweep.png")
save(outpath, fig)
println("wrote $outpath")

println("\nFrequency sweep complete.")
