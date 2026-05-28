using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using CairoMakie
using DoubleFloats: Double64

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

# ---------------------------------------------------------------------------
# Original Float64-only diagnostic: |ψ_n χ_n' − ψ_n' χ_n + 1| vs n, for a few
# size parameters x. Bohren-Huffman convention (χ_n = -x·y_n) gives the
# Wronskian identity ψ_n(x)·χ_n'(x) − ψ_n'(x)·χ_n(x) = -1, so the residual
# above measures combined recurrence + roundoff error in the Riccati-Bessel
# pair and their derivatives.
# ---------------------------------------------------------------------------

const CASES = [
    (x = 10.0,   label = "x = 10",   N = 50),
    (x = 100.0,  label = "x = 100",  N = 200),
    (x = 1e4,    label = "x = 1e4",  N = 15_000),
    (x = 1e6,    label = "x = 1e6",  N = 1_200_000),  # memory-conscious for large x
]

# Log-spaced subsample of indices 1..M, returning at most `maxpts` unique indices.
function logspaced_indices(M::Integer, maxpts::Integer)
    M <= maxpts && return collect(1:M)
    raw = exp.(range(log(1.0), log(float(M)); length = maxpts))
    idx = unique(clamp.(round.(Int, raw), 1, M))
    return idx
end

fig = Figure(size = (800, 500))
ax = Axis(fig[1, 1];
    title = "Wronskian error vs recurrence order (forward Riccati-Bessel, Float64)",
    xlabel = "order n",
    ylabel = "|ψ_n χ_n' − ψ_n' χ_n + 1|",
    xscale = log10,
    yscale = log10,
    limits = (nothing, (1e-18, 1e10)),
)

palette = Makie.wong_colors()

for (i, c) in enumerate(CASES)
    x = c.x
    N = c.N
    res = riccati_bessel(x, N)

    W = res.psi .* res.chi_prime .- res.psi_prime .* res.chi
    err = max.(abs.(W .+ 1.0), eps(Float64))

    M = length(err)
    idx = logspaced_indices(M, 2000)
    ns = idx .- 1                      # order n corresponds to index n+1
    ns_plot = max.(ns, 1)              # shift n=0 to 1 for log x-axis

    color = palette[mod1(i, length(palette))]
    lines!(ax, ns_plot, err[idx]; label = c.label, color = color)
    vlines!(ax, [x]; color = color, linestyle = :dash, linewidth = 1)
end

axislegend(ax; position = :lt)

outdir = joinpath(@__DIR__, "..", "figures")
mkpath(outdir)
outpath = abspath(joinpath(outdir, "wronskian_error.png"))
save(outpath, fig)
println(outpath)

# ---------------------------------------------------------------------------
# Float64 vs Double64 comparison at fixed x, sweeping n well past the
# type-dependent truncation N. Tests whether the recently-added type-keyed
# truncation criteria (precision_nmax(x, T)) actually buy real precision in
# higher-precision types — i.e. does the Wronskian residual track eps(T)?
# ---------------------------------------------------------------------------

const X_CMP = 100.0          # representative size parameter
const N_F64 = precision_nmax(X_CMP, Float64)
const N_D64 = precision_nmax(X_CMP, Double64)
# Sweep well past the Double64-justified N to see the floor break down.
const N_MAX = max(2 * N_D64, N_D64 + 20)

println("\nx = $X_CMP")
println("  precision_nmax(x, Float64)  = $N_F64")
println("  precision_nmax(x, Double64) = $N_D64")
println("  sweeping n = 0..$N_MAX")

# Float64 sweep.
res_f64 = riccati_bessel(X_CMP, N_MAX)
W_f64   = res_f64.psi .* res_f64.chi_prime .- res_f64.psi_prime .* res_f64.chi
err_f64 = max.(abs.(W_f64 .+ 1.0), eps(Float64) * 1e-2)  # tiny floor for log

# Double64 sweep. Cast residual to Float64 only for plotting (still on log axis).
xd = Double64(X_CMP)
res_d64 = riccati_bessel(xd, N_MAX)
W_d64   = res_d64.psi .* res_d64.chi_prime .- res_d64.psi_prime .* res_d64.chi
err_d64_dd = abs.(W_d64 .+ Double64(1))
# Floor at half eps(Double64) so the log scale doesn't crash on zeros.
floor_d64 = Float64(eps(Double64)) * 1e-2
err_d64 = max.(Float64.(err_d64_dd), floor_d64)

# Subsample for plotting.
M    = N_MAX + 1
idx  = logspaced_indices(M, 3000)
ns   = idx .- 1
ns_p = max.(ns, 1)

fig2 = Figure(size = (900, 560))
ax2  = Axis(fig2[1, 1];
    title  = "Riccati-Bessel Wronskian residual: Float64 vs Double64 at x = $X_CMP",
    xlabel = "order n",
    ylabel = "|ψ_n χ_n' − ψ_n' χ_n + 1|",
    xscale = log10,
    yscale = log10,
    limits = (nothing, (1e-34, 1e10)),
)

# Roundoff-floor reference lines.
hlines!(ax2, [eps(Float64)];
    color = :gray60, linestyle = :dot, linewidth = 1.2,
    label = "eps(Float64) ≈ $(round(eps(Float64); sigdigits = 2))")
hlines!(ax2, [Float64(eps(Double64))];
    color = :gray30, linestyle = :dot, linewidth = 1.2,
    label = "eps(Double64) ≈ 4.9e-32")

# Type-dependent truncation Ns.
vlines!(ax2, [Float64(N_F64)];
    color = palette[1], linestyle = :dash, linewidth = 1.2,
    label = "precision_nmax(x, Float64) = $N_F64")
vlines!(ax2, [Float64(N_D64)];
    color = palette[2], linestyle = :dash, linewidth = 1.2,
    label = "precision_nmax(x, Double64) = $N_D64")

# x-marker (transition between stable/unstable forward recurrence regimes).
vlines!(ax2, [X_CMP];
    color = :black, linestyle = :dashdot, linewidth = 1.0,
    label = "n = x = $(Int(X_CMP))")

lines!(ax2, ns_p, err_f64[idx];
    color = palette[1], linewidth = 1.8, label = "Float64")
lines!(ax2, ns_p, err_d64[idx];
    color = palette[2], linewidth = 1.8, label = "Double64")

axislegend(ax2; position = :lt, framevisible = true, labelsize = 10)

outpath2 = abspath(joinpath(outdir, "wronskian_error_double64.png"))
save(outpath2, fig2)
println(outpath2)

# Quick numeric summary printed to stdout.
function summary_at(label, err, n)
    i = n + 1
    if 1 ≤ i ≤ length(err)
        println("  $label  n = $(rpad(string(n), 6))  |residual+1| = $(round(err[i]; sigdigits = 3))")
    end
end
println("\nResidual snapshots (Float64):")
for n in (10, X_CMP isa Real ? Int(X_CMP) : 100, N_F64, N_D64, N_MAX)
    summary_at("F64 ", err_f64, n)
end
println("\nResidual snapshots (Double64):")
for n in (10, X_CMP isa Real ? Int(X_CMP) : 100, N_F64, N_D64, N_MAX)
    summary_at("D64 ", err_d64, n)
end
