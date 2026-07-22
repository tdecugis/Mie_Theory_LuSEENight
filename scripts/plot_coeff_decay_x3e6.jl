#
# Mie coefficient decay at x = 3e6 (Moon at ~82 MHz, Float64).
# Shows |a_n| and |b_n| vs order n:
#   Left panel  — full range, every stride-th point (envelope view)
#   Right panel — transition tail around n ≈ x, at full resolution
#
# Purpose: check where the series actually converges under Float64 and whether
# a noise floor is visible before the physical decay.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using CairoMakie
include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

const X   = 3e6
const M   = 2.92 + 0.0982im        # regolith refractive index
const N_wisc = wiscombe_nmax(X)
const N      = precision_nmax(X, Float64)   # larger buffer needed for high |m|
const EPS = eps(Float64)           # ~2.2e-16
const FLOOR = 5e-17                # plot floor, one decade below ε_mach

println("x = $X,  m = $M")
println("wiscombe_nmax  = $N_wisc  (buffer = $(N_wisc - round(Int,X)))")
println("precision_nmax = $N       (buffer = $(N - round(Int,X)))")
println()
print("Computing Mie coefficients ... ")
flush(stdout)
t0 = time()
coeffs = mie_coefficients(X, M, N)
elapsed = time() - t0
println("done in $(round(elapsed; digits=2)) s")

a_abs = abs.(coeffs.a)
b_abs = abs.(coeffs.b)

# ── figure ─────────────────────────────────────────────────────────────────
fig = Figure(size = (1400, 560))

Label(fig[0, :],
    "Mie coefficient decay  (x = 3×10⁶, m = 2.92+0.0982i, Float64)  N_wisc=$N_wisc  N_prec=$N",
    fontsize = 16, halign = :center)

# ── left panel: full range, subsampled ─────────────────────────────────────
stride = max(1, N ÷ 4_000)
ns_sub = 1:stride:N
ax1 = Axis(fig[1, 1];
    xlabel      = "order n",
    ylabel      = "|a_n|, |b_n|",
    title       = "Full range (1 : $stride : $N)",
    yscale      = log10,
    yminorticksvisible = true,
    yminorgridvisible  = true)

lines!(ax1, Float64.(ns_sub), max.(a_abs[ns_sub], FLOOR);
       label = "|a_n|", color = :steelblue, linewidth = 0.6)
lines!(ax1, Float64.(ns_sub), max.(b_abs[ns_sub], FLOOR);
       label = "|b_n|", color = :firebrick, linewidth = 0.6, linestyle = :dash)
hlines!(ax1, [EPS];    linestyle = :dot,   color = :black, label = "ε_mach (Float64)")
hlines!(ax1, [1e-14];  linestyle = :dashdot, color = :gray, label = "10⁻¹⁴ (Wiscombe target)")
axislegend(ax1; position = :lb, labelsize = 12)
ylims!(ax1, FLOOR * 0.5, 2.0)
xlims!(ax1, 0, Float64(N))

# ── right panel: tail at full resolution ───────────────────────────────────
tail_width = min(N, max(2000, N - round(Int, X) + 1000))
tail_start = N - tail_width + 1
ns_tail    = tail_start:N

ax2 = Axis(fig[1, 2];
    xlabel      = "order n",
    ylabel      = "|a_n|, |b_n|",
    title       = "Transition tail (n = $(tail_start) … $(N))",
    yscale      = log10,
    yminorticksvisible = true,
    yminorgridvisible  = true)

lines!(ax2, Float64.(ns_tail), max.(a_abs[ns_tail], FLOOR);
       label = "|a_n|", color = :steelblue, linewidth = 1.0)
lines!(ax2, Float64.(ns_tail), max.(b_abs[ns_tail], FLOOR);
       label = "|b_n|", color = :firebrick, linewidth = 1.0, linestyle = :dash)
vlines!(ax2, [Float64(round(Int, X))];
        linestyle = :dot, color = :black, label = "n = x")
vlines!(ax2, [Float64(N_wisc)];
        linestyle = :dash, color = :orange, label = "N_wiscombe")
hlines!(ax2, [EPS];    linestyle = :dot,   color = :black)
hlines!(ax2, [1e-14];  linestyle = :dashdot, color = :gray)
axislegend(ax2; position = :lb, labelsize = 12)
ylims!(ax2, FLOOR * 0.5, 2.0)
xlims!(ax2, Float64(tail_start), Float64(N))

# ── save ───────────────────────────────────────────────────────────────────
outpath = joinpath(@__DIR__, "..", "figures", "mie_coeff_decay_x3e6.png")
save(outpath, fig)
println("Saved → $outpath")

# ── quick statistics ────────────────────────────────────────────────────────
n_above_1e14 = count(n -> a_abs[n] + b_abs[n] > 1e-14, 1:N)
n_above_eps  = count(n -> a_abs[n] + b_abs[n] > EPS,   1:N)
println()
println("Terms with |a_n| + |b_n| > 1e-14 : $n_above_1e14  (Wiscombe threshold)")
println("Terms with |a_n| + |b_n| > ε_mach: $n_above_eps")
println("N_wiscombe − significant terms   : $(N - n_above_1e14) padding terms")
