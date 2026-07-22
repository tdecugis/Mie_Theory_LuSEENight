#
# Moon near-field 2D plots at 100 kHz, 1 MHz, 10 MHz, in D64.
# Shows full plot domain (lit + shadow). Saves per-freq figures plus a
# 3-panel comparison.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf
using DoubleFloats
using CairoMakie

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

const R_MOON = 1.737e6
const C_LIGHT = 2.99792458e8

const FREQS = [(100e3, "100 kHz", "100khz"),
               (1e6,   "1 MHz",   "1mhz"),
               (10e6,  "10 MHz",  "10mhz")]

const NX = 64
const NZ = 64
const PAD = R_MOON * 0.20

function compute_grid(freq_hz::Real)
    lambda = C_LIGHT / freq_hz
    k_d   = Double64(2π) / Double64(lambda)
    x_d   = k_d * Double64(R_MOON)
    m_d   = Complex{Double64}(Double64(2.2), Double64(0.02))

    xs = collect(range(0.0, R_MOON + PAD; length=NX))
    zs = collect(range(-(R_MOON + PAD), R_MOON + PAD; length=NZ))
    intensity = fill(NaN, NX, NZ)
    n_valid = 0
    t0 = time()
    for (i, xv) in enumerate(xs), (j, zv) in enumerate(zs)
        r = sqrt(xv^2 + zv^2)
        if r < R_MOON
            continue
        end
        rD  = sqrt(Double64(xv)^2 + Double64(zv)^2)
        krD = k_d * rD
        muD = Double64(zv) / rD
        Er, Eth, Eph = mie_near_field(x_d, m_d, krD, muD, Double64(0))
        intensity[i, j] = Float64(abs2(Er) + abs2(Eth) + abs2(Eph))
        n_valid += 1
    end
    elapsed = time() - t0
    return (xs=xs, zs=zs, intensity=intensity, n_valid=n_valid, elapsed=elapsed,
            lambda=lambda, x_d=Float64(x_d), freq=freq_hz)
end

function bf_spotcheck(freq_hz, xs, zs, intensity)
    lambda = C_LIGHT / freq_hz
    k_big  = 2 * big(π) / big(lambda)
    x_big  = k_big * big(R_MOON)
    m_big  = Complex{BigFloat}(big"2.2", big"0.02")
    # Pick exact grid points safely outside the moon
    checks = [(NX-1, NZ÷4,    "lit far"),
              (NX-1, NZ÷2,    "outside limb"),
              (NX÷2, 7*NZ÷8,  "deep shadow"),
              (1,    NZ-1,    "near antipode")]
    for (i, j, name) in checks
        xv = xs[i]; zv = zs[j]
        if sqrt(xv^2 + zv^2) < R_MOON; continue; end
        i_d = Float64(intensity[i, j])
        rB  = sqrt(big(xv)^2 + big(zv)^2)
        krB = k_big * rB
        muB = big(zv) / rB
        Er, Eth, Eph = mie_near_field(x_big, m_big, krB, muB, big(0.0))
        i_b = Float64(abs2(Er) + abs2(Eth) + abs2(Eph))
        rel = i_b > 0 ? abs(i_d - i_b)/i_b : NaN
        @printf "  %-15s  (x=%6.0fkm, z=%+7.0fkm)  D64=%.4e  BF=%.4e  rel=%.3e\n" name (xv/1000) (zv/1000) i_d i_b rel
    end
end

function plot_one!(ax, res; clip_dB_lo=-120.0, title="")
    log10I = fill(NaN, size(res.intensity)...)
    floor_val = 10.0^(clip_dB_lo/10)
    for i in eachindex(res.intensity)
        v = res.intensity[i]
        log10I[i] = isnan(v) ? NaN : log10(max(v, floor_val))
    end
    xs_km = res.xs ./ 1000
    zs_km = res.zs ./ 1000
    hm = heatmap!(ax, xs_km, zs_km, log10I;
                  colormap   = :viridis,
                  colorrange = (clip_dB_lo/10, 0.5),
                  nan_color  = RGBAf(0.15, 0.15, 0.15, 1.0))
    theta = range(0, π; length=200)
    moon_x = (R_MOON/1000) .* sin.(theta)
    moon_z = (R_MOON/1000) .* (-cos.(theta))    # cos(0)=1 -> z=-R (lit side)
    lines!(ax, moon_x, moon_z; color=:black, linewidth=1.5)
    ax.aspect = DataAspect()
    ax.title = title
    return hm
end

# --- compute all frequencies -----------------------------------------------
results = []
for (freq, label, slug) in FREQS
    println("\n========  $label  ========")
    res = compute_grid(freq)
    @printf "x = %.1f, lambda = %.3g m\n" res.x_d res.lambda
    @printf "D64: %d valid pixels in %.2f s (%.4f s/pixel)\n" res.n_valid res.elapsed (res.elapsed/max(res.n_valid,1))
    bf_spotcheck(freq, res.xs, res.zs, res.intensity)
    push!(results, (label=label, slug=slug, res=res))
end

# --- per-frequency individual plots ----------------------------------------
for r in results
    fig = Figure(size = (700, 800))
    ax  = Axis(fig[1, 1];
               title  = "|E|² near Moon @ $(r.label)  (x = $(round(r.res.x_d, digits=1)),  m = 2.2+0.02i)",
               xlabel = "x (km, transverse)",
               ylabel = "z (km, along k)")
    hm = plot_one!(ax, r.res; clip_dB_lo=-120.0,
                   title="|E|² near Moon @ $(r.label)  (x = $(round(r.res.x_d, digits=1)))")
    Colorbar(fig[1, 2], hm; label="log₁₀ |E|² / |E₀|²")
    xlims!(ax, 0, (R_MOON+PAD)/1000)
    ylims!(ax, -(R_MOON+PAD)/1000, (R_MOON+PAD)/1000)
    text!(ax, 50, -(R_MOON+PAD)/1000 + 100; text="incident k →",
          align=(:left, :bottom), color=:white, fontsize=14)
    outpath = joinpath(@__DIR__, "..", "figures", "moon_$(r.slug).png")
    mkpath(dirname(outpath))
    save(outpath, fig)
    println("wrote ", outpath)
end

# --- combined 3-panel figure ----------------------------------------------
fig = Figure(size = (1600, 700))
local hm
for (idx, r) in enumerate(results)
    ax = Axis(fig[1, idx];
              xlabel = "x (km)",
              ylabel = idx == 1 ? "z (km)" : "")
    global hm = plot_one!(ax, r.res; clip_dB_lo=-120.0,
                          title="$(r.label)  (x = $(round(r.res.x_d, digits=1)))")
    xlims!(ax, 0, (R_MOON+PAD)/1000)
    ylims!(ax, -(R_MOON+PAD)/1000, (R_MOON+PAD)/1000)
end
Colorbar(fig[1, length(results)+1], hm; label="log₁₀ |E|² / |E₀|²")
Label(fig[0, :],
      "Moon near-field |E|² (m = 2.2+0.02i, regolith-over-basalt), $(NX)×$(NZ), D64",
      fontsize=18, halign=:center)
outpath = joinpath(@__DIR__, "..", "figures", "moon_all_freqs.png")
save(outpath, fig)
println("wrote ", outpath)
