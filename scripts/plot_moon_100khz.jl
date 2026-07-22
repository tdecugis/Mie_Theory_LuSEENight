#
# Moon near-field 2D plot at 100 kHz, D64.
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
const FREQ = 100e3
const LAMBDA = C_LIGHT / FREQ

const k_d   = Double64(2π) / Double64(LAMBDA)
const X_D64 = k_d * Double64(R_MOON)
const M_D64 = Complex{Double64}(Double64(2.2), Double64(0.02))

const k_big = 2 * big(π) / big(LAMBDA)
const X_BIG = k_big * big(R_MOON)
const M_BIG = Complex{BigFloat}(big"2.2", big"0.02")

println("Moon @ 100 kHz: lambda = $LAMBDA m,  x = ", round(Float64(X_D64), digits=2))

const NX = 64
const NZ = 64
const PAD = R_MOON * 0.20

xs = collect(range(0.0, R_MOON + PAD; length=NX))
zs = collect(range(-(R_MOON + PAD), R_MOON + PAD; length=NZ))   # full Z extent: lit + shadow

function compute_grid(xs, zs)
    intensity = fill(NaN, length(xs), length(zs))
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
        Er, Eth, Eph = mie_near_field(X_D64, M_D64, krD, muD, Double64(0))
        intensity[i, j] = Float64(abs2(Er) + abs2(Eth) + abs2(Eph))
        n_valid += 1
    end
    elapsed = time() - t0
    return intensity, n_valid, elapsed
end

intensity, n_valid, elapsed = compute_grid(xs, zs)
@printf "D64: %d valid pixels in %.2f s (%.3f s/pixel)\n" n_valid elapsed (elapsed/max(n_valid,1))

# BF spot-checks
println("BF-256 spot-checks:")
# Spot-check at exact grid points so D64 vs BF is at the same physical location.
checks_idx = [(NX÷2, NZ÷4,    "lit hemisphere"),
              (NX-2, NZ÷2,    "outside limb"),
              (NX÷3, 3*NZ÷4,  "penumbra"),
              (1,    NZ-1,    "near antipode")]
for (i, j, name) in checks_idx
    xv = xs[i]; zv = zs[j]
    if sqrt(xv^2 + zv^2) < R_MOON; continue; end
    i_d = Float64(intensity[i, j])
    rB = sqrt(big(xv)^2 + big(zv)^2)
    krB = k_big * rB
    muB = big(zv) / rB
    Er, Eth, Eph = mie_near_field(X_BIG, M_BIG, krB, muB, big(0.0))
    i_b = Float64(abs2(Er) + abs2(Eth) + abs2(Eph))
    rel = i_b > 0 ? abs(i_d - i_b)/i_b : NaN
    @printf "  %-18s  (x=%6.0fkm, z=%+7.0fkm)  D64=%.4e  BF=%.4e  rel=%.3e\n" name (xv/1000) (zv/1000) i_d i_b rel
end

# Plot
log10I = fill(NaN, size(intensity)...)
for i in eachindex(intensity)
    v = intensity[i]
    log10I[i] = isnan(v) ? NaN : log10(max(v, 1e-12))
end

fig = Figure(size = (800, 800))
ax = Axis(fig[1, 1];
          title  = "|E|² near Moon @ 100 kHz  (x = $(round(Float64(X_D64), digits=1)),  m = 2.2+0.02i)",
          xlabel = "x (km, transverse)",
          ylabel = "z (km, along k)",
          aspect = DataAspect())

xs_km = xs ./ 1000
zs_km = zs ./ 1000

hm = heatmap!(ax, xs_km, zs_km, log10I;
              colormap   = :viridis,
              colorrange = (-12, 0.5),
              nan_color  = RGBAf(0.15, 0.15, 0.15, 1.0))
Colorbar(fig[1, 2], hm; label="log₁₀ |E|² / |E₀|²")

theta = range(-π/2, π/2; length=200)
moon_x = (R_MOON/1000) .* abs.(sin.(theta))
moon_z = (R_MOON/1000) .* cos.(theta) .* sign.(theta)
# full quarter-arc, lit-side and shadow-side
theta_full = range(0, π; length=200)
moon_x_full = (R_MOON/1000) .* sin.(theta_full)
moon_z_full = (R_MOON/1000) .* cos.(theta_full) .* (-1)   # cos(0)=1 -> z=-R (lit)
lines!(ax, moon_x_full, moon_z_full; color=:black, linewidth=2)

xlims!(ax, 0, (R_MOON+PAD)/1000)
ylims!(ax, -(R_MOON+PAD)/1000, (R_MOON+PAD)/1000)

# Annotations
text!(ax, 50, -(R_MOON+PAD)/1000 + 100; text="incident k →", align=(:left, :bottom), color=:white, fontsize=14)

outpath = joinpath(@__DIR__, "..", "figures", "moon_100khz.png")
mkpath(dirname(outpath))
save(outpath, fig)
println("wrote ", outpath)
