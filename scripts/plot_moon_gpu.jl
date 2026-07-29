#!/usr/bin/env julia

# Recreate the 10 MHz lunar shadow map with the adaptive MultiFloats GPU path.
#
# Usage:
#   julia --project=. scripts/plot_moon_gpu.jl [NX] [NZ]
#
# The defaults produce a 160×240 map. Points inside the Moon are masked, so
# only the exterior points are sent to the accelerator.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using CUDA
using CairoMakie
using Printf: @printf, @sprintf

using Mie

const R_MOON = big"1737000"
const C_LIGHT = big"299792458"
const FREQUENCY = big"10000000"
const REFRACTIVE_INDEX =
    Complex{BigFloat}(big"2.2", big"0.02")
const PAD_FRACTION = big"0.20"
const CLIP_DB = -250.0

const NX = parse(Int, get(ARGS, 1, "160"))
const NZ = parse(Int, get(ARGS, 2, "240"))

NX ≥ 2 || throw(ArgumentError("NX must be at least 2"))
NZ ≥ 2 || throw(ArgumentError("NZ must be at least 2"))

function observation_grid(k)
    extent = R_MOON * (1 + PAD_FRACTION)
    xs = collect(range(big"0", extent; length = NX))
    zs = collect(range(-extent, extent; length = NZ))
    kr = BigFloat[]
    μ = BigFloat[]
    φ = BigFloat[]
    pixels = CartesianIndex{2}[]

    sizehint!(kr, NX * NZ ÷ 2)
    sizehint!(μ, NX * NZ ÷ 2)
    sizehint!(φ, NX * NZ ÷ 2)
    sizehint!(pixels, NX * NZ ÷ 2)

    for j in eachindex(zs), i in eachindex(xs)
        r = hypot(xs[i], zs[j])
        r < R_MOON && continue
        push!(kr, k * r)
        push!(μ, zs[j] / r)
        push!(φ, big"0")
        push!(pixels, CartesianIndex(i, j))
    end
    return (; xs, zs, kr, μ, φ, pixels)
end

function compute_map()
    k = 2big(π) * FREQUENCY / C_LIGHT
    x = k * R_MOON

    @printf("NVIDIA device: %s\n", CUDA.name(CUDA.device()))
    @printf("10 MHz lunar size parameter: %.3f\n", Float64(x))

    coefficient_seconds = @elapsed coeffs =
        mie_coefficients(x, REFRACTIVE_INDEX)
    @printf(
        "coefficients: %d orders in %.3f s\n",
        length(coeffs.a),
        coefficient_seconds,
    )

    grid = observation_grid(k)
    @printf(
        "grid: %d×%d, %d exterior points\n",
        NX,
        NZ,
        length(grid.kr),
    )

    plan_seconds = @elapsed plan = mie_gpu_plan(
        CUDABackend(),
        coeffs.a,
        coeffs.b;
        precision = :adaptive,
        x,
    )
    @printf("GPU plan: %.3f s\n", plan_seconds)

    # Compile both arithmetic widths using one ordinary and one shadow point.
    warm_kr = BigFloat[big"1.2" * x, big"1.2" * x]
    warm_μ = BigFloat[big"-0.5", big"0.99"]
    warm_φ = BigFloat[0, 0]
    compile_seconds = @elapsed mie_near_field_gpu(
        plan,
        warm_kr,
        warm_μ,
        warm_φ,
    )
    CUDA.synchronize()
    @printf("first-kernel compilation: %.3f s\n", compile_seconds)

    field_seconds = @elapsed field = mie_near_field_gpu(
        plan,
        grid.kr,
        grid.μ,
        grid.φ,
    )
    CUDA.synchronize()
    @printf(
        "field: %.3f s (%.1f exterior points/s)\n",
        field_seconds,
        length(grid.kr) / field_seconds,
    )

    Er = Array(field.Er)
    Eθ = Array(field.Eθ)
    Eφ = Array(field.Eφ)
    intensity = fill(NaN32, NX, NZ)
    for q in eachindex(grid.pixels)
        intensity[grid.pixels[q]] =
            abs2(Er[q]) + abs2(Eθ[q]) + abs2(Eφ[q])
    end

    return (;
        x,
        xs = Float64.(grid.xs),
        zs = Float64.(grid.zs),
        intensity,
        orders = length(coeffs.a),
        coefficient_seconds,
        plan_seconds,
        compile_seconds,
        field_seconds,
        exterior_points = length(grid.kr),
    )
end

function render_map(result)
    db = map(result.intensity) do value
        isnan(value) ? NaN32 :
        Float32(max(CLIP_DB, 10log10(Float64(value))))
    end

    xs_km = result.xs ./ 1000
    zs_km = result.zs ./ 1000
    extent_km = Float64(R_MOON * (1 + PAD_FRACTION) / 1000)
    moon_radius_km = Float64(R_MOON / 1000)

    fig = Figure(size = (980, 1180))
    ax = Axis(
        fig[1, 1];
        title = "10 MHz lunar radio shadow — adaptive GPU MultiFloats",
        subtitle = "x = $(round(Float64(result.x), digits = 1)), " *
                   "m = 2.2 + 0.02i, $(NX)×$(NZ)",
        xlabel = "transverse distance (km)",
        ylabel = "distance along propagation (km)",
        aspect = DataAspect(),
    )

    hm = heatmap!(
        ax,
        xs_km,
        zs_km,
        db;
        colormap = :viridis,
        colorrange = (CLIP_DB, 5),
        nan_color = RGBAf(0.10, 0.10, 0.11, 1),
    )

    θ = range(0, π; length = 600)
    moon_x = moon_radius_km .* sin.(θ)
    moon_z = -moon_radius_km .* cos.(θ)
    lines!(ax, moon_x, moon_z; color = :white, linewidth = 1.5)

    # Geometrical-optics shadow boundary for orientation.
    lines!(
        ax,
        fill(moon_radius_km, 2),
        [0, extent_km];
        color = (:white, 0.55),
        linewidth = 1,
        linestyle = :dash,
    )

    text!(
        ax,
        80,
        -extent_km + 100;
        text = "incident wave ↑",
        color = :white,
        align = (:left, :bottom),
        fontsize = 16,
    )

    xlims!(ax, 0, extent_km)
    ylims!(ax, -extent_km, extent_km)
    Colorbar(
        fig[1, 2],
        hm;
        label = "field intensity, 10 log₁₀(|E|²/|E₀|²)  [dB]",
        ticks = -250:50:0,
    )
    Label(
        fig[2, 1:2],
        @sprintf(
            "%d exterior points · %d Mie orders · %.2f s steady GPU evaluation",
            result.exterior_points,
            result.orders,
            result.field_seconds,
        );
        color = :gray35,
        fontsize = 14,
    )

    output = joinpath(@__DIR__, "..", "figures", "moon_10mhz_gpu.png")
    save(output, fig; px_per_unit = 2)
    return output
end

setprecision(BigFloat, 128) do
    result = compute_map()
    output = render_map(result)
    println("wrote ", output)
end
