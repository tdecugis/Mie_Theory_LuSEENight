#!/usr/bin/env julia

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using CUDA
using Printf: @printf

using Mie

function field_error(got, ref)
    sqrt(Float64(sum(abs2, got .- ref) / max(sum(abs2, ref), big"1e-200")))
end

x_text = get(ARGS, 1, "3638")
point_count = parse(Int, get(ARGS, 2, "4096"))
precision_mode = Symbol(get(ARGS, 3, "adaptive"))

setprecision(BigFloat, 128)
x = parse(BigFloat, x_text)
m = Complex{BigFloat}(big"2.2", big"0.02")

println("Orin Mie GPU benchmark")
println("device:    ", CUDA.name(CUDA.device()))
println("mode:      ", precision_mode)
println("x:         ", x_text)
println("points:    ", point_count)

coefficient_seconds = @elapsed coeffs = mie_coefficients(x, m)
println("orders:    ", length(coeffs.a))
@printf("CPU coefficient setup: %.3f s\n", coefficient_seconds)

# A deterministic diagonal through both illuminated and shadow geometries.
ratios = collect(range(big"1.001", big"2.5"; length = point_count))
kr = x .* ratios
μ = collect(range(big"-0.999", big"0.999"; length = point_count))
φ = fill(big"0", point_count)

plan_seconds = @elapsed plan = mie_gpu_plan(
    CUDABackend(), coeffs.a, coeffs.b;
    precision = precision_mode,
    x = x,
)
@printf("plan construction:     %.3f s\n", plan_seconds)

# Compilation is reported separately from steady-state execution.
warm_kr = BigFloat[big"1.2" * x, big"1.2" * x]
warm_μ = BigFloat[big"-0.5", big"0.99"]
warm_φ = BigFloat[0, 0]
compile_seconds = @elapsed mie_near_field_gpu(plan, warm_kr, warm_μ, warm_φ)
CUDA.synchronize()
@printf("first-kernel compile:   %.3f s\n", compile_seconds)

gpu_seconds = @elapsed result = mie_near_field_gpu(plan, kr, μ, φ)
CUDA.synchronize()
@printf("steady GPU evaluation: %.6f s\n", gpu_seconds)
@printf("throughput:             %.1f points/s\n", point_count / gpu_seconds)

host_result = (Array(result.Er), Array(result.Eθ), Array(result.Eφ))
sample_indices = unique(round.(Int, range(1, point_count; length = 12)))
println()
println("BigFloat-128 spot checks")
@printf("%7s %8s %8s %13s %13s\n", "index", "kr/x", "mu", "|E|^2", "field relerr")
for i in sample_indices
    reference = mie_near_field(coeffs.a, coeffs.b, kr[i], μ[i], φ[i])
    got = (host_result[1][i], host_result[2][i], host_result[3][i])
    intensity = Float64(sum(abs2, reference))
    @printf("%7d %8.3f %8.3f %13.4e %13.4e\n",
            i, Float64(ratios[i]), Float64(μ[i]), intensity,
            field_error(got, reference))
end

println()
println("Deep-shadow stress probes (four-word ceiling diagnostic)")
stress_ratios = BigFloat[big"1.001", big"1.01", big"1.05", big"1.1"]
stress_μ = BigFloat[big"1.0", big"0.999999", big"0.999", big"0.95"]
stress_kr = x .* stress_ratios
stress_φ = fill(big"0", length(stress_kr))
stress_gpu = mie_near_field_gpu(plan, stress_kr, stress_μ, stress_φ)
stress_host = (Array(stress_gpu.Er), Array(stress_gpu.Eθ), Array(stress_gpu.Eφ))
@printf("%8s %10s %13s %13s\n", "kr/x", "mu", "|E|^2", "field relerr")
for i in eachindex(stress_kr)
    reference = mie_near_field(
        coeffs.a, coeffs.b, stress_kr[i], stress_μ[i], stress_φ[i],
    )
    got = (stress_host[1][i], stress_host[2][i], stress_host[3][i])
    @printf("%8.3f %10.6f %13.4e %13.4e\n",
            Float64(stress_ratios[i]), Float64(stress_μ[i]),
            Float64(sum(abs2, reference)), field_error(got, reference))
end
