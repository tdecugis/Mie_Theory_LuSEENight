#
# Convergence sweeps at the Moon-100kHz antipode point.
#
# Geometry (used by every sweep unless overridden):
#   λ = 3000 m  (100 kHz)
#   R = 1.737e6 m
#   x = 2π R / λ = 1158 π   (exact rational multiple of π)
#   m = 2.2 + 0.02 i
#   kr/x = 1.0001, μ = 1, φ = 0   (just past +z axis backshadow)
#
# Sweeps:
#   1. precision ladder at default N
#   2. N-truncation at fixed BF-512
#   3. kr/x perturbation at fixed BF-512
#   4. x perturbation around 1158π at fixed BF-512
#
# All inputs are computed at the active BigFloat precision so we don't
# accidentally cast Float64 into BigFloat and lock in a low-precision input.
#
# Output style: ASCII table rows printed *as we go* (flushed) so partial
# progress is visible during long sweeps.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

const LAMBDA = 3000.0      # m (100 kHz)
const R_MOON = 1.737e6     # m

# Scale factor: x = 2π R / λ = (2 R / λ) · π = 1158 π
const X_MULT_OF_PI = round(Int, 2 * R_MOON / LAMBDA)   # 1158

# Helper: build the inputs at the *current* BigFloat precision.
function build_inputs(; krx_factor = big"1.0001",
                       x_delta_frac = zero(BigFloat))
    R   = big(R_MOON)
    λ   = big(LAMBDA)
    k   = 2 * big(π) / λ
    x   = k * R              # 1158 π exactly, modulo BF rounding
    x   = x * (one(BigFloat) + x_delta_frac)
    m   = Complex{BigFloat}(big"2.2", big"0.02")
    kr  = krx_factor * x
    μ   = big(1)
    φ   = big(0)
    return (x = x, m = m, kr = kr, μ = μ, φ = φ, k = k)
end

# Convenience wrapper: evaluate |E|^2 at the current precision and return
# (|E|^2, time, N_used, N_mie_used). The "N_mie_used" is what
# `mie_near_field` actually iterates to internally — it's
# `min(N_user, _default_nmax(x, m))`.
function eval_field(inputs; N::Union{Nothing, Integer} = nothing)
    x = inputs.x; m = inputs.m; kr = inputs.kr; μ = inputs.μ; φ = inputs.φ
    N_default = Mie._default_nf_nmax(x, m)
    N_used    = N === nothing ? N_default : Int(N)
    N_cap     = Mie._default_nmax(x, m)
    N_mie     = min(N_used, N_cap)

    t0 = time()
    Er, Eθ, Eφ = mie_near_field(x, m, kr, μ, φ; N = N_used)
    dt = time() - t0
    I  = abs2(Er) + abs2(Eθ) + abs2(Eφ)

    return (I = I, dt = dt, N_used = N_used, N_cap = N_cap, N_mie = N_mie,
            x = x, kr = kr, m = m,
            Er = Er, Eθ = Eθ, Eφ = Eφ)
end

flush_stdout() = flush(stdout)

# --------------------------------------------------------------------------
# Sweep 1: precision ladder
# --------------------------------------------------------------------------
function sweep1_precision()
    println("\n", "="^78)
    println("SWEEP 1: BigFloat precision ladder, default N, kr/x = 1.0001")
    println("="^78)
    @printf "%6s  %8s  %10s  %10s  %12s  %s\n" "bits" "N_def" "N_cap" "N_mie" "time_s" "|E|^2"
    println("-"^78); flush_stdout()

    precs = [256, 384, 512, 768, 1024, 2048]
    rows = NamedTuple[]
    for p in precs
        setprecision(BigFloat, p) do
            inp = build_inputs()
            r = eval_field(inp)
            I = r.I
            @printf "%6d  %8d  %10d  %10d  %12.2f  " p Mie._default_nf_nmax(inp.x, inp.m) r.N_cap r.N_mie r.dt
            # Print the BigFloat |E|^2 in a compact scientific form
            println(string(Float64(I)), "    (BF: ", I, ")")
            flush_stdout()
            push!(rows, (bits = p, N_def = Mie._default_nf_nmax(inp.x, inp.m),
                         N_cap = r.N_cap, N_mie = r.N_mie, dt = r.dt,
                         I = I))
        end
    end
    return rows
end

# --------------------------------------------------------------------------
# Sweep 2: N truncation at BF-512
# --------------------------------------------------------------------------
function sweep2_Ntrunc()
    println("\n", "="^78)
    println("SWEEP 2: N truncation at BF-512, kr/x = 1.0001")
    println("="^78)

    rows = NamedTuple[]
    setprecision(BigFloat, 512) do
        inp = build_inputs()
        N_wis  = Mie.wiscombe_nmax(inp.x)
        N_cap  = Mie._default_nmax(inp.x, inp.m)
        N_nf   = Mie._default_nf_nmax(inp.x, inp.m)
        @printf "x ≈ %.6f,  N_wis = %d,  N_cap (default_nmax) = %d,  N_nf (default_nf_nmax) = %d\n" Float64(inp.x) N_wis N_cap N_nf
        @printf "%-26s  %8s  %10s  %12s  %s\n" "label" "N_user" "N_mie" "time_s" "|E|^2"
        println("-"^78); flush_stdout()

        labels = [
            ("wiscombe",         N_wis),
            ("wiscombe+50",      N_wis + 50),
            ("wiscombe+100",     N_wis + 100),
            ("wiscombe+200",     N_wis + 200),
            ("wiscombe+500",     N_wis + 500),
            ("default_nf",       N_nf),
            ("default_nf+50",    N_nf + 50),
            ("default_nf+200",   N_nf + 200),
        ]
        for (label, N) in labels
            r = eval_field(inp; N = N)
            @printf "%-26s  %8d  %10d  %12.2f  " label N r.N_mie r.dt
            println(string(Float64(r.I)), "    (BF: ", r.I, ")")
            flush_stdout()
            push!(rows, (label = label, N_user = N, N_mie = r.N_mie,
                         dt = r.dt, I = r.I))
        end
    end
    return rows
end

# --------------------------------------------------------------------------
# Sweep 3: kr/x perturbation at BF-512
# --------------------------------------------------------------------------
function sweep3_krx()
    println("\n", "="^78)
    println("SWEEP 3: kr/x perturbation at BF-512, μ = 1")
    println("="^78)
    @printf "%-12s  %12s  %s\n" "kr/x" "time_s" "|E|^2"
    println("-"^78); flush_stdout()

    krxs = [big"1.00001", big"1.00005", big"1.0001", big"1.0002",
            big"1.0005", big"1.001", big"1.005", big"1.01", big"1.05"]
    rows = NamedTuple[]
    setprecision(BigFloat, 512) do
        for f in krxs
            inp = build_inputs(krx_factor = f)
            r = eval_field(inp)
            @printf "%-12s  %12.2f  " string(Float64(f)) r.dt
            println(string(Float64(r.I)), "    (BF: ", r.I, ")")
            flush_stdout()
            push!(rows, (krx = f, dt = r.dt, I = r.I))
        end
    end
    return rows
end

# --------------------------------------------------------------------------
# Sweep 4: x perturbation around 1158π
# --------------------------------------------------------------------------
function sweep4_x_around_pi()
    println("\n", "="^78)
    println("SWEEP 4: x = 1158π · (1+δ) at BF-512, kr/x = 1.0001, μ = 1")
    println("="^78)
    @printf "%-12s  %12s  %s\n" "delta" "time_s" "|E|^2"
    println("-"^78); flush_stdout()

    deltas = [big"-1e-4", big"-1e-5", big"-1e-6",
              big"0",
              big"1e-6",  big"1e-5",  big"1e-4"]
    rows = NamedTuple[]
    setprecision(BigFloat, 512) do
        for δ in deltas
            inp = build_inputs(x_delta_frac = δ)
            r = eval_field(inp)
            @printf "%-12s  %12.2f  " string(Float64(δ)) r.dt
            println(string(Float64(r.I)), "    (BF: ", r.I, ")")
            flush_stdout()
            push!(rows, (delta = δ, dt = r.dt, I = r.I))
        end
    end
    return rows
end

# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
function main()
    println("Convergence sweeps  —  Moon 100 kHz antipode")
    println("  λ = ", LAMBDA, " m,  R = ", R_MOON, " m,  m = 2.2 + 0.02 i")
    println("  baseline: x = ", X_MULT_OF_PI, "π,  kr/x = 1.0001,  μ = 1,  φ = 0")
    println()

    sweep_to_run = get(ENV, "SWEEP", "all")
    if sweep_to_run == "all"
        sweep1_precision()
        sweep2_Ntrunc()
        sweep3_krx()
        sweep4_x_around_pi()
    elseif sweep_to_run == "1"
        sweep1_precision()
    elseif sweep_to_run == "2"
        sweep2_Ntrunc()
    elseif sweep_to_run == "3"
        sweep3_krx()
    elseif sweep_to_run == "4"
        sweep4_x_around_pi()
    elseif sweep_to_run == "234"
        # quick sweeps at fixed BF-512 (skip the long precision ladder)
        sweep2_Ntrunc()
        sweep3_krx()
        sweep4_x_around_pi()
    else
        error("Unknown SWEEP=$sweep_to_run")
    end

    println("\nDone.")
end

main()
