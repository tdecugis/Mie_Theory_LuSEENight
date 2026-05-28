include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie
using DoubleFloats: Double64

setprecision(BigFloat, 256)

# --- type-flow sanity --------------------------------------------------------
let x = Double64(10), m = Double64("1.33") + 0im
    eff = mie_efficiencies(x, m)
    @assert eff.Q_ext isa Double64       "got $(typeof(eff.Q_ext))"
    @assert eff.Q_sca isa Double64
    c = mie_coefficients(x, m)
    @assert eltype(c.a) === Complex{Double64}
    S1, S2 = mie_amplitudes(x, m, Double64("0.5"))
    @assert S1 isa Complex{Double64}
    println("type flow OK: Double64 in → Double64 out")
end

# --- agreement check at full precision (compare in BigFloat) -----------------
println()
println("Agreement vs 256-bit BigFloat oracle (relative error in BigFloat):")
println(rpad("x", 10), rpad("m", 14), rpad("Float64", 14), "Double64")
for (x, m) in [(100.0,    1.33 + 0.01im),
               (1_000.0,  1.33 + 0.0im),
               (10_000.0, 1.33 + 0.0im)]
    qf = mie_efficiencies(x, m).Q_ext
    qd = mie_efficiencies(Double64(x),
                          Complex{Double64}(Double64(real(m)), Double64(imag(m)))).Q_ext
    qb = mie_efficiencies(big(x), Complex{BigFloat}(m)).Q_ext
    relF = abs(big(qf) - qb) / abs(qb)
    relD = abs(big(qd) - qb) / abs(qb)
    println(rpad(string(x), 10),
            rpad(string(m), 14),
            rpad(string(round(Float64(relF); sigdigits=3)), 14),
            round(Float64(relD); sigdigits=3))
end

# --- timing sweep: Float64 / Double64 / BigFloat -----------------------------
function timeit(f, label)
    f()  # warmup
    t = @elapsed for _ in 1:1; f() end
    println("  $label: $(round(t; sigdigits=3)) s")
end

println()
println("Wallclock per Q_ext call (single sample, fixed m=1.33):")
for x in (1_000.0, 10_000.0, 100_000.0)
    println("x = $x")
    timeit(() -> mie_efficiencies(x, 1.33 + 0im),                  "Float64 ")
    timeit(() -> mie_efficiencies(Double64(x), Double64("1.33") + 0im), "Double64")
    timeit(() -> mie_efficiencies(big(x),     Complex{BigFloat}(1.33, 0.0)), "BigFloat")
end
