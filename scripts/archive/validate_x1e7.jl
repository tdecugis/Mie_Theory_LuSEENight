include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie
using DoubleFloats: Double64

# Convergence check: run at the precision-aware default N, then at N + 200,
# and confirm digit-stable agreement. Tail residual should be invisible.
function digit_stability(x, m, ::Type{T}) where {T}
    xT = T(x); mT = Complex{T}(real(m), imag(m))
    N0 = Mie.precision_nmax(x, T)
    N1 = N0 + 200
    q0 = mie_efficiencies(xT, mT; N = N0).Q_ext
    q1 = mie_efficiencies(xT, mT; N = N1).Q_ext
    return (q0 = q0, q1 = q1, rel = abs(q1 - q0) / abs(q1), N0 = N0, N1 = N1)
end

println("Digit-stability test: rerun at N + 200 and check the answer doesn't move.")
println("─"^88)
println(rpad("x", 12), rpad("type", 12), rpad("N", 12),
        rpad("Q_ext", 28), "rel shift at N+200")
for (x, m, T) in [(100_000.0, 1.33 + 0.0im, Float64),
                  (100_000.0, 1.33 + 0.0im, Double64),
                  (1_000_000.0, 1.33 + 0.0im, Double64),
                  (10_000_000.0, 1.33 + 0.0im, Double64)]
    flush(stdout)
    print(rpad(string(x), 12), rpad(string(T), 12)); flush(stdout)
    t0 = time()
    r = digit_stability(x, m, T)
    print(rpad(string(r.N0), 12),
          rpad(string(round(Float64(r.q0); sigdigits=18)), 28),
          string(round(Float64(r.rel); sigdigits=3)))
    println("    [", round(time()-t0; digits=1), " s]")
end
