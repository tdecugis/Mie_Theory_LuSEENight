include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

ada_qext(x, m::Real) = begin
    ρ = 2x*(m - 1)
    2 - 4sin(ρ)/ρ + 4(1 - cos(ρ))/ρ^2
end

x = 100.0
println("x = $x")
println("─"^78)
println(rpad("m", 8), rpad("ρ=2x(m−1)", 14), rpad("Q_ext (Mie)", 18),
        rpad("Q_ext (ADA)", 18), rpad("|ΔQ_ext|", 14), "ΔQ/(m-1)²")
for m in (1.01, 1.02, 1.05, 1.10, 1.20, 1.33)
    q = mie_efficiencies(x, m).Q_ext
    qa = ada_qext(x, m)
    Δ = q - qa
    println(rpad(string(m), 8),
            rpad(string(round(2x*(m-1); digits=4)), 14),
            rpad(string(round(q; digits=10)), 18),
            rpad(string(round(qa; digits=10)), 18),
            rpad(string(round(abs(Δ); sigdigits=4)), 14),
            round(Δ/(m-1)^2; sigdigits=4))
end

println()
println("Optical theorem check: Q_ext vs (4/x²)·Re(S1(μ=1))")
println("─"^78)
println(rpad("m", 8), rpad("Q_ext (sum)", 22), rpad("(4/x²)·Re S(0)", 22), "rel err")
for m in (1.05 + 0.0im, 1.33 + 0.01im, 1.5 + 0.1im, 2.0 + 0.5im)
    q = mie_efficiencies(x, m).Q_ext
    S1, S2 = mie_amplitudes(x, m, 1.0)
    q_opt = (4/x^2) * real(S1)
    rel = abs(q - q_opt) / abs(q)
    println(rpad(string(m), 8),
            rpad(string(round(q; digits=12)), 22),
            rpad(string(round(q_opt; digits=12)), 22),
            round(rel; sigdigits=3))
end
