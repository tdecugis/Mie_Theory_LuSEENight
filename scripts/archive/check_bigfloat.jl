include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

# --- helpers -----------------------------------------------------------------

function g_qback_from_ab(x, a, b)
    T = real(eltype(a))
    Tc = eltype(a)
    N = length(a)
    s_sca = zero(T); s_g = zero(T)
    s_back = zero(Tc)
    for n in 1:N
        s_sca += T(2n+1) * (abs2(a[n]) + abs2(b[n]))
    end
    Q_sca = T(2)/T(x)^2 * s_sca
    for n in 1:(N-1)
        s_g += (T(n*(n+2)) / T(n+1)) * real(a[n]*conj(a[n+1]) + b[n]*conj(b[n+1]))
    end
    for n in 1:N
        s_g += (T(2n+1) / T(n*(n+1))) * real(a[n]*conj(b[n]))
    end
    g = (T(4) / T(x)^2) * s_g / Q_sca
    for n in 1:N
        s_back += T(2n+1) * (-1)^n * (a[n] - b[n])
    end
    Q_back = abs2(s_back) / T(x)^2
    return (g = g, Q_back = Q_back, Q_sca = Q_sca)
end

function summary_at(x::Real, m::Number)
    eff = mie_efficiencies(x, m)
    c   = mie_coefficients(x, m)
    extras = g_qback_from_ab(x, c.a, c.b)
    return (Q_ext=eff.Q_ext, Q_sca=eff.Q_sca, g=extras.g, Q_back=extras.Q_back, N=eff.nmax)
end

relerr(f64, big) = abs(Float64(big) - f64) / abs(Float64(big))

# --- type flow sanity --------------------------------------------------------

let x = big(10.0), m = parse(BigFloat, "1.5") + 0im
    s = summary_at(x, m)
    @assert s.Q_ext isa BigFloat
    @assert s.g     isa BigFloat
    println("type flow OK: BigFloat in → BigFloat out")
end

# --- precision sweep ---------------------------------------------------------

m_fixed = 1.33 + 0.0im
cases = [(10.0,        m_fixed),
         (100.0,       m_fixed),
         (1_000.0,     m_fixed),
         (10_000.0,    m_fixed),
         (100_000.0,   m_fixed),
         (1_000_000.0, m_fixed)]

println()
println("Float64 relative error vs 256-bit BigFloat oracle:")
println("─"^96)
println(rpad("x", 12), rpad("m", 14), rpad("Q_ext", 14), rpad("Q_sca", 14),
        rpad("g", 14), rpad("Q_back", 14))
for (x, m) in cases
    print(rpad(string(x), 12), rpad(string(m), 14))
    flush(stdout)
    sf = summary_at(x, m)
    sb = summary_at(big(x), Complex{BigFloat}(m))
    e_qext  = relerr(sf.Q_ext,  sb.Q_ext)
    e_qsca  = relerr(sf.Q_sca,  sb.Q_sca)
    e_g     = relerr(sf.g,      sb.g)
    e_qback = relerr(sf.Q_back, sb.Q_back)
    println(rpad(string(round(e_qext;  sigdigits=3)), 14),
            rpad(string(round(e_qsca;  sigdigits=3)), 14),
            rpad(string(round(e_g;     sigdigits=3)), 14),
            rpad(string(round(e_qback; sigdigits=3)), 14))
end
