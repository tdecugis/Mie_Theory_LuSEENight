using Mie, DoubleFloats

x = 1e6
m = 1.5 + 0.01im
# (kr/x, μ, φ): surface generic, surface equator, near forward axis, just outside
pts = [(1.0, 0.3, 0.4), (1.0, 0.0, 0.0), (1.0, 1 - 1e-6, 0.0), (1.001, 0.3, 0.4)]

# Uses the (a, b, kr, μ, φ) method, which does NOT clamp N the way
# mie_near_field(x, m, ...) does, so the N we pass is the N that gets used.
function field_amp(T, N)
    a, b = mie_coefficients(T(x), Complex{T}(m), N)
    map(pts) do (f, μ, φ)
        Er, Eθ, Eφ = mie_near_field(a, b, T(f * x), μ, φ)
        sqrt(abs2(Er) + abs2(Eθ) + abs2(Eφ))
    end
end

N_cap = Mie._default_nmax(x, m)       # what mie_near_field(x, m, ...) really uses
N_nf  = near_field_nmax(x, Float64)   # what its docstring says it should use

E_cap = field_amp(Float64, N_cap)
E_nf  = field_amp(Float64, N_nf)
E_d64 = field_amp(Double64, near_field_nmax(x, Double64))

setprecision(BigFloat, 256) do
    E_ref = field_amp(BigFloat, near_field_nmax(x, BigFloat))
    rel(E) = Float64.(abs.(BigFloat.(E) ./ E_ref .- 1))
    for (p, e1, e2, e3) in zip(pts, rel(E_cap), rel(E_nf), rel(E_d64))
        println(p, "  capped=", e1, "  N_NF=", e2, "  Double64=", e3)
    end
end