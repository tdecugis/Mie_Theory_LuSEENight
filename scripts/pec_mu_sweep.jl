#
# PEC sphere full mu-sweep at x=3638, kr/x=1.0001.
# Compare to knife-edge Sommerfeld over the same shadow.
# Question: does PEC Mie match knife-edge Sommerfeld
#   (a) at the limb shadow boundary (mu = 0)?
#   (b) deep in the shadow (mu -> 1)?
#
# Geometry:
#   theta = polar angle from +z (incidence direction)
#   mu    = cos(theta).  mu = -1 = front (lit pole), mu = 0 = limb, mu = +1 = antipode
#   surface-tangent depth into shadow:  s = R * (theta - pi/2),  for theta > pi/2
#   Knife-edge Sommerfeld: Fresnel parameter v = s * sqrt(2 / (lambda * d))
#     where d ~ R is the propagation distance from edge to observer plane.
#     For our antipode geometry, take d = R (limb-to-antipode distance ~ R).
#     v = s * sqrt(2 / (lambda * R)) = R * (theta - pi/2) * sqrt(2/(lambda R))
#       = (theta - pi/2) * sqrt(2 R / lambda) = (theta - pi/2) * sqrt(x/pi)
#   Sommerfeld shadow intensity: I_so(v) = (1/2) * [(1/2 - C(v))^2 + (1/2 - S(v))^2]
#     where C, S are Fresnel integrals.
#     Asymptotic: I_so(v) -> 1/(2*pi*v^2) for large v.
#     At edge (v=0): I_so = 1/4.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

# Fresnel integrals via series for moderate v (good to v ~ 5).
function fresnel_CS(v::Float64)
    # C(v) = int_0^v cos(pi t^2/2) dt;  S(v) = int_0^v sin(pi t^2/2) dt.
    # Stable numerical integration via simple adaptive Simpson, sufficient here.
    npts = max(2000, ceil(Int, 200*abs(v)) + 1)
    h = v / npts
    Cv = 0.0
    Sv = 0.0
    for i in 0:npts
        t = i * h
        w = (i == 0 || i == npts) ? 1.0 : (isodd(i) ? 4.0 : 2.0)
        ang = 0.5 * pi * t * t
        Cv += w * cos(ang)
        Sv += w * sin(ang)
    end
    Cv *= h / 3
    Sv *= h / 3
    return (Cv, Sv)
end

function sommerfeld_shadow(v::Float64)
    # Intensity behind a knife edge at Fresnel parameter v (v>0 is into shadow).
    Cv, Sv = fresnel_CS(v)
    return 0.5 * ((0.5 - Cv)^2 + (0.5 - Sv)^2)
end

x_big = big"3638.0"
x_f64 = Float64(x_big)
kr    = big"1.0001" * x_big
m_pec = Complex{BigFloat}(big"100.0", big"1.0")     # near-PEC
m_reg = Complex{BigFloat}(big"2.2",   big"0.02")    # regolith

# mu values: from limb (mu=0) deep into shadow to antipode (mu=1).
# Want both polarities in the SHADOW (theta > pi/2, mu in (0, 1]).
mu_list = [big"0.0", big"0.05", big"0.1", big"0.2", big"0.3", big"0.5",
           big"0.7", big"0.85", big"0.95", big"0.99", big"1.0"]

println("=== PEC mu-sweep at x = ", x_f64, ", kr/x = 1.0001 ===")
@printf "%-7s  %-9s  %-9s  %-13s  %-13s  %-13s  %-13s\n" "mu" "theta_deg" "v_fresnel" "|E|^2 PEC" "PEC dB" "I_Sommerfeld" "Sommerfeld dB"
println("-"^120)

for mu in mu_list
    # PEC Mie
    Er, Eth, Eph = mie_near_field(x_big, m_pec, kr, mu, big(0.0))
    I_pec = abs2(Er) + abs2(Eth) + abs2(Eph)
    I_pec_f64 = Float64(I_pec)

    # Knife-edge Sommerfeld at "equivalent" Fresnel parameter.
    # mu = cos(theta) where theta is from forward; mu>0 is the SHADOW hemisphere.
    # Angular distance from the limb (theta=pi/2) is (pi/2 - theta) = asin(mu).
    # Fresnel parameter: v = (geodesic distance / R) * sqrt(x/pi) = asin(mu) * sqrt(x/pi).
    theta = acos(Float64(mu))
    theta_deg = rad2deg(theta)
    s_norm = (pi/2 - theta)            # >0 in shadow (mu > 0)
    v = s_norm >= 0 ? s_norm * sqrt(x_f64 / pi) : -1.0  # mu<0: lit hemisphere, skip Sommerfeld
    if v >= 0
        I_so = sommerfeld_shadow(v)
        I_so_dB = 10 * log10(max(I_so, 1e-300))
    else
        I_so = NaN
        I_so_dB = NaN
    end
    pec_dB = 10 * log10(max(I_pec_f64, 1e-300))
    @printf "%-7.3f  %-9.3f  %-9.3f  %-13.4e  %-13.3f  %-13.4e  %-13.3f\n" Float64(mu) theta_deg v I_pec_f64 pec_dB I_so I_so_dB
end

println()
println("=== Same sweep, regolith m = 2.2 + 0.02im (for reference) ===")
@printf "%-7s  %-9s  %-13s  %-13s\n" "mu" "theta_deg" "|E|^2 reg" "reg dB"
println("-"^60)
for mu in mu_list
    Er, Eth, Eph = mie_near_field(x_big, m_reg, kr, mu, big(0.0))
    I = abs2(Er) + abs2(Eth) + abs2(Eph)
    If = Float64(I)
    @printf "%-7.3f  %-9.3f  %-13.4e  %-13.3f\n" Float64(mu) rad2deg(acos(Float64(mu))) If (10*log10(max(If, 1e-300)))
end
