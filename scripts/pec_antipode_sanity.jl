#
# PEC sanity check.
#
# Question: in our Mie code, how does the antipode |E|^2 depend on m
# as we ramp |m| from "regolith" (2.2+0.02i) toward "perfect conductor"?
# Does the m -> infinity limit reproduce the Watson creeping-wave estimate?
#
# Intuition we want to confront:
#   - Homogeneous Mie at m = 2.2+0.02i and x = 3638 gives |E|^2 ~ 1e-29 (-285 dB).
#   - Bassett 2020 reports ~-50 dB for the Moon at 100 kHz.
#   - Classical knife-edge Sommerfeld at this geometry gives ~-40 dB.
#   - Watson creeping-wave estimate for PEC sphere: |E|^2 ~ exp(-2*pi*alpha_1*(x/2)^(1/3)*sin(pi/3))
#     gives ~10^-21 at x=100, ~10^-68 at x=3638.
#
# So Mie "PEC limit" should give Watson-like exp(-x^(1/3)) suppression, NOT
# Sommerfeld-like 1/F^2 power-law. If our code reproduces Watson, the deep-shadow
# Mie answer (incl. -285 dB at x=3638 m=2.2+0.02i) is correct math, and the gap
# to Bassett is a physics-model issue (FDTD captures something Mie can't:
# either real surface/layered structure or a numerical floor).
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

function intensity_at(x::T, m::Complex{T}, kr::T, mu::T) where {T<:AbstractFloat}
    Er, Eth, Eph = mie_near_field(x, m, kr, mu, zero(T))
    return abs2(Er) + abs2(Eth) + abs2(Eph)
end

# Watson creeping-wave amplitude, leading residue, PEC sphere, antipode (theta=pi).
#   Im(nu_1 - 1/2) = alpha_1 * (x/2)^(1/3) * sin(pi/3)
#   |amp| ~ exp(-Im(nu_1 - 1/2) * pi)
# alpha_1 = 2.338107... is the first negative zero of Airy Ai (with sign flipped).
# Both TM and TE residues contribute at similar magnitude, but we just want the
# order of magnitude, so this single-residue estimate is enough.
function watson_pec(x::Real)
    alpha1 = 2.338107410459767
    arg = pi * alpha1 * (x/2)^(1/3) * sin(pi/3)
    amp = exp(-arg)
    return amp^2
end

println("=== Watson creeping-wave PEC estimate (single leading residue) ===")
for xx in (100.0, 300.0, 1000.0, 3000.0, 3638.0)
    w = watson_pec(xx)
    @printf "  x = %7.1f   |E|^2 ~ %.3e   (%7.1f dB)\n" xx w (10 * log10(w))
end
println()

# m sweep: regolith -> mildly conductive -> approaching PEC.
m_values = Complex{BigFloat}[
    Complex{BigFloat}(big"2.2",   big"0.02"),   # regolith
    Complex{BigFloat}(big"2.2",   big"0.5"),    # lossy regolith
    Complex{BigFloat}(big"3.0",   big"1.0"),
    Complex{BigFloat}(big"10.0",  big"1.0"),
    Complex{BigFloat}(big"30.0",  big"1.0"),
    Complex{BigFloat}(big"100.0", big"1.0"),
]

x_list = [big"100.0", big"300.0", big"1000.0", big"3638.0"]
println("=== Mie antipode |E|^2 vs m at fixed x, kr/x = 1.0001 ===")
for x_val in x_list
    kr = big"1.0001" * x_val
    xf = Float64(x_val)
    println("--- x = $xf ---")
    @printf "%-32s   %-16s   %-10s\n" "m" "|E|^2 antipode" "dB"
    for m in m_values
        t0 = time()
        I = intensity_at(x_val, m, kr, big(1.0))
        dt = time() - t0
        @printf "%-32s   %-16.6e   %-10.3f   (%.1fs)\n" string(m) Float64(I) (10*log10(Float64(I))) dt
    end
    w = watson_pec(xf)
    @printf "  Watson PEC : %.3e   (%7.1f dB)\n\n" w (10*log10(w))
end
