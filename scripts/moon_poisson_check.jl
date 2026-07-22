#
# Check whether Mie agrees with Fresnel-Kirchhoff disk Poisson spot in the
# far field at the three Moon frequencies.
#
# Poisson zone is at kr/x ~ x/(2*pi).  Sweep kr/x across this transition
# on-axis (mu = 1) for each freq.  Expect |E|^2 -> 1 as kr/x grows past
# the transition.
#
# Use D64 for speed; spot-check with BF where there's any doubt.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf
using DoubleFloats

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

const R_MOON = 1.737e6
const C_LIGHT = 2.99792458e8

const FREQS = [(100e3, "100 kHz"), (1e6, "1 MHz"), (10e6, "10 MHz")]

function eval_axis(freq_hz, krx_value)
    lambda = C_LIGHT / freq_hz
    k_d   = Double64(2π) / Double64(lambda)
    x_d   = k_d * Double64(R_MOON)
    m_d   = Complex{Double64}(Double64(2.2), Double64(0.02))
    kr_d  = Double64(krx_value) * x_d
    Er, Eth, Eph = mie_near_field(x_d, m_d, kr_d, Double64(1), Double64(0))
    return Float64(abs2(Er) + abs2(Eth) + abs2(Eph))
end

for (freq, label) in FREQS
    lambda = C_LIGHT / freq
    x_val = 2π * R_MOON / lambda
    poisson_krx = x_val / (2π)   # the predicted Fresnel/Poisson transition
    println("="^80)
    println("$label  (x = ", round(x_val, digits=1), ", Poisson zone at kr/x ~ ", round(poisson_krx, digits=1), ")")
    println("="^80)
    @printf "%-12s  %-15s  %-15s  %-10s\n" "kr/x" "kr (m)" "|E|^2" "dB"
    println("-"^60)

    # Sweep across the Poisson zone
    krx_factors = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    for f in krx_factors
        krx = max(1.001, f * poisson_krx)
        kr_phys = krx * R_MOON          # in meters: kr = k·r, r = krx·R
        I = eval_axis(freq, krx)
        @printf "%-12.3f  %-15.3e  %-15.6e  %-10.3f\n" krx kr_phys I (10*log10(max(I,1e-300)))
    end
    println()
end
