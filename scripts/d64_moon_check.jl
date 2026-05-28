#
# Post-fix D64 vs BF-256 spot check at Moon scale.
# 1 MHz: x = 36380.  Probe lit side, penumbra, and deep shadow.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf
using DoubleFloats

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

# 1 MHz Moon
const R   = 1.737e6
const LAM = 300.0
const k_f = 2π / LAM
const x_f = k_f * R

const K_BIG = 2 * big(π) / big(LAM)
const X_BIG = K_BIG * big(R)
const M_BIG = Complex{BigFloat}(big"2.2", big"0.02")

const k_d   = Double64(2) * Double64(π) / Double64(LAM)
const X_D64 = k_d * Double64(R)
const M_D64 = Complex{Double64}(Double64(2.2), Double64(0.02))

# Pick a few representative points
probes = [
    ("lit pole",       Double64(0),     Double64(R) * Double64(-2.0)),
    ("limb tangent",   Double64(R)*Double64(1.5), Double64(0)),
    ("penumbra near",  Double64(R)*Double64(0.5), Double64(R)*Double64(1.2)),
    ("penumbra mid",   Double64(R)*Double64(0.3), Double64(R)*Double64(1.5)),
    ("antipode +500km",Double64(0),     Double64(R) + Double64(500e3)),
    ("antipode +50km", Double64(0),     Double64(R) + Double64(50e3)),
]

println("="^96)
println("D64 vs BF-256 at 1 MHz (x = ", round(x_f, digits=2), ")")
println("="^96)
@printf "%-22s  %-14s  %-14s  %-14s  %-10s\n" "probe" "|E|² D64" "|E|² BF" "rel err" "BF time"
println("-"^90)

for (name, x_pos, z_pos) in probes
    rD = sqrt(x_pos^2 + z_pos^2)
    krD = k_d * rD
    muD = z_pos / rD

    Er, Eth, Eph = mie_near_field(X_D64, M_D64, krD, muD, Double64(0))
    I_D = abs2(Er) + abs2(Eth) + abs2(Eph)

    rB  = sqrt(big(Float64(x_pos))^2 + big(Float64(z_pos))^2)
    krB = K_BIG * rB
    muB = big(Float64(z_pos)) / rB
    t0 = time()
    Erb, Ethb, Ephb = mie_near_field(X_BIG, M_BIG, krB, muB, big(0.0))
    dt = time() - t0
    I_B = abs2(Erb) + abs2(Ethb) + abs2(Ephb)

    I_Df = Float64(I_D)
    I_Bf = Float64(I_B)
    rel = I_Bf > 0 ? abs(I_Df - I_Bf)/I_Bf : NaN
    @printf "%-22s  %-14.6e  %-14.6e  %-14.3e  %.2fs\n" name I_Df I_Bf rel dt
end
