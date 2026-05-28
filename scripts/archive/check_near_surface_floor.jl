# Diagnostic: is the ~3e-6 disagreement between mie_near_field and scattnlay
# at kr/x = 1.001 Julia's Float64 floor or scattnlay's?
#
# Strategy: re-evaluate mie_near_field at the worst fixture point in three
# precisions (Float64, Double64, BigFloat-256) and compare each to scattnlay.
#
#   * If |F64_julia - D64_julia| ~ 3e-6  ⟹  Julia Float64 was at its floor.
#       Then |D64_julia - scattnlay| should remain ~3e-6 only if scattnlay is
#       *also* at the same floor (likely, since both are double).
#   * If |F64_julia - D64_julia| ≪ 3e-6  ⟹  Julia Float64 was already
#       converged; the 3e-6 gap is scattnlay's floor (or a non-precision
#       difference). In that case |D64_julia - scattnlay| ≈ 3e-6 unchanged.

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie
using DoubleFloats: Double64

setprecision(BigFloat, 256)

# --- fixture points (kr/x = 1.001) ------------------------------------------
# Each entry: (label, x, m, kr, μ, φ, scattnlay E_r, E_θ, E_φ)
const FIXTURES = [
    (label = "primary: μ=-0.9, φ=0.0",
     x = 0.5, m = complex(1.5, 0.0), kr = 0.5005, μ = -0.9, φ = 0.0,
     E_r = complex(0.6637498252211169, -0.27058798942959017),
     E_θ = complex(-0.5747080511565599, 0.3321012139845658),
     E_φ = complex(0.0, 0.0)),
    (label = "secondary: μ=-0.5, φ=0.0",
     x = 0.5, m = complex(1.5, 0.0), kr = 0.5005, μ = -0.5, φ = 0.0,
     E_r = complex(1.4059794797133027, -0.2904282138180528),
     E_θ = complex(-0.34161920585934147, 0.1611165800568832),
     E_φ = complex(0.0, 0.0)),
    (label = "tertiary: μ=0.5, φ=0.0",
     x = 0.5, m = complex(1.5, 0.0), kr = 0.5005, μ = 0.5, φ = 0.0,
     E_r = complex(1.4057602548458965, 0.36006213472234017),
     E_θ = complex(0.34124175659091105, 0.1780007168139455),
     E_φ = complex(0.0, 0.0)),
]

# --- helpers ----------------------------------------------------------------
function eval_f64(p)
    mie_near_field(Float64(p.x), Complex{Float64}(p.m),
                   Float64(p.kr), Float64(p.μ), Float64(p.φ))
end

function eval_d64(p)
    mie_near_field(Double64(p.x),
                   Complex{Double64}(Double64(real(p.m)), Double64(imag(p.m))),
                   Double64(p.kr), Double64(p.μ), Double64(p.φ))
end

function eval_big(p)
    mie_near_field(big(p.x),
                   Complex{BigFloat}(big(real(p.m)), big(imag(p.m))),
                   big(p.kr), big(p.μ), big(p.φ))
end

# Convert any Complex{T} to Complex{BigFloat} for safe absolute differencing.
to_big(z::Complex) = Complex{BigFloat}(BigFloat(real(z)), BigFloat(imag(z)))

# Absolute difference |a − b| computed in BigFloat, returned as Float64
# (purely for display).
absdiff(a, b) = Float64(abs(to_big(a) - to_big(b)))

function fmt(x; sig = 3)
    isnan(x) && return "NaN"
    x == 0 && return "0"
    return string(round(x; sigdigits = sig))
end

function show_component(name, vF, vD, vB, ref)
    dFD = absdiff(vF, vD)          # |F64 − D64|
    dDB = absdiff(vD, vB)          # |D64 − BigFloat|
    dFR = absdiff(vF, ref)         # |F64 − scattnlay|
    dDR = absdiff(vD, ref)         # |D64 − scattnlay|
    dBR = absdiff(vB, ref)         # |BigFloat − scattnlay|
    println("  $name")
    println("    F64       = $vF")
    println("    D64       = $vD")
    println("    BigFloat  = $vB")
    println("    scattnlay = $ref")
    println("    |F64 - D64|       = $(fmt(dFD))")
    println("    |D64 - BigFloat|  = $(fmt(dDB))")
    println("    |F64 - scattnlay| = $(fmt(dFR))   <-- the ~3e-6 figure")
    println("    |D64 - scattnlay| = $(fmt(dDR))   <-- diagnostic")
    println("    |Big - scattnlay| = $(fmt(dBR))   <-- diagnostic")
end

# --- run --------------------------------------------------------------------
println("="^78)
println("Near-surface floor diagnostic (kr/x = 1.001)")
println("="^78)

for p in FIXTURES
    println()
    println("-"^78)
    println("Fixture: $(p.label)")
    println("  x=$(p.x), m=$(p.m), kr=$(p.kr), μ=$(p.μ), φ=$(p.φ)")
    println("-"^78)

    EF = eval_f64(p)
    ED = eval_d64(p)
    EB = eval_big(p)

    show_component("E_r", EF[1], ED[1], EB[1], p.E_r)
    show_component("E_θ", EF[2], ED[2], EB[2], p.E_θ)
    show_component("E_φ", EF[3], ED[3], EB[3], p.E_φ)
end

println()
println("="^78)
println("Done.")
println("="^78)
