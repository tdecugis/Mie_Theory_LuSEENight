# Re-diagnostic: print raw E_r, E_θ values BEFORE any differencing, in all
# three precisions, plus the scattnlay reference. Goal: tell whether the
# original `check_near_surface_floor.jl` table contained a misreport (Scenario
# A) or whether Julia's BigFloat genuinely diverges from F64/D64 (Scenario B).
#
# Critically: promote the *Float64* representation of every input upward, so
# all three precisions see the same input bit-pattern (e.g. F64 0.5005 lifted
# into D64 and BigFloat is bit-identical, which is NOT the case for `big"0.5005"`).

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie
using DoubleFloats: Double64
using Printf

setprecision(BigFloat, 256)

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

# Promote Float64 inputs upward — preserves the F64 bit pattern.
function eval_f64(p)
    mie_near_field(p.x, p.m, p.kr, p.μ, p.φ)
end

function eval_d64(p)
    mie_near_field(Double64(p.x),
                   Complex{Double64}(Double64(real(p.m)), Double64(imag(p.m))),
                   Double64(p.kr), Double64(p.μ), Double64(p.φ))
end

function eval_big(p)
    # IMPORTANT: BigFloat(p.kr) lifts the F64 0.5005 → exact same value in
    # BigFloat, NOT the closest BigFloat to the decimal 0.5005.
    mie_near_field(BigFloat(p.x),
                   Complex{BigFloat}(BigFloat(real(p.m)), BigFloat(imag(p.m))),
                   BigFloat(p.kr), BigFloat(p.μ), BigFloat(p.φ))
end

# Print a complex number with full Float64 precision via repr.
function print_cf64(label, z::Complex)
    @printf("    %-40s = %s\n", label, repr(Complex{Float64}(z)))
end

# Print a complex number at native precision (whatever Complex{T} is).
function print_native(label, z::Complex)
    println("    ", rpad(label, 40), " = ", repr(z))
end

println("="^78)
println("Near-surface floor RECHECK (kr/x = 1.001)")
println("BigFloat precision = ", precision(BigFloat), " bits")
println("="^78)

for p in FIXTURES
    println()
    println("-"^78)
    println("Fixture: $(p.label)")
    println("-"^78)

    # --- 1. Show inputs after promotion ---
    println("  Inputs (showing F64 bit pattern is preserved across promotions):")
    @printf("    F64  kr     = %s\n", repr(Float64(p.kr)))
    @printf("    D64  kr     = %s\n", repr(Double64(p.kr)))
    @printf("    Big  kr     = %s\n", repr(BigFloat(p.kr)))
    @printf("    F64  μ      = %s\n", repr(Float64(p.μ)))
    @printf("    D64  μ      = %s\n", repr(Double64(p.μ)))
    @printf("    Big  μ      = %s\n", repr(BigFloat(p.μ)))
    @printf("    F64  m      = %s\n", repr(Complex{Float64}(p.m)))
    @printf("    Big  m      = %s\n", repr(Complex{BigFloat}(BigFloat(real(p.m)), BigFloat(imag(p.m)))))

    # --- 2. Compute in all three precisions ---
    EF = eval_f64(p)
    ED = eval_d64(p)
    EB = eval_big(p)

    # --- 3. Print raw values for E_r and E_θ ---
    for (name, idx, ref) in (("E_r", 1, p.E_r), ("E_θ", 2, p.E_θ))
        println()
        println("  ", name, ":")
        @printf("    %-40s = %s\n", "scattnlay reference (F64)", repr(ref))
        print_cf64("F64 julia", EF[idx])
        print_native("D64 julia (raw, ~31 digits)", ED[idx])
        print_cf64("D64 julia (rounded down to F64)", ED[idx])
        print_native("BigFloat julia (raw, ~77 digits)", EB[idx])
        print_cf64("BigFloat julia (rounded down to F64)", EB[idx])
    end
end

# ----------------------------------------------------------------------------
# Drill-down for the primary fixture: show ξ_n / ψ_n / χ_n at largest n in
# all three precisions — to identify which intermediate quantity diverges
# IF Scenario B turns out to be real.
# ----------------------------------------------------------------------------
println()
println("="^78)
println("Riccati-Bessel intermediates at the primary fixture (kr=0.5005)")
println("="^78)

let p = FIXTURES[1]
    krF = Float64(p.kr)
    krD = Double64(p.kr)
    krB = BigFloat(p.kr)

    # Use the same N selection mie_near_field uses (precision_nmax-based).
    # Largest n actually summed is min(N, _default_nmax(x, m)), so use that.
    # We'll just probe a generous N and print the tail.
    N_probe = 20

    rbF = riccati_bessel(krF, N_probe)
    rbD = riccati_bessel(krD, N_probe)
    rbB = riccati_bessel(krB, N_probe)

    println("\nshowing ψ_n, χ_n at n = N_probe = $N_probe (well past convergence):")
    n = N_probe
    @printf("  ψ[n+1]  F64  = %s\n", repr(rbF.psi[n+1]))
    @printf("  ψ[n+1]  D64  = %s\n", repr(rbD.psi[n+1]))
    @printf("  ψ[n+1]  Big  = %s\n", repr(rbB.psi[n+1]))
    @printf("  χ[n+1]  F64  = %s\n", repr(rbF.chi[n+1]))
    @printf("  χ[n+1]  D64  = %s\n", repr(rbD.chi[n+1]))
    @printf("  χ[n+1]  Big  = %s\n", repr(rbB.chi[n+1]))
    println()
    println("showing ψ_n, χ_n at n = 5 (within convergence range):")
    n = 5
    @printf("  ψ[n+1]  F64  = %s\n", repr(rbF.psi[n+1]))
    @printf("  ψ[n+1]  D64  = %s\n", repr(rbD.psi[n+1]))
    @printf("  ψ[n+1]  Big  = %s\n", repr(rbB.psi[n+1]))
    @printf("  χ[n+1]  F64  = %s\n", repr(rbF.chi[n+1]))
    @printf("  χ[n+1]  D64  = %s\n", repr(rbD.chi[n+1]))
    @printf("  χ[n+1]  Big  = %s\n", repr(rbB.chi[n+1]))
end

println()
println("="^78)
println("Done.")
println("="^78)
