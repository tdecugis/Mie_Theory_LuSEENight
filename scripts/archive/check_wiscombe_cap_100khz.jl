#
# Test whether explicitly capping the truncation N at `wiscombe_nmax(x)`
# (instead of the default `_default_nf_nmax`) makes `mie_near_field`
# converge to the correct deep-shadow answer at the Moon antipode @ 100 kHz.
#
# Hypothesis: the standard NF default extends N past Wiscombe to chase
# extra digits at high precision T; past Wiscombe a_n,b_n are physically
# near-zero but carry eps(T) roundoff, and multiplying by huge χ_n(kr)
# pollutes the sum. Capping at Wiscombe should remove that pollution.
#
# Compares F64, BigFloat-256, BigFloat-512 with two truncation policies:
#   (A) explicit  N = wiscombe_nmax(x_mie)
#   (B) default   N = _default_nf_nmax(x_mie, m)
#
# Allowed: this script (new). Forbidden: anything in src/, test/, etc.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf, @sprintf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

# ---- geometry --------------------------------------------------------------
const LAMBDA  = 3000.0                       # m  (100 kHz)
const R_MOON  = 1.737e6                      # m
const K_WAVE  = 2π / LAMBDA
const X_F64   = K_WAVE * R_MOON              # ~3638
const M_F64   = 2.2 + 0.02im
const KR_OVERX = 1.0001
const KR_F64  = KR_OVERX * X_F64
const MU      = 1.0
const PHI     = 0.0

# BigFloat versions (precision is set per-block below)
function big_inputs()
    K_BIG  = 2 * big(π) / big(LAMBDA)
    X_BIG  = K_BIG * big(R_MOON)
    M_BIG  = Complex{BigFloat}(big"2.2", big"0.02")
    KR_BIG = big"1.0001" * X_BIG
    MU_BIG = big"1.0"
    PHI_BIG = big"0.0"
    return X_BIG, M_BIG, KR_BIG, MU_BIG, PHI_BIG
end

# |E|^2 helper -- works for any complex eltype
intensity(Er, Eθ, Eφ) = Float64(abs2(Er) + abs2(Eθ) + abs2(Eφ))

# Truncation values
N_W_F64 = Mie.wiscombe_nmax(X_F64)
N_D_F64 = Mie._default_nf_nmax(X_F64, M_F64)

println("=== Wiscombe-cap test @ 100 kHz Moon antipode ===")
@printf "x_mie          = %.6f\n"  X_F64
@printf "m              = %s\n"    string(M_F64)
@printf "kr/x           = %.6f\n"  KR_OVERX
@printf "kr             = %.6f\n"  KR_F64
@printf "μ              = %.3f\n"  MU
@printf "φ              = %.3f\n"  PHI
println()
@printf "wiscombe_nmax(x)               = %d\n"  N_W_F64
@printf "_default_nf_nmax(x, m) [F64]   = %d\n"  N_D_F64
println()

# Get default N at each precision (precision affects eps(T) and hence the default).
function default_N_at_precision(prec::Int)
    setprecision(BigFloat, prec) do
        X_BIG, M_BIG, _, _, _ = big_inputs()
        return Mie._default_nf_nmax(X_BIG, M_BIG)
    end
end

N_D_BF256 = default_N_at_precision(256)
N_D_BF512 = default_N_at_precision(512)

@printf "_default_nf_nmax(x, m) [BF-256] = %d\n"  N_D_BF256
@printf "_default_nf_nmax(x, m) [BF-512] = %d\n"  N_D_BF512
println()

# ---- runs ------------------------------------------------------------------
# We force N = wiscombe_nmax(X_F64) for the cap policy, regardless of precision.
N_CAP = N_W_F64

println("---- Runs ---------------------------------------------------------")

# F64
println("\n[F64]")
let
    N_cap = N_CAP
    N_def = N_D_F64
    Er_c, Eθ_c, Eφ_c = mie_near_field(X_F64, M_F64, KR_F64, MU, PHI; N = N_cap)
    Er_d, Eθ_d, Eφ_d = mie_near_field(X_F64, M_F64, KR_F64, MU, PHI; N = N_def)
    I_cap = intensity(Er_c, Eθ_c, Eφ_c)
    I_def = intensity(Er_d, Eθ_d, Eφ_d)
    @printf "  cap     N=%d : |E|^2 = %.6e\n"  N_cap  I_cap
    @printf "  default N=%d : |E|^2 = %.6e\n"  N_def  I_def
end

# BF-256
println("\n[BigFloat-256]")
setprecision(BigFloat, 256) do
    X_BIG, M_BIG, KR_BIG, MU_BIG, PHI_BIG = big_inputs()
    N_cap = N_CAP
    N_def = Mie._default_nf_nmax(X_BIG, M_BIG)
    Er_c, Eθ_c, Eφ_c = mie_near_field(X_BIG, M_BIG, KR_BIG, MU_BIG, PHI_BIG; N = N_cap)
    Er_d, Eθ_d, Eφ_d = mie_near_field(X_BIG, M_BIG, KR_BIG, MU_BIG, PHI_BIG; N = N_def)
    I_cap = intensity(Er_c, Eθ_c, Eφ_c)
    I_def = intensity(Er_d, Eθ_d, Eφ_d)
    @printf "  cap     N=%d : |E|^2 = %.6e\n"  N_cap  I_cap
    @printf "  default N=%d : |E|^2 = %.6e\n"  N_def  I_def
end

# BF-512
println("\n[BigFloat-512]")
setprecision(BigFloat, 512) do
    X_BIG, M_BIG, KR_BIG, MU_BIG, PHI_BIG = big_inputs()
    N_cap = N_CAP
    N_def = Mie._default_nf_nmax(X_BIG, M_BIG)
    Er_c, Eθ_c, Eφ_c = mie_near_field(X_BIG, M_BIG, KR_BIG, MU_BIG, PHI_BIG; N = N_cap)
    Er_d, Eθ_d, Eφ_d = mie_near_field(X_BIG, M_BIG, KR_BIG, MU_BIG, PHI_BIG; N = N_def)
    I_cap = intensity(Er_c, Eθ_c, Eφ_c)
    I_def = intensity(Er_d, Eθ_d, Eφ_d)
    @printf "  cap     N=%d : |E|^2 = %.6e\n"  N_cap  I_cap
    @printf "  default N=%d : |E|^2 = %.6e\n"  N_def  I_def
end

println("\n---- Summary table ------------------------------------------------")
println("(Bassett 2020 FDTD reference at this geometry: ~1e-5  i.e. -50 dB)")
println()
println("  precision   | N_cap (Wiscombe) | N_default | |E|^2 (cap) | |E|^2 (default)")

# Re-run quietly to gather table values.
function runset()
    rows = Tuple{String,Int,Int,Float64,Float64}[]

    # F64
    let
        N_cap = N_CAP
        N_def = N_D_F64
        I_c = intensity(mie_near_field(X_F64, M_F64, KR_F64, MU, PHI; N = N_cap)...)
        I_d = intensity(mie_near_field(X_F64, M_F64, KR_F64, MU, PHI; N = N_def)...)
        push!(rows, ("F64       ", N_cap, N_def, I_c, I_d))
    end

    for prec in (256, 512)
        setprecision(BigFloat, prec) do
            X_BIG, M_BIG, KR_BIG, MU_BIG, PHI_BIG = big_inputs()
            N_cap = N_CAP
            N_def = Mie._default_nf_nmax(X_BIG, M_BIG)
            I_c = intensity(mie_near_field(X_BIG, M_BIG, KR_BIG, MU_BIG, PHI_BIG; N = N_cap)...)
            I_d = intensity(mie_near_field(X_BIG, M_BIG, KR_BIG, MU_BIG, PHI_BIG; N = N_def)...)
            push!(rows, ("BigFloat-$prec", N_cap, N_def, I_c, I_d))
        end
    end
    return rows
end

rows = runset()
for (lbl, ncap, ndef, Ic, Id) in rows
    @printf "  %-11s | %16d | %9d | %.4e  | %.4e\n"  lbl  ncap  ndef  Ic  Id
end

println("\nDone.")
