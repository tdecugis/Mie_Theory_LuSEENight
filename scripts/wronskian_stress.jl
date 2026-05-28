"""
Stress test: Wronskian normalization vs anchor-fix normalization for ψ_n at
real x. Reference: BigFloat-1024 Wronskian-normalized result.

Run:
    julia --project=. scripts/wronskian_stress.jl
"""

using Printf
include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

# ----------------------------------------------------------------------
# Standalone re-implementations so we can compare apples-to-apples.
# Both use the SAME Miller downward recurrence; they differ only in how
# the unnormalized j_n's are rescaled at the end.
# ----------------------------------------------------------------------

# Miller's downward sweep producing UNNORMALIZED ψ̃_n in psi[].
function _miller_psi_unnorm(x::Real, N::Integer)
    T = float(typeof(x))
    xf = T(x)
    psi = Vector{T}(undef, N + 1)
    inv_x = one(T) / xf
    active = max(N, ceil(Int, xf))
    N_start = active + max(15, ceil(Int, sqrt(40.0 * active)))
    big_thresh    = T(1e100)
    rescale_inv   = T(1e-100)
    j_np1 = zero(T)
    j_n   = one(T)
    for n in N_start:-1:1
        j_nm1 = (2n + 1) * inv_x * j_n - j_np1
        if abs(j_nm1) > big_thresh
            j_nm1 *= rescale_inv
            j_n   *= rescale_inv
            j_np1 *= rescale_inv
            for i in (n + 1):(N + 1)
                psi[i] *= rescale_inv
            end
        end
        if n - 1 ≤ N
            psi[n] = xf * j_nm1
        end
        j_np1 = j_n
        j_n   = j_nm1
    end
    return psi
end

function riccati_bessel_anchor(x::Real, N::Integer)
    T = float(typeof(x))
    xf = T(x)
    s, c = sin(xf), cos(xf)
    inv_x = one(T) / xf
    if N == 0
        return [s]
    end
    psi = _miller_psi_unnorm(xf, N)
    psi_0_true = s
    psi_1_true = s * inv_x - c
    if abs(psi_0_true) >= abs(psi_1_true)
        scale = psi_0_true / psi[1]
    else
        scale = psi_1_true / psi[2]
    end
    for i in 1:(N + 1)
        psi[i] *= scale
    end
    psi[1] = psi_0_true
    return psi
end

function riccati_bessel_wronskian(x::Real, N::Integer)
    T = float(typeof(x))
    xf = T(x)
    s, c = sin(xf), cos(xf)
    inv_x = one(T) / xf
    if N == 0
        return [s]
    end
    psi = _miller_psi_unnorm(xf, N)
    chi_0 = c
    chi_1 = c * inv_x + s
    W_unnorm = psi[1] * chi_1 - psi[2] * chi_0
    scale = one(T) / W_unnorm
    for i in 1:(N + 1)
        psi[i] *= scale
    end
    psi[1] = s
    return psi
end

# ----------------------------------------------------------------------
# Test grid
# ----------------------------------------------------------------------
xs = [
    1.0, π, 2π, 10π, 100π, 1000π, 1158π, π/2, 3π/2, 99.5π, π/4, π/3,
    1e-8, 1e6,
]

setprecision(BigFloat, 1024)

println("legend: M_anchor / M_wronskian = max relative error vs BF1024 reference")
println("        Wb_self = self-consistency check |W_BF - 1|")
@printf("%-12s %-6s %-14s %-14s %-14s\n", "x", "n", "anchor_relerr", "wronsk_relerr", "ref_psi_n")
println(repeat("-", 70))

worst_anchor = 0.0
worst_wronsk = 0.0
worst_anchor_label = ""
worst_wronsk_label = ""

global worst_anchor, worst_wronsk, worst_anchor_label, worst_wronsk_label
for x in xs
    global worst_anchor, worst_wronsk, worst_anchor_label, worst_wronsk_label
    nx = max(1, ceil(Int, x))
    Nmax = nx + 12
    psi_anchor = riccati_bessel_anchor(Float64(x), Nmax)
    psi_wronsk = riccati_bessel_wronskian(Float64(x), Nmax)
    psi_ref = riccati_bessel_wronskian(BigFloat(x), Nmax)

    # quick Wronskian self-consistency check at BF (vs χ from forward recurrence)
    xb = BigFloat(x)
    inv_xb = one(BigFloat) / xb
    chib = Vector{BigFloat}(undef, Nmax + 1)
    chib[1] = cos(xb)
    chib[2] = cos(xb)*inv_xb + sin(xb)
    for n in 1:(Nmax - 1)
        chib[n+2] = (2n+1)*inv_xb*chib[n+1] - chib[n]
    end
    Wb = psi_ref[1] * chib[2] - psi_ref[2] * chib[1]
    Wb_err = Float64(abs(Wb - 1))

    test_orders = unique([0, 1, max(1, cld(nx, 2)), nx, nx + 10])
    for n in test_orders
        ref = psi_ref[n + 1]
        rel_a = ref == 0 ? 0.0 : Float64(abs(BigFloat(psi_anchor[n + 1]) - ref) / abs(ref))
        rel_w = ref == 0 ? 0.0 : Float64(abs(BigFloat(psi_wronsk[n + 1]) - ref) / abs(ref))
        @printf("%-12.6g %-6d %-14.3e %-14.3e %-14.6g\n",
                x, n, rel_a, rel_w, Float64(ref))
        if rel_a > worst_anchor
            worst_anchor = rel_a
            worst_anchor_label = @sprintf("x=%.6g, n=%d", x, n)
        end
        if rel_w > worst_wronsk
            worst_wronsk = rel_w
            worst_wronsk_label = @sprintf("x=%.6g, n=%d", x, n)
        end
    end
    @printf("    [Wronskian self-consistency at BF1024: |W-1| = %.3e]\n", Wb_err)
end

println()
@printf("WORST anchor  : %.3e at %s\n", worst_anchor, worst_anchor_label)
@printf("WORST Wronsk. : %.3e at %s\n", worst_wronsk, worst_wronsk_label)

# ----------------------------------------------------------------------
# Robustness probe: scan |W_unnorm| / max(|ψ̃_0 χ_1|, |ψ̃_1 χ_0|) on a fine
# grid. The math says W_unnorm equals the Miller scale factor; if Miller
# is well-conditioned, |W_unnorm| should be of order 1/|true scale|, and
# we check it's never small relative to its component magnitudes.
# ----------------------------------------------------------------------
println()
println("Robustness probe: |W_unnorm| / max(|ψ̃_0 χ_1|, |ψ̃_1 χ_0|) on x ∈ [0.01, 100π]")

min_ratio = Inf
min_ratio_x = NaN
xs_grid = range(0.01, stop=100π, length=200_001)
for x in xs_grid
    global min_ratio, min_ratio_x
    T = Float64
    xf = T(x)
    s, c = sin(xf), cos(xf)
    inv_x = one(T) / xf
    psi_un = _miller_psi_unnorm(xf, 2)
    chi_0 = c
    chi_1 = c * inv_x + s
    a = psi_un[1] * chi_1
    b = psi_un[2] * chi_0
    W = a - b
    denom = max(abs(a), abs(b))
    if denom == 0
        continue
    end
    r = abs(W) / denom
    if r < min_ratio
        min_ratio = r
        min_ratio_x = xf
    end
end
@printf("min |W_unnorm|/max-component  = %.3e at x = %.6f\n", min_ratio, min_ratio_x)
@printf("eps(Float64)                  = %.3e\n", eps(Float64))
@printf("eps ratio (min_ratio/eps)     = %.3e\n", min_ratio / eps(Float64))

# ----------------------------------------------------------------------
# Deep-shadow Moon test: x=3638, m=2.2+0.02i, kr/x=1.0001, μ=1, BF-256
# ----------------------------------------------------------------------
println()
println("Deep-shadow Moon test (x=3638, m=2.2+0.02i, kr/x=1.0001, μ=1, BF-256)")
setprecision(BigFloat, 256)
let
    x = BigFloat(3638)
    m = Complex{BigFloat}(BigFloat("2.2"), BigFloat("0.02"))
    kr = x * BigFloat("1.0001")
    μ = BigFloat(1)
    φ = BigFloat(0)
    Er, Eθ, Eφ = Mie.mie_near_field(x, m, kr, μ, φ)
    @printf("|E|^2 (Wronskian, BF-256) = %.6e\n", Float64(abs2(Er) + abs2(Eθ) + abs2(Eφ)))
    @printf("E_r  = %s\n", string(Er))
    @printf("E_θ  = %s\n", string(Eθ))
    @printf("E_φ  = %s\n", string(Eφ))
end
