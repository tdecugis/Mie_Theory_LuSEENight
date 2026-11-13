module Mie

include("RiccatiBessel.jl")
using .RiccatiBessel
using KernelAbstractions

include("MieMultiFloats.jl")
using .MieMultiFloats

export riccati_bessel, log_derivative
export wiscombe_nmax, precision_nmax, near_field_nmax
export mie_coefficients, mie_efficiencies, mie_amplitudes
export mie_pec_coefficients, mie_pec_efficiencies, mie_pec_amplitudes
export mie_near_field, mie_near_field_cartesian

export mie_gpu_plan, mie_near_field_gpu

"""
    wiscombe_nmax(x) -> Int

Wiscombe (1980) Float64-era cutoff: `floor(x + 4·x^(1/3) + 2)`. Empirically
calibrated to absolute tail floor `|a_n|² + |b_n|² ≈ 10⁻¹⁴`. Sufficient for
Float64 efficiencies; under-truncates at higher precision.
"""
wiscombe_nmax(x::Real) = floor(Int, x + 4 * cbrt(x) + 2)

"""
    precision_nmax(x, ε) -> Int
    precision_nmax(x, ::Type{T<:AbstractFloat}) -> Int

Neves & Pisignano (2012, Opt. Lett. 37, 2418) precision-aware Mie series
truncation:

    N(x, ε) = x + 0.76·x^(1/3)·(−log₁₀ ε)^(2/3) − 4.1

`ε` is the absolute target on `|a_n|² + |b_n|²`. The type-keyed form uses
`eps(T)` so Float64 / Double64 / Float128 / BigFloat each get a truncation
floor matched to their roundoff. Matches Wiscombe to ~1 term at ε = 10⁻¹⁴.

Note: Le Ru & Allardice (2014, Appl. Opt. 53, 7224) show that far-field
properties (Q_ext, S₁, S₂) need a larger prefactor than Q_sca: their
Eq. 12 recommends `N_FF = x + 6.5·x^(1/3)` for far-field at Float64. The
type-keyed form below targets `eps(T)²` on `|a_n|²`, which gives a Float64
prefactor of 7.53 — comfortably above Le Ru's 6.5. Near-field properties
need a stricter criterion still — see [`near_field_nmax`](@ref).
"""
function precision_nmax(x::Real, ε::Real)
    x ≥ 0 || throw(ArgumentError("x must be non-negative"))
    0 < ε < 1 || throw(ArgumentError("ε must be in (0, 1)"))
    bump = 0.76 * cbrt(float(x)) * (-log10(float(ε)))^(2/3) - 4.1
    floor(Int, float(x) + bump)
end

"""
Type-keyed Mie-coefficient truncation. Targets `eps(T)²` on `|a_n|² + |b_n|²`
so the implied bound on `|a_n|` itself (which enters Q_ext, S₁, S₂ linearly)
reaches `eps(T)`. Computed via `-log10(eps(T)²) = 2·(-log10(eps(T)))` to dodge
underflow at very high precision.

LOAD-BEARING: dropping to `eps(T)` (one factor) gives a Float64 cubic prefactor
of only 4.83·x^(1/3), below Le Ru's `N_FF = 6.5·x^(1/3)` requirement — would
silently break Q_ext/S/g correctness even before considering near-field.
"""
function precision_nmax(x::Real, ::Type{T}) where {T<:AbstractFloat}
    x ≥ 0 || throw(ArgumentError("x must be non-negative"))
    neg_log10_eps_sq = 2 * Float64(-log10(eps(T)))
    bump = 0.76 * cbrt(float(x)) * neg_log10_eps_sq^(2/3) - 4.1
    floor(Int, float(x) + bump)
end

"""
    near_field_nmax(x, ε) -> Int
    near_field_nmax(x, ::Type{T<:AbstractFloat}) -> Int

Truncation for near-field surface-intensity calculations (Le Ru & Allardice
2014 Eq. 13). At Float64 (ε ≈ 10⁻¹⁶) reproduces the empirical fit
`N_NF = x + 11·x^(1/3) + 1`; at tighter ε the cubic prefactor scales as the
Neves-Pisignano `(-log₁₀ε)^(2/3)` form (anchor: 11 at ε = 10⁻¹⁶, giving
prefactor `1.73·(-log₁₀ε)^(2/3)`).

Le Ru's Fig. 3 shows that with Wiscombe-only truncation, near-field
intensities at large particles can be wrong by O(1). Use this default for any
near-field evaluation routine.

Type-keyed form targets `eps(T)` directly (not `eps(T)²` like
`precision_nmax`): Le Ru's calibration anchors at the property error level,
not the coefficient-squared level.
"""
function near_field_nmax(x::Real, ε::Real)
    x ≥ 0 || throw(ArgumentError("x must be non-negative"))
    0 < ε < 1 || throw(ArgumentError("ε must be in (0, 1)"))
    floor(Int, float(x) + 1.73 * cbrt(float(x)) * (-log10(float(ε)))^(2/3) + 1)
end

near_field_nmax(x::Real, ::Type{T}) where {T<:AbstractFloat} =
    near_field_nmax(x, eps(T))

# Real working type promoted from x and m.
_realtype(x::Real, m::Number) = float(promote_type(typeof(x), real(typeof(m))))
_realtype(x::Real)            = float(typeof(x))

# Default truncation: max(Wiscombe, Neves-Pisignano). Wiscombe is the floor
# (its `+2` constant keeps small-x sane; N-P's `-4.1` offset under-truncates
# below x ≈ 5 at Float64). At higher precision and moderate x, N-P kicks in.
_default_nmax(x::Real, m::Number) =
    max(wiscombe_nmax(x), precision_nmax(x, _realtype(x, m)))
_default_nmax(x::Real) =
    max(wiscombe_nmax(x), precision_nmax(x, _realtype(x)))

_default_nf_nmax(x::Real, m::Number) =
    max(wiscombe_nmax(x), near_field_nmax(x, _realtype(x, m)))

"""
Mie coefficients a_n, b_n for n = 1..N.

Uses the Cachorro & Salcedo (1991, arXiv physics/0103052, Eq. 6) reformulation
in which the rapidly-varying ratio ψ_n(x)/ξ_n(x) is factored out front, and the
inner numerator/denominator differences are between O(1) terms — avoiding the
catastrophic cancellation that afflicts the direct Bohren-Huffman form

    a_n = (Aa·ψ_n − ψ_{n-1}) / (Aa·ξ_n − ξ_{n-1})

at orders n approaching N_max for small/moderate size parameters. With

    A_n(z) := ψ_{n-1}(z)/ψ_n(z) = D_n^{BH}(z) + n/z
    B_n(z) := ξ_{n-1}(z)/ξ_n(z)

and y = m·x, the formulas read

    pref      = ψ_n(x) / ξ_n(x)
    Δ         = n·(y/x − x/y)
    a_n = pref · (Δ + x·A_n(y) − y·A_n(x)) / (Δ + x·A_n(y) − y·B_n(x))
    b_n = pref · (    y·A_n(y) − x·A_n(x)) / (    y·A_n(y) − x·B_n(x))
"""
function mie_coefficients(x::Real, m::Number, N::Integer = _default_nmax(x, m))
    N ≥ 1 || throw(ArgumentError("N must be positive"))
    T = _realtype(x, m)
    Tc = Complex{T}
    xf = T(x)
    mc = Tc(m)
    y  = mc * xf

    rb = riccati_bessel(xf, N)
    D  = log_derivative(y, N)               # D_n^{BH}(y),  n = 1..N
    Dx = log_derivative(complex(xf), N)     # D_n^{BH}(x),  n = 1..N (real arg, complexified for reuse)

    a = Vector{Tc}(undef, N)
    b = Vector{Tc}(undef, N)

    inv_y = one(Tc) / y
    inv_xf = one(T) / xf

    @inbounds for n in 1:N
        Tn   = T(n)
        psi_n   = rb.psi[n + 1]
        psi_nm1 = rb.psi[n]
        chi_n   = rb.chi[n + 1]
        chi_nm1 = rb.chi[n]
        xi_n    = complex(psi_n,   -chi_n)
        xi_nm1  = complex(psi_nm1, -chi_nm1)

        # Ratios ψ_{n-1}/ψ_n and ξ_{n-1}/ξ_n.
        # A_n(x) and A_n(y) come from the BH log-derivatives (well-conditioned).
        # B_n(x) is computed directly from the Riccati-Bessel arrays — for the
        # x ranges here, ξ_n is well-representable in F64 and the direct ratio
        # is well-conditioned.
        A_n_x = Dx[n] + Tn * inv_xf
        A_n_y = D[n]  + Tn * inv_y
        B_n_x = xi_nm1 / xi_n

        prefactor = psi_n / xi_n

        n_yx_minus_xy = Tn * (y * inv_xf - xf * inv_y)
        xA_n_y = xf * A_n_y
        yA_n_x = y  * A_n_x
        yA_n_y = y  * A_n_y
        xA_n_x = xf * A_n_x
        yB_n_x = y  * B_n_x
        xB_n_x = xf * B_n_x

        num_a = n_yx_minus_xy + xA_n_y - yA_n_x
        den_a = n_yx_minus_xy + xA_n_y - yB_n_x
        num_b = yA_n_y - xA_n_x
        den_b = yA_n_y - xB_n_x

        a[n] = prefactor * num_a / den_a
        b[n] = prefactor * num_b / den_b
    end

    return (a = a, b = b)
end

"Mie extinction, scattering, and absorption efficiencies."
function mie_efficiencies(x::Real, m::Number; N::Integer = _default_nmax(x, m))
    T = _realtype(x, m)
    xf = T(x)
    coeffs = mie_coefficients(xf, m, N)
    a, b = coeffs.a, coeffs.b

    s_ext = zero(T)
    s_sca = zero(T)
    @inbounds for n in 1:N
        w = T(2n + 1)
        s_ext += w * real(a[n] + b[n])
        s_sca += w * (abs2(a[n]) + abs2(b[n]))
    end
    pref = T(2) / (xf * xf)
    Q_ext = pref * s_ext
    Q_sca = pref * s_sca
    Q_abs = Q_ext - Q_sca
    return (Q_ext = Q_ext, Q_sca = Q_sca, Q_abs = Q_abs, nmax = N)
end

"""
    mie_amplitudes(x, m, μ; N) -> (S1, S2)

Far-field scattering amplitudes (Bohren-Huffman §4.4) at scattering cosine
μ = cos(θ):

    S_1(μ) = Σ_{n=1}^N (2n+1)/(n(n+1)) · (a_n π_n + b_n τ_n)
    S_2(μ) = Σ_{n=1}^N (2n+1)/(n(n+1)) · (a_n τ_n + b_n π_n)

with the angle functions

    π_n(μ) = P_n^1(μ) / sin θ,        τ_n(μ) = dP_n^1(μ)/dθ

generated from π_1=1, π_2=3μ and the upward recurrences
    π_n  = (2n−1)/(n−1) · μ · π_{n−1} − n/(n−1) · π_{n−2}
    τ_n  = n μ π_n − (n+1) π_{n−1}.

When `μ` is a vector, returns vectors `S1, S2` of the same length.
"""
function mie_amplitudes(x::Real, m::Number, μ::Real; N::Integer = _default_nmax(x, m))
    coeffs = mie_coefficients(x, m, N)
    return _amplitudes_at(μ, coeffs.a, coeffs.b)
end

function mie_amplitudes(x::Real, m::Number, μs::AbstractVector{<:Real};
                        N::Integer = _default_nmax(x, m))
    coeffs = mie_coefficients(x, m, N)
    Tc = eltype(coeffs.a)
    S1 = Vector{Tc}(undef, length(μs))
    S2 = Vector{Tc}(undef, length(μs))
    @inbounds for (i, μ) in enumerate(μs)
        s1, s2 = _amplitudes_at(μ, coeffs.a, coeffs.b)
        S1[i] = s1
        S2[i] = s2
    end
    return (S1 = S1, S2 = S2)
end

"""
    mie_pec_coefficients(x, N) -> (a, b)

Mie coefficients for a perfectly electric conductor (PEC) — the m → ∞ limit
of Bohren-Huffman:

    a_n = ψ_n'(x) / ξ_n'(x),    b_n = ψ_n(x) / ξ_n(x),

where ξ_n = ψ_n − i·χ_n with our convention χ_n = −x·y_n.
"""
function mie_pec_coefficients(x::Real, N::Integer = _default_nmax(x))
    N ≥ 1 || throw(ArgumentError("N must be positive"))
    T = _realtype(x)
    Tc = Complex{T}
    xf = T(x)
    rb = riccati_bessel(xf, N)

    a = Vector{Tc}(undef, N)
    b = Vector{Tc}(undef, N)

    @inbounds for n in 1:N
        ψn  = rb.psi[n + 1]
        χn  = rb.chi[n + 1]
        ψp  = rb.psi_prime[n + 1]
        χp  = rb.chi_prime[n + 1]
        ξn  = complex(ψn, -χn)
        ξp  = complex(ψp, -χp)
        a[n] = ψp / ξp
        b[n] = ψn / ξn
    end

    return (a = a, b = b)
end

"PEC efficiencies (m → ∞ limit). Q_abs ≡ 0 by construction."
function mie_pec_efficiencies(x::Real; N::Integer = _default_nmax(x))
    T = _realtype(x)
    xf = T(x)
    coeffs = mie_pec_coefficients(xf, N)
    a, b = coeffs.a, coeffs.b
    s_ext = zero(T)
    s_sca = zero(T)
    @inbounds for n in 1:N
        w = T(2n + 1)
        s_ext += w * real(a[n] + b[n])
        s_sca += w * (abs2(a[n]) + abs2(b[n]))
    end
    pref = T(2) / (xf * xf)
    Q_ext = pref * s_ext
    Q_sca = pref * s_sca
    return (Q_ext = Q_ext, Q_sca = Q_sca, Q_abs = Q_ext - Q_sca, nmax = N)
end

"PEC scattering amplitudes (m → ∞ limit)."
function mie_pec_amplitudes(x::Real, μ::Real; N::Integer = _default_nmax(x))
    coeffs = mie_pec_coefficients(x, N)
    return _amplitudes_at(μ, coeffs.a, coeffs.b)
end

function mie_pec_amplitudes(x::Real, μs::AbstractVector{<:Real};
                            N::Integer = _default_nmax(x))
    coeffs = mie_pec_coefficients(x, N)
    Tc = eltype(coeffs.a)
    S1 = Vector{Tc}(undef, length(μs))
    S2 = Vector{Tc}(undef, length(μs))
    @inbounds for (i, μ) in enumerate(μs)
        s1, s2 = _amplitudes_at(μ, coeffs.a, coeffs.b)
        S1[i] = s1; S2[i] = s2
    end
    return (S1 = S1, S2 = S2)
end

function _amplitudes_at(μ::Real, a::AbstractVector{<:Complex}, b::AbstractVector{<:Complex})
    N = length(a)
    Tc = eltype(a)
    T  = real(Tc)
    μf = T(μ)

    π_nm1 = zero(T)       # π_0 ≡ 0
    π_n   = one(T)        # π_1
    S1 = zero(Tc)
    S2 = zero(Tc)

    @inbounds for n in 1:N
        τ_n  = T(n) * μf * π_n - T(n + 1) * π_nm1
        coef = T(2n + 1) / T(n * (n + 1))
        S1 += coef * (a[n] * π_n + b[n] * τ_n)
        S2 += coef * (a[n] * τ_n + b[n] * π_n)
        if n < N
            π_np1 = (T(2n + 1) / T(n)) * μf * π_n -
                    (T(n + 1)  / T(n)) * π_nm1
            π_nm1 = π_n
            π_n   = π_np1
        end
    end

    return S1, S2
end

# ---------------------------------------------------------------------------
# Near-field: pointwise external E(r,θ,φ) for an x-polarized plane wave on +z
# ---------------------------------------------------------------------------

"""
    mie_near_field(a, b, kr, μ, φ) -> (E_r, E_θ, E_φ)

Near-field at a single point using pre-computed Mie coefficients `a`, `b`
(from [`mie_coefficients`](@ref)). Skips the coefficient computation — use
this overload when evaluating at many `(kr, μ, φ)` for fixed `(x, m)`, e.g.
a grid scan, to avoid recomputing the same recurrence per pixel.
"""
function mie_near_field(a::AbstractVector{<:Complex}, b::AbstractVector{<:Complex},
                        kr::Real, μ::Real, φ::Real)
    N_mie = length(a)
    length(b) == N_mie || throw(ArgumentError("a and b must have equal length"))
    T   = float(real(eltype(a)))
    Tc  = Complex{T}
    krf = T(kr)
    μf  = T(μ)
    φf  = T(φ)

    rb  = riccati_bessel(krf, N_mie)
    ψ   = rb.psi;  ψp = rb.psi_prime
    χ   = rb.chi;  χp = rb.chi_prime

    inv_kr = one(T) / krf
    cosφ   = cos(φf)
    sinφ   = sin(φf)
    sinθ   = sqrt(max(zero(T), one(T) - μf*μf))

    sin_phase, cos_phase = RiccatiBessel.wide_sincos(krf * μf)
    phase_inc = complex(cos_phase, sin_phase)
    Er = sinθ * cosφ * phase_inc
    Eθ = μf   * cosφ * phase_inc
    Eφ = -sinφ        * phase_inc

    π_nm1 = zero(T)
    π_n   = one(T)
    i_pow = Tc(0, 1)

    @inbounds for n in 1:N_mie
        Tn  = T(n)
        τ_n = Tn * μf * π_n - T(n + 1) * π_nm1
        En  = i_pow * (T(2n + 1) / (Tn * T(n + 1)))

        ψn  = ψ[n + 1];  ψpn = ψp[n + 1]
        χn  = χ[n + 1];  χpn = χp[n + 1]
        ξn  = complex(ψn,  -χn)
        ξpn = complex(ψpn, -χpn)

        z3  = ξn  * inv_kr
        dz3 = ξpn * inv_kr

        nnp1    = Tn * T(n + 1)
        cosφ_πn = cosφ * π_n
        cosφ_τn = cosφ * τ_n
        sinφ_πn = sinφ * π_n
        sinφ_τn = sinφ * τ_n
        sinθ_πn = sinθ * π_n

        an = a[n]; bn = b[n]
        Er += En * (Tc(0, 1) * an * nnp1 * cosφ * sinθ_πn * z3 * inv_kr)
        Eθ += En * (Tc(0, 1) * an * cosφ_τn * dz3 - bn * cosφ_πn * z3)
        Eφ += En * (-Tc(0, 1) * an * sinφ_πn * dz3 + bn * sinφ_τn * z3)

        if n < N_mie
            π_np1 = (T(2n + 1) / Tn) * μf * π_n - (T(n + 1) / Tn) * π_nm1
            π_nm1 = π_n
            π_n   = π_np1
            i_pow *= Tc(0, 1)
        end
    end

    return (Er, Eθ, Eφ)
end

"""
    mie_near_field(x, m, kr, μ, φ; N) -> (E_r, E_θ, E_φ)

Total external electric field (incident + scattered) in spherical components at
point `(kr, θ, φ)` outside a sphere of size parameter `x` and refractive index
`m`, illuminated by an x-polarized plane wave on +z with unit amplitude
`E_0 = 1`.

Convention: BH `exp(-iωt)`, `h_n^(1)` outgoing, `m = n + ik` for absorbing
media.
- `x = ka` (boundary size parameter); `kr ≥ x` required.
- `μ = cos θ` where θ is the polar angle from +z (propagation direction).
- `φ` is azimuthal angle from +x (polarization direction).
- Returns `NTuple{3, Complex{T}}` with
  `T = float(promote_type(typeof(x), real(typeof(m))))`.

Uses the Bohren-Huffman (1983) §4.4 series for the *scattered* field only:
- E_sca = Σ E_n (i a_n N_e1n^(3) − b_n M_o1n^(3))   (BH 4.45)
with `E_n = i^n (2n+1)/(n(n+1))`. The *incident* plane wave is added in
closed form (rotation of `x̂ exp(ikz)` to spherical), avoiding the slow
convergence of its spherical-harmonic expansion at large `kr`.

Analytic incident (BH 4.21 in Cartesian, projected to spherical):

    E_r_inc = sin θ cos φ · exp(i kr μ)
    E_θ_inc = cos θ cos φ · exp(i kr μ)
    E_φ_inc = -sin φ      · exp(i kr μ)

Default `N = max(near_field_nmax(x, T), wiscombe_nmax(x))` — anchored to `x`,
which is correct because the scattered series tail is bounded by `|a_n|`,
`|b_n|` (decaying for `n ≳ x`).
"""
function mie_near_field(x::Real, m::Number, kr::Real, μ::Real, φ::Real;
                        N::Integer = _default_nf_nmax(x, m))
    N ≥ 1 || throw(ArgumentError("N must be positive"))
    kr ≥ x || throw(DomainError(kr, "near-field requires kr ≥ x (outside sphere)"))
    T  = _realtype(x, m)
    Tc = Complex{T}
    xf = T(x); mc = Tc(m)
    N_mie  = min(N, _default_nmax(xf, mc))
    coeffs = mie_coefficients(xf, mc, N_mie)
    return mie_near_field(coeffs.a, coeffs.b, T(kr), T(μ), T(φ))
end

"""
    mie_near_field_cartesian(a, b, kr, μ, φ) -> (E_x, E_y, E_z)
    mie_near_field_cartesian(x, m, kr, μ, φ; N) -> (E_x, E_y, E_z)

Same as [`mie_near_field`](@ref) but rotated to Cartesian basis using the
standard (ê_r, ê_θ, ê_φ) → (x̂, ŷ, ẑ) transformation:

    ê_r = ( sin θ cos φ,  sin θ sin φ,  cos θ)
    ê_θ = ( cos θ cos φ,  cos θ sin φ, -sin θ)
    ê_φ = (-sin φ,        cos φ,        0    )
"""
function mie_near_field_cartesian(a::AbstractVector{<:Complex}, b::AbstractVector{<:Complex},
                                  kr::Real, μ::Real, φ::Real)
    Er, Eθ, Eφ = mie_near_field(a, b, kr, μ, φ)
    T   = float(real(eltype(a)))
    μf  = T(μ); φf = T(φ)
    sinθ = sqrt(max(zero(T), one(T) - μf*μf))
    cosθ = μf; cosφ = cos(φf); sinφ = sin(φf)
    Ex = sinθ*cosφ*Er + cosθ*cosφ*Eθ - sinφ*Eφ
    Ey = sinθ*sinφ*Er + cosθ*sinφ*Eθ + cosφ*Eφ
    Ez = cosθ*Er      - sinθ*Eθ
    return (Ex, Ey, Ez)
end

function mie_near_field_cartesian(x::Real, m::Number, kr::Real, μ::Real, φ::Real;
                                  N::Integer = _default_nf_nmax(x, m))
    Er, Eθ, Eφ = mie_near_field(x, m, kr, μ, φ; N = N)
    T = _realtype(x, m)
    μf = T(μ); φf = T(φ)
    sinθ = sqrt(max(zero(T), one(T) - μf*μf))
    cosθ = μf; cosφ = cos(φf); sinφ = sin(φf)
    Ex = sinθ*cosφ*Er + cosθ*cosφ*Eθ - sinφ*Eφ
    Ey = sinθ*sinφ*Er + cosθ*sinφ*Eθ + cosφ*Eφ
    Ez = cosθ*Er      - sinθ*Eθ
    return (Ex, Ey, Ez)
end

include("GPU.jl")

end # module
