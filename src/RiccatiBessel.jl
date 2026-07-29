module RiccatiBessel

using DoubleFloats: Double64

export riccati_bessel, log_derivative

"""
    wide_sincos(x)

`sincos` with a portable large-argument path for `Double64`.  DoubleFloats.jl
delegates large-angle reduction to libquadmath, which is unavailable on
aarch64 Linux.  Only the two initial recurrence seeds need transcendental
evaluation, so an MPFR-backed reduction has negligible cost relative to a
Moon-scale Mie series.
"""
wide_sincos(x::Real) = sincos(x)

function wide_sincos(x::Double64)
    setprecision(BigFloat, 160) do
        s, c = sincos(BigFloat(x))
        return Double64(s), Double64(c)
    end
end

"""
    riccati_bessel(x::Real, N::Integer)

Computes the Riccati-Bessel functions ψ_n(x) = x·j_n(x) and χ_n(x) = −x·y_n(x), and their
derivatives,for a given order N and argument x. Returns `(psi, chi, psi_prime, chi_prime)`, each a
`Vector{T}` with `T = float(typeof(x))`; index `n+1` holds order `n`.

Stability:
- ψ_n: forward recurrence is unstable for n ≳ x. Miller's downward algorithm
  (seed at N_start > N with j_{N_start+1} = 0, j_{N_start} = 1, recurse down,
  then rescale so ψ_0 = sin(x)).
- χ_n: forward recurrence is stable for all n.
- Derivatives via the identity f_n'(x) = f_{n-1}(x) − (n/x) f_n(x).
"""
function riccati_bessel(x::Real, N::Integer)
    N ≥ 0 || throw(ArgumentError("N must be non-negative"))
    T = float(typeof(x))
    xf = T(x)

    psi       = Vector{T}(undef, N + 1)
    chi       = Vector{T}(undef, N + 1)
    psi_prime = Vector{T}(undef, N + 1)
    chi_prime = Vector{T}(undef, N + 1)

    s, c = wide_sincos(xf)
    inv_x = one(T) / xf

    # χ_n via forward recurrence (stable for all n). chi_0 = cos(x) and chi_1 = cos(x)/x 
    chi[1] = c
    if N ≥ 1
        chi[2] = c * inv_x + s
        for n in 1:(N - 1)
            chi[n + 2] = (2n + 1) * inv_x * chi[n + 1] - chi[n]
        end
    end

    # ψ_n via Miller's downward recurrence. The seed order must be in the
    # decaying regime (n ≳ x), so N_start exceeds both N and x.
    if N == 0
        psi[1] = s
    elseif N + ceil(Int, sqrt(40.0 * N + 100)) < xf
        # Far-field regime: N is well below the turning point at n ≈ x, so
        # forward recurrence on ψ_n is stable for every n we need. Skip Miller
        # entirely (Miller cost scales with x, not N).
        psi[1] = s
        psi[2] = s * inv_x - c
        for n in 1:(N - 1)
            psi[n + 2] = (2n + 1) * inv_x * psi[n + 1] - psi[n]
        end
        # Derivatives via the same identity (computed below). Skip Miller block.
        @inbounds for n in 1:N
            psi_prime[n + 1] = psi[n] - n * inv_x * psi[n + 1]
        end
        psi_prime[1] = c
        chi_prime[1] = -s
        @inbounds for n in 1:N
            chi_prime[n + 1] = chi[n] - n * inv_x * chi[n + 1]
        end
        return (psi = psi, chi = chi, psi_prime = psi_prime, chi_prime = chi_prime)
    else
        active = max(N, ceil(Int, xf))
        N_start = active + max(15, ceil(Int, sqrt(40.0 * active)))
        # Rescale on near-overflow. For Float64 this fires when the unnormalised
        # j_n drift up to ~1e100; for BigFloat (unbounded exponent) it rarely
        # fires but is harmless when it does.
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
                @inbounds for i in (n + 1):(N + 1)
                    psi[i] *= rescale_inv
                end
            end
            if n - 1 ≤ N
                psi[n] = xf * j_nm1
            end
            j_np1 = j_n
            j_n   = j_nm1
        end

        # Wronskian normalization: ψ_n χ_{n+1} - ψ_{n+1} χ_n = 1 identically.
        # Provably well-conditioned for all real x (no zeros, no cancellation).
        chi_0 = c                  # cos(x)
        chi_1 = c * inv_x + s      # cos(x)/x + sin(x)
        W_unnorm = psi[1] * chi_1 - psi[2] * chi_0
        scale = one(T) / W_unnorm
        @inbounds for i in 1:(N + 1)
            psi[i] *= scale
        end
        psi[1] = s                 # closed form, exact
    end

    # Derivatives via f_n'(x) = f_{n-1}(x) − (n/x) f_n(x).
    psi_prime[1] = c       # ψ_0' = cos(x)
    chi_prime[1] = -s      # χ_0' = −sin(x)
    for n in 1:N
        psi_prime[n + 1] = psi[n] - n * inv_x * psi[n + 1]
        chi_prime[n + 1] = chi[n] - n * inv_x * chi[n + 1]
    end

    return (psi = psi, chi = chi, psi_prime = psi_prime, chi_prime = chi_prime)
end

"""
    log_derivative(y::Number, N::Integer) -> Vector{Complex{T}}

Logarithmic derivative D_n(y) = ψ_n'(y)/ψ_n(y) for n = 1..N, with
`T = float(real(typeof(y)))`.

Strategy:
1. Pick a Lentz starting order `N0 ≥ max(N, ⌈|y|⌉)`. In this regime
   ψ_n(y) is decaying (n ≳ |y|), so the continued fraction
       ψ_{N0-1}/ψ_{N0} = (2N0+1)/y − 1/((2N0+3)/y − 1/(…))
   converges in O(1) Lentz iterations.
2. Compute D_{N0} = ψ_{N0-1}/ψ_{N0} − N0/y.
3. Apply the (stable) downward recurrence
       D_{n-1} = n/y − 1 / (D_n + n/y)
   from `N0` down to 1, storing D_n for n = 1..N.
"""
function log_derivative(y::Number, N::Integer)
    N ≥ 1 || throw(ArgumentError("N must be positive"))
    T = float(real(typeof(y)))
    Tc = Complex{T}
    yc = Tc(y)
    inv_y = one(Tc) / yc
    abs_y = abs(yc)

    N0 = max(N, ceil(Int, abs_y)) + 15

    # --- Lentz's modified algorithm for r_{N0} = ψ_{N0-1}/ψ_{N0} ---
    # CF: r_{N0} = a_0 + b_0/(a_1 + b_1/(a_2 + ...))  with a_k = (2(N0+k)+1)/y, b_k = -1.
    TINY = Tc(floatmin(T))
    eps_tol = 100 * eps(T)
    max_iter = 10_000

    a0 = (2 * N0 + 1) * inv_y
    f  = iszero(a0) ? TINY : a0
    Cn = f
    Dn = zero(Tc)

    converged = false
    @inbounds for k in 1:max_iter
        ak = (2 * (N0 + k) + 1) * inv_y
        Dn_inv = ak - Dn
        if iszero(Dn_inv); Dn_inv = TINY; end
        Dn = one(Tc) / Dn_inv

        Cn_new = ak - one(Tc) / Cn
        if iszero(Cn_new); Cn_new = TINY; end
        Cn = Cn_new

        delta = Cn * Dn
        f *= delta
        if abs(delta - 1) < eps_tol
            converged = true
            break
        end
    end
    converged || throw(ErrorException("Lentz CF did not converge (|y|=$abs_y, N=$N, N0=$N0)"))

    # --- Downward recurrence from N0 to 1 ---
    D = Vector{Tc}(undef, N)
    Dn = f - N0 * inv_y          # D_{N0}
    @inbounds for n in N0:-1:2
        n_over_y = n * inv_y
        Dn_prev = n_over_y - one(Tc) / (Dn + n_over_y)
        if n - 1 ≤ N
            D[n - 1] = Dn_prev
        end
        Dn = Dn_prev
    end
    return D
end

end # module
