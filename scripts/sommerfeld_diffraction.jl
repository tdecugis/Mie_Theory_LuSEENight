#
# Sommerfeld-Lommel diffraction theory for an opaque sphere
# Based on "Diffraction of light by an opaque sphere" (Sommergren & Weaver, 1990)
#
# Provides Lommel functions and diffraction intensity calculations
#

module SommerfeldDiffraction

using SpecialFunctions: besselj

export lommel_V, lommel_U, diffraction_intensity

"""
    lommel_V(n::Int, u::Float64, v::Float64; terms::Int=100) -> Float64

Two-argument Lommel function of the first kind:
V_n(u,v) = Σ_{m=0}^∞ (-1)^m (v/u)^(n+2m) J_{n+2m}(v)
"""
function lommel_V(n::Int, u::Float64, v::Float64; terms::Int=100)
    result = 0.0
    for m in 0:(terms-1)
        order = n + 2m
        coeff = (-1)^m * (v/u)^order
        j_order = besselj(order, v)
        term = coeff * j_order
        result += term
        # Early termination if term is negligible
        if abs(term) < 1e-15 * abs(result)
            break
        end
    end
    return result
end

"""
    lommel_U(n::Int, u::Float64, v::Float64; terms::Int=100) -> Float64

Two-argument Lommel function of the second kind:
U_n(u,v) = Σ_{m=0}^∞ (-1)^m (u/v)^(n+2m) J_{n+2m}(v)
"""
function lommel_U(n::Int, u::Float64, v::Float64; terms::Int=100)
    result = 0.0
    for m in 0:(terms-1)
        order = n + 2m
        coeff = (-1)^m * (u/v)^order
        j_order = besselj(order, v)
        term = coeff * j_order
        result += term
        # Early termination if term is negligible
        if abs(term) < 1e-15 * abs(result)
            break
        end
    end
    return result
end

"""
    diffraction_intensity(k::Float64, a::Float64, s::Float64, z::Float64, d::Float64=384400.0) -> Float64

Compute diffraction intensity using Sommerfeld-Lommel theory.

Parameters:
- k: wavenumber = 2π/λ (in km⁻¹)
- a: sphere radius (in km)
- s: transverse distance from optical axis (in km)
- z: distance from sphere center along optical axis (in km)
- d: distance from source to sphere center (in km, default 384400 km for Earth-Moon)

Returns: |E|² intensity
"""
function diffraction_intensity(k::Float64, a::Float64, s::Float64, z::Float64, d::Float64=384400.0)
    # Compute Sommerfeld parameters
    # v = (k*a*s)/z
    # u = k*a² * (z+d)/(z*d)

    eps = 1e-10
    z_safe = z > eps ? z : eps  # Avoid division by zero or very small z

    v = (k * a * s) / z_safe
    u = (k * a^2) * (z_safe + d) / (z_safe * d)

    # Determine if in shadow or illuminated region
    # Shadow region: s < a (or s < sphere radius)
    # Illuminated region: s > a
    # Here we use v as a proxy: smaller v ~ shadow region

    # Use more terms near boundary (v ≈ u) for better convergence
    margin = 0.1 * u
    near_boundary = abs(v - u) < margin

    if v < u  # Shadow region
        # I(s,z) = 1/(z+d)² * [V_0(u,v)² + V_1(u,v)²]
        n_terms = near_boundary ? 1000 : 150
        V0 = lommel_V(0, u, v; terms=n_terms)
        V1 = lommel_V(1, u, v; terms=n_terms)

        normalization = 1/(s^2 + z_safe^2 + d^2)
        intensity = (1/(z_safe^2 + d^2)) * (abs2(V0) + abs2(V1)) / normalization
    else  # Illuminated region (s > a approximately)
        # I(s,z) = 1/(z+d)² * [1 + U_1² + U_2² - 2*U_1*sin(...) - 2*U_2*cos(...)]
        n_terms = near_boundary ? 1000 : 200

        # Compute U1 and U2 directly
        U1 = 0.0
        U2 = 0.0
        for m in 0:(n_terms-1)
            U1 += (-1)^m * (u/v)^(1 + 2*m) * besselj(1 + 2*m, v)
            U2 += (-1)^m * (u/v)^(3 + 2*m) * besselj(2*m, v)
        end

        phase = (u^2 + v^2) / (2*u)
        sin_phase = sin(phase)
        cos_phase = cos(phase)

        normalization = 1/(s^2 + z_safe^2 + d^2)
        intensity = (1/(z_safe^2 + d^2)) * (1.0 + U1^2 + U2^2 - 2*U1*sin_phase - 2*U2*cos_phase) / normalization
    end

    return max(intensity, 0.0)  # Ensure non-negative
end

end # module
