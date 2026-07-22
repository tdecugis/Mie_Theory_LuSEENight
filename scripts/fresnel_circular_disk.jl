#
# Validate Mie code reproduces Fresnel circular-disk diffraction in the far field.
#
# Two checks:
#
#   (A) On-axis Poisson spot.  For a circular obstacle of radius a in the
#       Fresnel approximation, the on-axis intensity behind the obstacle is
#       restored to the unobstructed value (|E|^2 = 1) at all distances d > 0
#       (Babinet + Lommel).  The transition from "near-field surface skin"
#       (|E|^2 small) to "Poisson spot" (|E|^2 ~ 1) happens at the first
#       Fresnel zone, d ~ a^2 / lambda  =>  kr/x ~ x/(2*pi).
#
#       Test: at x=100 PEC, sweep kr/x from 1.001 to 1000 on axis (mu=1).
#
#   (B) Off-axis Fresnel zone fringes.  At distance d behind the disk, the
#       transverse pattern shows alternating bright/dark Fresnel rings.
#       For a circular OBSTACLE of radius a, the on-axis intensity is 1 and
#       the off-axis intensity oscillates with radius rho via the Lommel
#       functions.  At distance d with u = k a^2 / d, w = k a rho / d,
#
#         E_obstacle / E_inc = exp(i*u/2) * (cos(...)+i sin(...)) ... [Lommel]
#
#       For our test we use the simpler scaling form:
#         (rho / a) at the n-th Fresnel zone is sqrt(n / u) for u >> 1.
#
# Far-field reference is Fresnel-Kirchhoff (scalar). Mie EM has polarization
# corrections that are O(1/x) at the Fresnel distance, so we expect ~few-%
# agreement at x=100 and better at larger x.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

# Local J_1 implementation. Series for |x| <= 8, asymptotic for |x| > 8.
# Sufficient for the diagnostic ranges here.
function bessel_j1(x::Float64)
    ax = abs(x)
    if ax < 8.0
        # Power series J_1(x) = (x/2) * sum_{k=0}^inf (-1)^k / (k! (k+1)!) * (x^2/4)^k
        z = x / 2
        z2 = z * z
        term = z
        s = z
        for k in 1:60
            term *= -z2 / (k * (k + 1))
            s += term
            if abs(term) < 1e-18 * abs(s)
                break
            end
        end
        return s
    else
        # Asymptotic large-argument form
        z = 8 / ax
        z2 = z * z
        # Coefficients from Abramowitz & Stegun 9.4.6
        p = 1.0 + z2*(0.183105e-2 - z2*(0.3516396496e-4 - z2*(0.2457520174e-5 - z2*0.240337019e-6)))
        q = 0.04687499995 - z2*(0.2002690873e-3 - z2*(0.8449199096e-5 - z2*(0.88228987e-6 - z2*0.105787412e-6)))
        ans = sqrt(0.636619772 / ax) * (cos(ax - 0.75π) * p - z * sin(ax - 0.75π) * q)
        return x < 0 ? -ans : ans
    end
end

const besselj_1 = bessel_j1

# ---------- (A) on-axis Poisson spot at x=100 PEC ----------

x_a   = 100.0
m_pec = 100.0 + 1.0im

# kr/x sweep, log-spaced from "skin" through the Fresnel/Poisson transition
# (kr/x ~ x/(2*pi) ~ 16) into far field.
krx_list_a = [1.001, 1.01, 1.1, 1.5, 2.0, 5.0, 10.0, 16.0, 25.0, 50.0,
              100.0, 200.0, 500.0, 1000.0]

println("="^88)
println("(A) On-axis Poisson spot recovery at x = ", x_a, ", PEC m = ", m_pec)
println("    (Fresnel transition at kr/x ~ x/(2*pi) = ", round(x_a/(2π), digits=2), ")")
println("="^88)
@printf "%-10s  %-15s  %-15s  %-12s\n" "kr/x" "|E|^2 PEC" "dev from 1" "dB"
println("-"^60)
for krx in krx_list_a
    kr = krx * x_a
    Er, Eth, Eph = mie_near_field(x_a, m_pec, kr, 1.0, 0.0)
    I = abs2(Er) + abs2(Eth) + abs2(Eph)
    dev = I - 1.0
    @printf "%-10.4f  %-15.6e  %-15.3e  %-12.3f\n" krx I dev (10*log10(max(I,1e-300)))
end

println()
println("Expected: |E|^2 -> 1 (Poisson spot) for kr/x past the Fresnel transition (~16).")
println()

# ---------- (B) off-axis Fresnel zone fringes ----------
# Setup: x=100 PEC, kr/x fixed in the far Fresnel regime, sweep mu near 1.
# In Fresnel approximation:
#   r_obs = (kr/x) * R, d = r_obs - R = R*(kr/x - 1)
#   On-axis Fresnel parameter u = k * a^2 / d = x * R / d = x / (kr/x - 1)
# In the Fraunhofer regime, the diffraction pattern of a circular disk gives
# the Airy pattern (after Babinet, the disk pattern is dominated by the
# central Poisson + first dark ring at rho = 1.22 * lambda * d / (2a) for the
# aperture-equivalent problem).
#
# The first dark ring of the Airy pattern of a circular APERTURE of radius a
# is at rho_dark = 1.22 * lambda * d / (2a) = 1.22 * pi * d / (k * a)
# In angular units: theta_dark = 1.22 * pi / x  (in radians, from forward axis)
# For an obstacle (Babinet), the ring pattern is the same up to constants.

# We pick kr/x = 100 (well into Fresnel/Fraunhofer regime for x=100).
krx_b = 100.0
kr_b  = krx_b * x_a
d_b   = (krx_b - 1) * 1.0  # in units of R (since R is implicit, take R=1)
u_b   = x_a / (krx_b - 1)
println("="^88)
println("(B) Off-axis pattern at x = ", x_a, ", PEC, kr/x = ", krx_b)
println("    Fresnel u = k*a^2/d = ", round(u_b, digits=3),
        "    (Airy first dark ring at theta ~ 1.22*pi/x = ", round(1.22*π/x_a, digits=4), " rad)")
println("="^88)

# theta sweep covering the Airy main lobe and a couple of zones
theta_list = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05,
              0.06, 0.08, 0.10, 0.12, 0.15, 0.20]

@printf "%-10s  %-12s  %-15s  %-15s  %-15s\n" "theta(rad)" "mu" "|E|^2 Mie" "Airy disk |E|^2" "dB"
println("-"^80)
for theta in theta_list
    mu = cos(theta)
    Er, Eth, Eph = mie_near_field(x_a, m_pec, kr_b, mu, 0.0)
    I = abs2(Er) + abs2(Eth) + abs2(Eph)

    # Babinet: E_disk = E_inc - E_aperture.  Far-field of circular aperture
    # of radius a illuminated by plane wave is the Airy pattern:
    #   E_aperture / E_inc = (2 J1(x sin theta) / (x sin theta)) * exp(...)
    # On axis (theta=0), |E_aperture| = 1, so |E_disk| = 0... but that's far
    # field. In Fresnel near zone the on-axis gives Poisson (|E|^2 = 1).
    # The relevant "disk" pattern at distance d is:
    #   E_disk(theta) / E_inc = 1 - (2 J1(x sin theta) / (x sin theta))   (Fraunhofer disk)
    # So |E_disk|^2 has a Poisson peak on axis (=1) and the first MINIMUM at
    # the first zero of  1 - 2J1(x s)/(x s),  i.e., where 2J1(z)/z = 1 (z=0).
    # Actually for a disk, the more informative form uses LOMMEL functions
    # at finite Fresnel number.  Approximate Fraunhofer estimate for a disk
    # in the on-axis main lobe:
    z = x_a * sin(theta)
    if z < 1e-10
        airy_aperture = 1.0
    else
        airy_aperture = 2 * bessel_j1(z) / z
    end
    # Disk in Fraunhofer: |E_disk/E_inc|^2 ~ |1 - airy_aperture|^2  (cf. Babinet)
    # but this only matches Fresnel/Lommel for d >> a (which we have here).
    I_disk_fraunhofer = (1.0 - airy_aperture)^2

    @printf "%-10.4f  %-12.6f  %-15.6e  %-15.6e  %-15.3f\n" theta mu I I_disk_fraunhofer (10*log10(max(I,1e-300)))
end

println()
println("Expected: on-axis (theta=0) |E|^2 -> 1 (Poisson). Off-axis pattern follows")
println("the Babinet-Fraunhofer scaling |1 - 2*J1(x sin theta)/(x sin theta)|^2 in")
println("the limit of large kr/x.  Match should be ~few-% at x=100.")
