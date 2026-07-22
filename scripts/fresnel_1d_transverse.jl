#
# 1D transverse Fresnel scan at fixed z behind a circular obstacle.
#
# Geometry (PHYSICAL, plane wave from -z, sphere of radius R at origin):
#   observer at (rho, 0, z),  with z >> R,  rho swept across the screen
#   r = sqrt(z^2 + rho^2),  mu = cos(theta) = z / r,  phi = 0
#   geometric shadow = {|rho| < R}  (cylindrical)
#
# Reference (Fresnel-Kirchhoff for a CIRCULAR OBSTACLE):
#   Babinet: E_disk = E_inc - E_aperture
#   E_aperture(rho, z) / E_inc = -i * exp(i k rho^2/(2z)) * I_F
#       where I_F = integral_0^{v_max} J_0(rho_n * v) * exp(i v^2/2) v dv
#             v_max = R * sqrt(k/z),   rho_n = rho * sqrt(k/z)
#   |E_disk/E_inc|^2 = |1 + i*exp(i*rho_n^2/2)*I_F|^2
#
# On axis (rho=0): I_F = -i*(exp(i*v_max^2/2) - 1), giving |E_disk|^2 = 1
# (Poisson spot, exact in Fresnel).
#
# Test setup: x = 100, PEC m = 100+1i, z = z_norm * R for z_norm in {16, 50}.
# z_norm = 16 ~ x/(2*pi):     Fresnel transition (where Poisson spot emerges)
# z_norm = 50:                deeper Fresnel, fewer oscillations.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

# ----- J_0 and Fresnel-Kirchhoff disk reference -----------------------------

function bessel_j0(x::Float64)
    ax = abs(x)
    if ax < 8.0
        z2 = (x/2)^2
        s = 1.0
        term = 1.0
        for k in 1:60
            term *= -z2 / (k * k)
            s += term
            if abs(term) < 1e-18 * abs(s)
                break
            end
        end
        return s
    else
        z = 8 / ax
        z2 = z * z
        p = 1.0 - z2*(0.1098628627e-2 - z2*(0.2734510407e-4 - z2*(0.2073370639e-5 - z2*0.2093887211e-6)))
        q = -0.1562499995e-1 + z2*(0.1430488765e-3 - z2*(0.6911147651e-5 - z2*(0.7621095161e-6 - z2*0.934935152e-7)))
        return sqrt(0.636619772/ax) * (cos(ax - 0.25π) * p - z * sin(ax - 0.25π) * q)
    end
end

# I_F(v_max, rho_n) = integral_0^{v_max} J_0(rho_n * v) * exp(i v^2/2) v dv
# Computed via composite Simpson with adaptive number of points.
function disk_integral(v_max::Float64, rho_n::Float64)
    n = max(2000, ceil(Int, 400 * v_max + 200 * rho_n))
    if isodd(n); n += 1; end
    h = v_max / n
    s = ComplexF64(0)
    for i in 0:n
        v = i * h
        w = (i == 0 || i == n) ? 1.0 : (isodd(i) ? 4.0 : 2.0)
        integrand = bessel_j0(rho_n * v) * cis(v^2 / 2) * v
        s += w * integrand
    end
    return s * h / 3
end

# |E_disk(rho, z) / E_inc|^2 in Fresnel approximation, for an opaque circular
# obstacle of radius a at the origin, illuminated by plane wave on +z.
#   k_a := k * a,  z_norm := z / a,  rho_norm := rho / a
function disk_intensity(k_a::Float64, z_norm::Float64, rho_norm::Float64)
    # k*a^2/z = k_a / z_norm
    v_max = sqrt(k_a / z_norm)
    rho_n = rho_norm * sqrt(k_a / z_norm)
    I_F = disk_integral(v_max, rho_n)
    phase = cis(rho_n^2 / 2)
    val = 1 + im * phase * I_F
    return abs2(val)
end

# ----- Mie 1D scan ----------------------------------------------------------

x_val = 100.0
m_pec = 100.0 + 1.0im

function run_scan(z_norm::Float64)
    println("="^88)
    println("1D transverse Fresnel scan, x = ", x_val, ", PEC, z/R = ", z_norm)
    println("Geometric shadow boundary at rho/R = 1.")
    println("="^88)
    @printf "%-10s  %-8s  %-12s  %-15s  %-15s  %-10s  %-10s\n" "rho/R" "theta(°)" "kr" "|E|^2 Mie" "|E|^2 Fresnel" "Mie dB" "Fresnel dB"
    println("-"^110)

    # rho/R values: through the shadow center, the shadow boundary, and outside
    rho_norm_list = vcat(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95],
        [1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0, 2.5, 3.0]
    )

    for rho_norm in rho_norm_list
        # Mie evaluation at (rho, z)
        z_phys  = z_norm * x_val          # dimensional with k=1, R=x_val
        rho_phys = rho_norm * x_val
        r = sqrt(z_phys^2 + rho_phys^2)   # k*r value
        mu = z_phys / r
        kr = r

        Er, Eth, Eph = mie_near_field(x_val, m_pec, kr, mu, 0.0)
        I_mie = abs2(Er) + abs2(Eth) + abs2(Eph)

        # Fresnel-Kirchhoff disk reference
        I_fresnel = disk_intensity(x_val, z_norm, rho_norm)

        theta_deg = rad2deg(acos(mu))
        @printf "%-10.3f  %-8.4f  %-12.2f  %-15.6e  %-15.6e  %-10.3f  %-10.3f\n" rho_norm theta_deg kr I_mie I_fresnel (10*log10(max(I_mie,1e-300))) (10*log10(max(I_fresnel,1e-300)))
    end
    println()
end

run_scan(16.0)
run_scan(50.0)
