#
# Plot 1D transverse Fresnel scan: Mie (Moon regolith) vs Fresnel-Kirchhoff disk obstacle.
# Moon radius: 1738 km, frequency: 500 kHz, size parameter x ≈ 18,200
# Near-field: z ≈ 100 km above surface; Far-field: z ≈ 6000 km above surface
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

using CairoMakie

# ----- Constants -----
const MOON_RADIUS_KM = 1738.0
const FREQ_KHZ = 500.0
const SPEED_OF_LIGHT = 3e5  # km/s

# Compute wavelength and size parameter
const WAVELENGTH_KM = SPEED_OF_LIGHT / FREQ_KHZ  # ≈ 600 km
const X = 2π * MOON_RADIUS_KM / WAVELENGTH_KM  # ≈ 18,200
const M_REGOLITH = complex(2.2, 0.02)  # Typical lunar regolith

# Near and far field observation distances (above surface)
const Z_NEAR_KM = 100.0      # 100 km above surface (near-field)
const Z_FAR_KM = 6000.0      # 6000 km above surface (far-field)

# Normalize to radius
const Z_NEAR_NORM = Z_NEAR_KM / MOON_RADIUS_KM
const Z_FAR_NORM = Z_FAR_KM / MOON_RADIUS_KM

println("Configuration:")
println("  Moon radius: $MOON_RADIUS_KM km")
println("  Frequency: $FREQ_KHZ kHz")
println("  Wavelength: $WAVELENGTH_KM km")
println("  Size parameter x: $X")
println("  Refractive index m: $M_REGOLITH")
println("  Near-field observation: z/R = $Z_NEAR_NORM ($(Z_NEAR_KM) km above surface)")
println("  Far-field observation: z/R = $Z_FAR_NORM ($(Z_FAR_KM) km above surface)")
println()

# ----- J_0 Bessel function -----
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

# ----- Fresnel-Kirchhoff disk obstacle |E|^2 -----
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

function disk_intensity(k_a::Float64, z_norm::Float64, rho_norm::Float64)
    v_max = sqrt(k_a / z_norm)
    rho_n = rho_norm * sqrt(k_a / z_norm)
    I_F = disk_integral(v_max, rho_n)
    val = 1 + im * cis(rho_n^2 / 2) * I_F
    return abs2(val)
end

# ----- Mie at fixed z, swept rho -----
function mie_intensity(x::Float64, m::ComplexF64, z_norm::Float64, rho_norm::Float64)
    z_phys = z_norm * x
    rho_phys = rho_norm * x
    r = sqrt(z_phys^2 + rho_phys^2)
    mu = z_phys / r
    Er, Eth, Eph = mie_near_field(x, m, r, mu, 0.0)
    return abs2(Er) + abs2(Eth) + abs2(Eph)
end

# ----- Compute curves -----
const NPTS = 501
const RHO_MAX = 4.0  # Transverse distance in units of radius

rho_norm = collect(range(0.0, RHO_MAX; length=NPTS))

println("Computing intensities...")
I_mie_near    = [mie_intensity(X, M_REGOLITH, Z_NEAR_NORM, r) for r in rho_norm]
I_fres_near   = [disk_intensity(X, Z_NEAR_NORM, r) for r in rho_norm]
I_mie_far     = [mie_intensity(X, M_REGOLITH, Z_FAR_NORM, r) for r in rho_norm]
I_fres_far    = [disk_intensity(X, Z_FAR_NORM, r) for r in rho_norm]
println("Done.")

# ----- Plot -----
fig = Figure(size = (1200, 900))

# Near-field linear scale
ax1 = Axis(fig[1, 1];
           title  = "Near-field: z/R ≈ $(round(Z_NEAR_NORM; digits=3))  ($(Z_NEAR_KM) km above surface)",
           xlabel = "transverse position  ρ / R",
           ylabel = "|E|²",
           ylims = (-0.1, 2.5))
lines!(ax1, rho_norm, I_fres_near; color = :black, linestyle = :dash, linewidth = 2.5, label = "Fresnel-Kirchhoff (disk)")
lines!(ax1, rho_norm, I_mie_near;  color = :crimson, linewidth = 2.5, label = "Mie regolith, x ≈ $(Int(round(X)))")
vlines!(ax1, [1.0]; color = :gray, linestyle = :dot, linewidth = 1.5, label = "geometric shadow edge")
axislegend(ax1; position = :rt, fontsize = 11)

# Far-field linear scale
ax2 = Axis(fig[1, 2];
           title  = "Far-field: z/R ≈ $(round(Z_FAR_NORM; digits=2))  ($(Z_FAR_KM) km above surface)",
           xlabel = "transverse position  ρ / R",
           ylabel = "|E|²",
           ylims = (-0.05, 1.2))
lines!(ax2, rho_norm, I_fres_far; color = :black, linestyle = :dash, linewidth = 2.5, label = "Fresnel-Kirchhoff (disk)")
lines!(ax2, rho_norm, I_mie_far;  color = :crimson, linewidth = 2.5, label = "Mie regolith, x ≈ $(Int(round(X)))")
vlines!(ax2, [1.0]; color = :gray, linestyle = :dot, linewidth = 1.5, label = "geometric shadow edge")
axislegend(ax2; position = :rt, fontsize = 11)

# Near-field log scale
ax3 = Axis(fig[2, 1];
           title = "Near-field (dB)",
           xlabel = "transverse position  ρ / R",
           ylabel = "|E|² (dB)",
           yticks = -40:10:20)
lines!(ax3, rho_norm, 10 .* log10.(max.(I_fres_near, 1e-30)); color = :black, linestyle = :dash, linewidth = 2.5)
lines!(ax3, rho_norm, 10 .* log10.(max.(I_mie_near, 1e-30));  color = :crimson, linewidth = 2.5)
vlines!(ax3, [1.0]; color = :gray, linestyle = :dot, linewidth = 1.5)
ylims!(ax3, -40, 5)

# Far-field log scale
ax4 = Axis(fig[2, 2];
           title = "Far-field (dB)",
           xlabel = "transverse position  ρ / R",
           ylabel = "|E|² (dB)",
           yticks = -15:5:10)
lines!(ax4, rho_norm, 10 .* log10.(max.(I_fres_far, 1e-30)); color = :black, linestyle = :dash, linewidth = 2.5)
lines!(ax4, rho_norm, 10 .* log10.(max.(I_mie_far, 1e-30));  color = :crimson, linewidth = 2.5)
vlines!(ax4, [1.0]; color = :gray, linestyle = :dot, linewidth = 1.5)
ylims!(ax4, -15, 5)

Label(fig[0, :],
      "Moon at 500 kHz (x ≈ 18,200):  Mie regolith sphere vs Fresnel-Kirchhoff disk diffraction",
      fontsize = 16, halign = :center)

const FIG_PATH = joinpath(@__DIR__, "..", "figures", "fresnel_moon_500khz.png")
mkpath(dirname(FIG_PATH))
save(FIG_PATH, fig)
println("\nwrote $FIG_PATH")
