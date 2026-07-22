#
# Angular plot: Sommerfeld-Lommel vs Mie intensity as function of scattering angle θ
# at three distances from Moon center: 1938 km (200 km above surface),
# 2000 km, and 6200 km. Frequency: 500 kHz, size parameter x ≈ 1000
# Based on "Diffraction of light by an opaque sphere" (Sommergren & Weaver, 1990)
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
include(joinpath(@__DIR__, "sommerfeld_diffraction.jl"))

using .Mie
using .SommerfeldDiffraction

using CairoMakie

# ----- Constants -----
const MOON_RADIUS_KM = 1738.0
const WAVELENGTH_KM = 10.0  # km
const X = 2π * MOON_RADIUS_KM / WAVELENGTH_KM
const M_REGOLITH = complex(2.92, 0.0982)  # refractive index, in km units for consistency with Mie code 

# Three observation distances from Moon center
const R_NEAR = 1938.0     # 200 km above surface
const R_MID = 3738.0      # ~2000 km above surface
const R_FAR = 6200.0      # 6200 km from center (far-field)

# Normalize to radius for x parameter
const R_NEAR_NORM = R_NEAR / MOON_RADIUS_KM
const R_MID_NORM = R_MID / MOON_RADIUS_KM
const R_FAR_NORM = R_FAR / MOON_RADIUS_KM

println("Configuration:")
println("  Moon radius: $MOON_RADIUS_KM km")
println("  Wavelength: $WAVELENGTH_KM km")
println("  Size parameter x: $X")
println("  Refractive index m: $M_REGOLITH")
println("  Observation distances from center:")
println("    Near:  $R_NEAR km (r/R = $R_NEAR_NORM)")
println("    Mid:   $R_MID km (r/R = $R_MID_NORM)")
println("    Far:   $R_FAR km (r/R = $R_FAR_NORM)")
println()

# ----- Sommerfeld-Lommel sphere diffraction intensity at angle -----
function sphere_diffraction_angular(wavelength_km::Float64, radius_km::Float64, r_orbit_km::Float64, theta_rad::Float64)
    # Convert spherical coordinates to Cartesian for Sommerfeld calculation
    # r_orbit_km is observation distance from Moon center
    # theta is angle from forward direction (0 = forward, 90° = limb)
    # s is transverse distance, z is axial distance (both in km)

    # Map spherical to Cartesian
    s = r_orbit_km * sin(theta_rad)  # transverse distance in km
    z = r_orbit_km * cos(theta_rad)  # axial distance in km

    # Compute wavenumber k = 2π/λ in km⁻¹
    k = 2π / wavelength_km
    a = radius_km
    d = 384400.0  # Distance Earth-Moon in km

    return diffraction_intensity(k, a, s, z, d)
end

# ----- Mie intensity vs angle at fixed r -----
function mie_intensity_angular(x::Float64, m::ComplexF64, r_norm::Float64, theta_deg::Float64)
    theta_rad = deg2rad(theta_deg)
    mu = cos(theta_rad)

    # At fixed r, φ=0 (arbitrary choice, by symmetry)
    # For the angular scan, we put the point at angle θ from +z axis
    Er, Eth, Eph = mie_near_field(x, m, r_norm * x, mu, 0.0)
    return abs2(Er) + abs2(Eth) + abs2(Eph)
end

# ----- Compute angular profiles -----
const N_ANGLES = 1000   # 0 to 90 degrees
theta_deg = collect(range(0, 90; length=N_ANGLES))

println("Computing angular profiles...")
I_mie_near = [mie_intensity_angular(X, M_REGOLITH, R_NEAR_NORM, t) for t in theta_deg]
I_mie_mid  = [mie_intensity_angular(X, M_REGOLITH, R_MID_NORM, t) for t in theta_deg]
I_mie_far  = [mie_intensity_angular(X, M_REGOLITH, R_FAR_NORM, t) for t in theta_deg]

I_som_near = [sphere_diffraction_angular(WAVELENGTH_KM, MOON_RADIUS_KM, R_NEAR, deg2rad(t)) for t in theta_deg]
I_som_mid  = [sphere_diffraction_angular(WAVELENGTH_KM, MOON_RADIUS_KM, R_MID, deg2rad(t)) for t in theta_deg]
I_som_far  = [sphere_diffraction_angular(WAVELENGTH_KM, MOON_RADIUS_KM, R_FAR, deg2rad(t)) for t in theta_deg]
println("Done.")

# ----- Plot -----
fig = Figure(size = (1400, 950))

# Near-field linear
ax1 = Axis(fig[1, 1];
           title  = "Near-field: r = $(Int(R_NEAR)) km (r/R ≈ $(round(R_NEAR_NORM; digits=2)))",
           xlabel = "angle from forward direction θ (deg)",
           ylabel = "|E|²")
lines!(ax1, theta_deg, I_som_near; color = :black, linestyle = :dash, linewidth = 2.5, label = "Sommerfeld-Lommel")
lines!(ax1, theta_deg, I_mie_near;  color = :crimson, linewidth = 2.5, label = "Mie regolith")
vlines!(ax1, [90]; color = :gray, linestyle = :dot, linewidth = 1.5, label = "geometric limb")
axislegend(ax1; position = :rt, fontsize = 10)

# Mid-field linear
ax2 = Axis(fig[1, 2];
           title  = "Mid-field: r = $(Int(R_MID)) km (r/R ≈ $(round(R_MID_NORM; digits=2)))",
           xlabel = "angle from forward direction θ (deg)",
           ylabel = "|E|²")
lines!(ax2, theta_deg, I_som_mid; color = :black, linestyle = :dash, linewidth = 2.5, label = "Sommerfeld-Lommel")
lines!(ax2, theta_deg, I_mie_mid;  color = :crimson, linewidth = 2.5, label = "Mie regolith")
vlines!(ax2, [90]; color = :gray, linestyle = :dot, linewidth = 1.5, label = "geometric limb")
axislegend(ax2; position = :rt, fontsize = 10)

# Far-field linear
ax3 = Axis(fig[1, 3];
           title  = "Far-field: r = $(Int(R_FAR)) km (r/R ≈ $(round(R_FAR_NORM; digits=2)))",
           xlabel = "angle from forward direction θ (deg)",
           ylabel = "|E|²")
lines!(ax3, theta_deg, I_som_far; color = :black, linestyle = :dash, linewidth = 2.5, label = "Sommerfeld-Lommel")
lines!(ax3, theta_deg, I_mie_far;  color = :crimson, linewidth = 2.5, label = "Mie regolith")
vlines!(ax3, [90]; color = :gray, linestyle = :dot, linewidth = 1.5, label = "geometric limb")
axislegend(ax3; position = :rt, fontsize = 10)

# Near-field dB
ax4 = Axis(fig[2, 1];
           title  = "Near-field (dB)",
           xlabel = "angle from forward direction θ (deg)",
           ylabel = "|E|² (dB)",
           yticks = -100:10:10)
lines!(ax4, theta_deg, 10 .* log10.(max.(I_som_near, 1e-30)); color = :black, linestyle = :dash, linewidth = 2.5)
lines!(ax4, theta_deg, 10 .* log10.(max.(I_mie_near, 1e-30));  color = :crimson, linewidth = 2.5)
vlines!(ax4, [90]; color = :gray, linestyle = :dot, linewidth = 1.5)

# Mid-field dB
ax5 = Axis(fig[2, 2];
           title  = "Mid-field (dB)",
           xlabel = "angle from forward direction θ (deg)",
           ylabel = "|E|² (dB)",
           yticks = -100:10:10)
lines!(ax5, theta_deg, 10 .* log10.(max.(I_som_mid, 1e-30)); color = :black, linestyle = :dash, linewidth = 2.5)
lines!(ax5, theta_deg, 10 .* log10.(max.(I_mie_mid, 1e-30));  color = :crimson, linewidth = 2.5)
vlines!(ax5, [90]; color = :gray, linestyle = :dot, linewidth = 1.5)

# Far-field dB
ax6 = Axis(fig[2, 3];
           title  = "Far-field (dB)",
           xlabel = "angle from forward direction θ (deg)",
           ylabel = "|E|² (dB)",
           yticks = -100:10:10)
lines!(ax6, theta_deg, 10 .* log10.(max.(I_som_far, 1e-30)); color = :black, linestyle = :dash, linewidth = 2.5)
lines!(ax6, theta_deg, 10 .* log10.(max.(I_mie_far, 1e-30));  color = :crimson, linewidth = 2.5)
vlines!(ax6, [90]; color = :gray, linestyle = :dot, linewidth = 1.5)

Label(fig[0, :],
      "Moon at 500 kHz (x ≈ 1000):  Sommerfeld-Lommel vs Mie at three distances from center",
      fontsize = 16, halign = :center)

const FIG_PATH = joinpath(@__DIR__, "..", "figures", "moon_angular_x1000.png")
mkpath(dirname(FIG_PATH))
save(FIG_PATH, fig)
println("\nwrote $FIG_PATH")
println("Figure shows intensity (linear and dB) vs scattering angle θ from 0° (forward) to 90° (limb)")
