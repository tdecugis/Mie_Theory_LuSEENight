#
# Plot 1D transverse Fresnel scan: Mie (PEC) vs Sommerfeld-Lommel sphere diffraction.
# x = 100, z/R in {16, 50}, fine rho/R sweep.
# Based on "Diffraction of light by an opaque sphere" (Sommergren & Weaver, 1990)
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
include(joinpath(@__DIR__, "sommerfeld_diffraction.jl"))

using .Mie
using .SommerfeldDiffraction

using CairoMakie

# ----- Sommerfeld-Lommel sphere diffraction intensity -----
function sphere_diffraction_intensity(x::Float64, z_norm::Float64, rho_norm::Float64, wavelength_km::Float64, radius_km::Float64)
    # x is size parameter (k*a), wavelength and radius are in km
    # Convert normalized coordinates (in units of radius) to physical km
    s = rho_norm * radius_km  # transverse distance in km
    z = z_norm * radius_km     # axial distance in km

    # Compute wavenumber k = 2π/λ in km⁻¹
    k = 2π / wavelength_km
    a = radius_km
    d = 384400.0  # Earth-Moon distance in km

    return diffraction_intensity(k, a, s, z, d)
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

# ----- compute curves -----
const X      = 100.0
const M_PEC  = 200.0 - 10.0im
const NPTS   = 801
const RHO_MAX = 3.0

# For x = k*a = 100, use radius = 100 km, then wavelength = 2π*a/x
const RADIUS_KM = 100.0
const WAVELENGTH_KM = 2π * RADIUS_KM / X

rho_norm = collect(range(0.0, RHO_MAX; length=NPTS))

I_mie_16    = [mie_intensity(X, M_PEC, 16.0, r) for r in rho_norm]
I_som_16    = [sphere_diffraction_intensity(X, 16.0, r, WAVELENGTH_KM, RADIUS_KM) for r in rho_norm]
I_mie_50    = [mie_intensity(X, M_PEC, 50.0, r) for r in rho_norm]
I_som_50    = [sphere_diffraction_intensity(X, 50.0, r, WAVELENGTH_KM, RADIUS_KM) for r in rho_norm]

# ----- plot -----
fig = Figure(size = (1100, 760))

ax1 = Axis(fig[1, 1];
           title  = "z/R = 16  (Fresnel transition; x/(2π) = 15.92)",
           xlabel = "transverse position  ρ / R",
           ylabel = "|E|²")
lines!(ax1, rho_norm, I_som_16; color = :black, linestyle = :dash, linewidth = 2, label = "Sommerfeld-Lommel (sphere)")
lines!(ax1, rho_norm, I_mie_16;  color = :crimson, linewidth = 2, label = "Mie PEC, x = 100")
vlines!(ax1, [1.0]; color = :gray, linestyle = :dot, label = "geometric shadow edge")
axislegend(ax1; position = :rt)

ax2 = Axis(fig[1, 2];
           title  = "z/R = 50  (deep Fresnel)",
           xlabel = "transverse position  ρ / R",
           ylabel = "|E|²")
lines!(ax2, rho_norm, I_som_50; color = :black, linestyle = :dash, linewidth = 2, label = "Sommerfeld-Lommel (sphere)")
lines!(ax2, rho_norm, I_mie_50;  color = :crimson, linewidth = 2, label = "Mie PEC, x = 100")
vlines!(ax2, [1.0]; color = :gray, linestyle = :dot, label = "geometric shadow edge")
axislegend(ax2; position = :rt)

ax3 = Axis(fig[2, 1];
           xlabel = "transverse position  ρ / R",
           ylabel = "|E|² (dB)",
           yticks = -30:5:5)
lines!(ax3, rho_norm, 10 .* log10.(max.(I_som_16, 1e-30)); color = :black, linestyle = :dash, linewidth = 2)
lines!(ax3, rho_norm, 10 .* log10.(max.(I_mie_16, 1e-30));  color = :crimson, linewidth = 2)
vlines!(ax3, [1.0]; color = :gray, linestyle = :dot)
ylims!(ax3, -25, 5)

ax4 = Axis(fig[2, 2];
           xlabel = "transverse position  ρ / R",
           ylabel = "|E|² (dB)",
           yticks = -10:1:5)
lines!(ax4, rho_norm, 10 .* log10.(max.(I_som_50, 1e-30)); color = :black, linestyle = :dash, linewidth = 2)
lines!(ax4, rho_norm, 10 .* log10.(max.(I_mie_50, 1e-30));  color = :crimson, linewidth = 2)
vlines!(ax4, [1.0]; color = :gray, linestyle = :dot)
ylims!(ax4, -8, 3)

Label(fig[0, :],
      "Fresnel zone disk diffraction:  Mie PEC sphere (x = 100) vs Fresnel disk theory",
      fontsize = 18, halign = :center)

const FIG_PATH = joinpath(@__DIR__, "..", "figures", "fresnel_1d_disk.png")
mkpath(dirname(FIG_PATH))
save(FIG_PATH, fig)
println("wrote $FIG_PATH")
