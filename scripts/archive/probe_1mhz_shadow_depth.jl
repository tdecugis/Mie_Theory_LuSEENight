#
# 1 MHz on-axis shadow-depth probe behind the Moon.
#
# Goal: distinguish whether the shallow shadow visible in the 16×16 figure
# (median |E|^2 ≈ 0.041, min ≈ 0.0045) is the true physics or just under-
# sampling of a much deeper on-axis shadow.
#
# Setup (matches scripts/plot_moon_1mhz.jl):
#   R = 1737 km, λ = 300 m  (1 MHz)
#   k = 2π/300, x_size = k R ≈ 3.638e4
#   m = 2.2 + 0.02im, plane wave on +z, polarized x̂
#
# Probe 5 points on +z axis behind the Moon (μ=1, φ=0):
#   z = R + {1, 28, 100, 300, 1000} km
# in BigFloat-256.
#
# Also identifies which (i,j) pixel of the existing 16×16 grid hit min |E|^2.
#
# Allowed file: this script (new). No edits elsewhere.
#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf: @printf

include(joinpath(@__DIR__, "..", "src", "Mie.jl"))
using .Mie

setprecision(BigFloat, 256)

# --- physical constants -----------------------------------------------------
const R_MOON = 1.737e6                     # m
const LAMBDA = 300.0                       # m
const K_WAVE = 2π / LAMBDA
const X_SIZE = K_WAVE * R_MOON

const K_BIG = 2 * big(π) / big(LAMBDA)
const X_BIG = K_BIG * big(R_MOON)
const M_BIG = Complex{BigFloat}(big"2.2", big"0.02")
const M_REF = 2.2 + 0.02im

println("BigFloat precision = ", precision(BigFloat), " bits")
@printf "x_size (F64)       = %.6f\n" X_SIZE
println("x_size (BigFloat)  = ", X_BIG)
println("nmax (F64 default) = ", Mie._default_nf_nmax(X_SIZE, M_REF))

# --- 5-point on-axis probe --------------------------------------------------
const Z_OFFSETS_KM = [1.0, 28.0, 100.0, 300.0, 1000.0]  # above back surface

println()
println("--- BigFloat-256 on-axis probe (μ=1, φ=0) ---")
@printf "%-12s %-12s %-26s %-12s %-10s\n" "z_km" "kr/x" "|E|^2 (BigFloat)" "|E|^2 dB" "wall_s"
println("-"^80)

results = NamedTuple[]
for dz_km in Z_OFFSETS_KM
    z_m  = big(R_MOON) + big(dz_km) * big(1000.0)
    rb   = z_m                           # on +z axis
    krb  = K_BIG * rb
    μb   = big(1.0)
    φb   = big(0.0)
    krx  = krb / X_BIG
    t0   = time()
    Er, Eθ, Eφ = mie_near_field(X_BIG, M_BIG, krb, μb, φb)
    dt   = time() - t0
    I    = abs2(Er) + abs2(Eθ) + abs2(Eφ)
    I_f64 = Float64(I)
    I_dB  = 10 * log10(max(I_f64, eps(Float64)))
    @printf "%-12.3f %-12.6f %-26s %-12.3f %-10.2f\n" dz_km Float64(krx) string(I) I_dB dt
    push!(results, (dz_km = dz_km, krx = Float64(krx), I = I_f64, I_dB = I_dB))
end

# --- identify min pixel of the existing 16×16 grid --------------------------
# Replays the exact grid from scripts/plot_moon_1mhz.jl (BigFloat on grid;
# but for locating the min pixel F64 ordering is fine since the heatmap is
# log10 over a wide range and we only care about which (i,j) is smallest).
const PAD  = 3.0e5
const XMAX = R_MOON + PAD
const ZMAX = R_MOON + PAD
const NX   = 16
const NZ   = 16
xs = collect(range(0.0, XMAX; length = NX))
zs = collect(range(0.0, ZMAX; length = NZ))

println()
println("--- replaying 16×16 grid in F64 to locate min |E|^2 pixel ---")
intensity = fill(NaN, NX, NZ)
for (i, xv) in enumerate(xs), (j, zv) in enumerate(zs)
    r = sqrt(xv^2 + zv^2)
    r < R_MOON && continue
    kr = K_WAVE * r
    μ  = zv / r
    Er, Eθ, Eφ = mie_near_field(X_SIZE, M_REF, kr, μ, 0.0)
    intensity[i, j] = abs2(Er) + abs2(Eθ) + abs2(Eφ)
end
finite_mask = .!isnan.(intensity)
vals = intensity[finite_mask]
@printf "n_valid = %d, min(|E|^2) = %.4g, median = %.4g\n" length(vals) minimum(vals) (sort(vals)[div(length(vals),2)])

# locate min pixel
function find_min_pixel(intensity, NX, NZ)
    min_val = Inf
    i_min = 0; j_min = 0
    for i in 1:NX, j in 1:NZ
        v = intensity[i, j]
        if !isnan(v) && v < min_val
            min_val = v
            i_min = i; j_min = j
        end
    end
    return (min_val, i_min, j_min)
end
min_val, i_min, j_min = find_min_pixel(intensity, NX, NZ)
x_min_km = xs[i_min] / 1000
z_min_km = zs[j_min] / 1000
r_min    = sqrt(xs[i_min]^2 + zs[j_min]^2)
krx_min  = K_WAVE * r_min / X_SIZE
μ_min    = zs[j_min] / r_min

println()
println("16×16 min-|E|^2 pixel:")
@printf "  (i,j)   = (%d, %d)\n" i_min j_min
@printf "  x_km    = %.3f\n" x_min_km
@printf "  z_km    = %.3f\n" z_min_km
@printf "  r_km    = %.3f\n" (r_min/1000)
@printf "  kr/x    = %.6f\n" krx_min
@printf "  μ       = %.6f  (θ = %.3f deg)\n" μ_min (acosd(μ_min))
@printf "  |E|^2   = %.4g  (dB = %.2f)\n" min_val (10*log10(min_val))

# Also print the on-axis column (i=1) at all z above R, for context (F64 + BigFloat).
println()
println("On-axis column (i=1, x=0) of the 16×16 grid, z above R only (F64 vs BigFloat):")
@printf "%-8s %-12s %-12s %-14s %-14s\n" "j" "z_km" "kr/x" "|E|^2 F64" "|E|^2 BigFloat"
for j in 1:NZ
    z = zs[j]; (z < R_MOON) && continue
    r = z; kr = K_WAVE * r; krx = kr / X_SIZE
    v_f64 = intensity[1, j]
    krb_g = K_BIG * big(z)
    Erg, Eθg, Eφg = mie_near_field(X_BIG, M_BIG, krb_g, big(1.0), big(0.0))
    v_big = Float64(abs2(Erg) + abs2(Eθg) + abs2(Eφg))
    @printf "%-8d %-12.3f %-12.6f %-14.4g %-14.4g\n" j (z/1000) krx v_f64 v_big
end

# Verify F64 min-pixel value in BigFloat (single call) to confirm it isn't an
# F64 numerical artefact.
println()
println("BigFloat verification at the F64-min pixel:")
let xm = xs[i_min], zm = zs[j_min]
    rb = sqrt(big(xm)^2 + big(zm)^2)
    krb = K_BIG * rb
    μb  = big(zm) / rb
    Erg, Eθg, Eφg = mie_near_field(X_BIG, M_BIG, krb, μb, big(0.0))
    v_big = Float64(abs2(Erg) + abs2(Eθg) + abs2(Eφg))
    @printf "  (i,j)=(%d,%d), x=%.3f km, z=%.3f km: F64 |E|^2=%.4g  BigFloat |E|^2=%.4g\n" i_min j_min (xm/1000) (zm/1000) intensity[i_min, j_min] v_big
end
