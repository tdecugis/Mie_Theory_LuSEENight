# Mie

Mie scattering and external near fields, with a high-throughput
KernelAbstractions implementation for NVIDIA GPUs and other accelerators.
The driving application is diffraction into the lunar radio shadow.

![10 MHz lunar radio shadow evaluated with the adaptive GPU kernel](notebooks/GridMoon100MHzGrid.pdf)

## Installation

The tested environment is Julia 1.12. Clone the repository and instantiate its
recorded environment:

```sh
git clone https://github.com/Totolecoco-12/Mie_Theory_LuSEENight.git
cd Mie_Theory_LuSEENight
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The scalar CPU API works without an NVIDIA device:

```julia
using Mie

x = 100.0
m = 1.5 + 0.02im

efficiencies = mie_efficiencies(x, m)
Er, Eθ, Eφ = mie_near_field(x, m, 120.0, 0.8, 0.0)
```

Device execution additionally requires an NVIDIA GPU with a functional CUDA
driver. CUDA kernels are compiled on first use.

## GPU near fields

The accelerator kernel assigns one observation point to each thread and
streams two recurrences:

- the outgoing Riccati-Hankel function `ξₙ = ψₙ - iχₙ`;
- the angular functions `πₙ` and `τₙ`.

No per-point `O(N)` work arrays are allocated. Large trigonometric arguments
are reduced on the CPU in the input type, then passed to the accelerator as
recurrence seeds. Mie coefficients can likewise be generated with BigFloat
or Double64 on the CPU and split into Float32 limbs only when the GPU plan is
built.

```julia
using CUDA, Mie

setprecision(BigFloat, 128)
x = big"36380"
m = Complex{BigFloat}(big"2.2", big"0.02")
coeffs = mie_coefficients(x, m)

plan = mie_gpu_plan(
    CUDABackend(), coeffs.a, coeffs.b;
    precision = :adaptive,
    x = x,
)

kr = x .* BigFloat[big"1.01", big"1.2", big"2.0"]
μ = BigFloat[big"0.999", big"0.8", big"-0.5"]
φ = fill(big"0", length(kr))
field = mie_near_field_gpu(plan, kr, μ, φ)

Er = Array(field.Er)
Eθ = Array(field.Eθ)
Eφ = Array(field.Eφ)
```

Available precision modes:

| Mode | Internal significand | Intended use |
|---|---:|---|
| `:f32` | 24 bits | Fast diagnostic and illuminated regions |
| `:df32` / `:mf32x2` | about 48 bits | Most field-map points |
| `:mf32x4` | about 96 bits | Deep-shadow cancellation |
| `:qf32` | about 96 bits | Compatibility alias for `:mf32x4` |
| `:adaptive` | 48 or 96 bits | Recommended for maps; four limbs only in the downstream geometric shadow |

Both expansion widths use
[MultiFloats.jl](https://github.com/dzhang314/MultiFloats.jl)'s normalized,
branch-free `Float32x2` and `Float32x4` arithmetic. `src/MieMultiFloats.jl`
adds the domain-specific layer: accelerator-friendly complex storage,
high-precision seed splitting, a fused `im*a*z` operation, and exact
sign/swap multiplication by the cycling Mie phase `im^n`. This keeps the
well-tested MultiFloats arithmetic core while avoiding general complex
expansion work that the Mie series does not need.

## Orin results

Measured on the repository's NVIDIA Orin (`sm_87`) with Julia 1.12.6,
CUDA.jl 6.2.1, BigFloat-128 coefficients, 4,096 observation points, and
`precision=:adaptive`:

| Size parameter | Orders | GPU time | Throughput | Previous Double64 map |
|---:|---:|---:|---:|---:|
| 3,638 | 3,844 | 1.51 s | 2,710 points/s | about 12 s |
| 36,380 | 36,829 | 3.71 s | 1,103 points/s | about 2 min |
| 363,800 | 364,773 | 25.79 s | 159 points/s | about 20 min |

The corresponding speedups are approximately 7.9×, 32×, and 47×. These are
steady-state evaluation measurements: they include high-precision host seed
generation, transfers, adaptive gather/scatter, and kernel execution, but
exclude coefficient construction, plan construction, and first compilation.
First compilation takes roughly 35–60 s. CPU BigFloat coefficient setup took
0.7 s, 2.0 s, and 10.8 s respectively.

BigFloat-128 spot checks across illuminated and ordinary shadow points are
typically within a few `1e-8` in the vector field, which is the rounding floor
from returning `ComplexF32` arrays.

### Precision limit

Four Float32 limbs are fixed precision, not arbitrary precision. At
`x = 363800`, near-surface axis probes have physical intensities around
`1e-61` to `1e-66`; their incident and scattered fields cancel by more than
the approximately 29 decimal digits available in `Float32x4`. Those points
must use a wider expansion, a cancellation-free asymptotic formulation, or a
BigFloat CPU fallback. They are far below the approximately `-250 dB`
display floor used by the lunar maps, so they do not limit map production.

## Reproduce

Run the full CPU and backend-independent suite:

```sh
julia --project=. test/runtests.jl
```

Include the on-device CUDA checks:

```sh
MIE_GPU_TEST=1 julia --project=. test/runtests.jl
```

Run an Orin benchmark:

```sh
julia --project=. scripts/benchmark_gpu.jl 36380 4096 adaptive
```

The benchmark reports setup, compilation, steady throughput, representative
BigFloat comparisons, and explicit deep-shadow stress probes.

Recreate the 10 MHz lunar shadow map with the adaptive GPU kernel:

```sh
julia --project=. scripts/plot_moon_gpu.jl
```

The default map is 160×240; optional first and second arguments set its
transverse and propagation-axis resolution. On the Orin, its 17,568 exterior
points took 101.2 s of steady GPU evaluation. The one-time setup consisted of
25.6 s for coefficients, 6.7 s for the GPU plan, and 57.0 s for compilation.

## Development notes

Implementation details, conventions, validation history, and open numerical
questions are collected in [DEVELOPMENT.md](DEVELOPMENT.md).

## Citation

Citation metadata for this research software is provided in
[CITATION.cff](CITATION.cff).

## License

Copyright © 2026 Zack Li and Thomas Decugis. Released under the
[MIT License](LICENSE).
