#!/usr/bin/env python3
"""
Generate pointwise near-field cross-validation reference data for the Julia
Mie module.

For a sweep of (x, m_BH) cases, evaluates the total external/internal electric
field (E_r, E_theta, E_phi) at a grid of (kr, mu, phi) points using BOTH:

  - scattnlay  (primary; reliable, BH convention internally, returns Cartesian
                that we rotate to spherical)
  - miepython  (sanity-check subset; e_near already returns spherical (r, t, p)
                in BH convention.  Note: miepython's docs warn e_near is "not
                yet verified" -- we treat it as a redundancy check, not truth.)

Convention (BH, locked in for the Julia package):
  - Time dependence  exp(-i omega t).
  - Plane wave on +z, x-polarized, unit amplitude E_0 = 1.
  - Refractive index m = n + i k  (Im(m) > 0 for absorbing media).
  - Field point (kr, mu, phi) with mu = cos(theta), theta from +z, phi from +x.

Sign-convention pitfalls:
  - scattnlay uses BH m = n + ik directly; field coordinates passed to
    fieldnlay are in units of 1/k (equivalently, dimensionless k*r). It returns
    *total* E (incident + scattered outside; internal inside) in Cartesian.
  - miepython's far-field S1_S2 uses m = n - ik (must conjugate) but its
    e_near function has already been wrapped to use BH directly; passing
    m_BH as-is yields BH-convention spherical components.  We verified this
    by comparing both libraries pointwise at small (x, m).

Run:
  cd /path/to/Mie_Theory_LuSEENight && source .venv/bin/activate && \
      python scripts/gen_near_field_references.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import miepython
from scattnlay import fieldnlay


# ---------------------------------------------------------------------------
# Test grid
# ---------------------------------------------------------------------------

# (x, m_BH) cases.
CASES: list[tuple[float, complex]] = [
    (0.5,   1.5 + 0.0j),    # Rayleigh-ish, real index
    (2.0,   1.5 + 0.0j),    # small, real
    (10.0,  1.5 + 0.1j),    # moderate, lossy
    (10.0,  1.33 + 0.0j),   # water, real
    (50.0,  1.5 + 0.05j),   # moderate-large
    (100.0, 1.5 + 0.5j),    # very lossy (loss tangent ~0.3)
]

# Field point grid: kr = (kr/x) * x with kr/x > 1 ensures we are outside
# the sphere (sphere surface at kr = x).
KR_OVER_X = [1.001, 1.1, 1.5, 2.0, 5.0, 10.0]
MU_GRID = [-0.9, -0.5, 0.0, 0.5, 0.9]
PHI_GRID = [0.0, math.pi / 4, math.pi / 2, math.pi]

# For miepython cross-check, sample a smaller subset (~20 points per case).
# We pick every 6th point of the full 120-point grid, giving 20 per case.
MIEP_SUBSET_STRIDE = 6


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cart_to_spherical(Ex: complex, Ey: complex, Ez: complex,
                      mu: float, phi: float) -> tuple[complex, complex, complex]:
    """Rotate (Ex, Ey, Ez) -> (E_r, E_theta, E_phi) at point (theta, phi)
    where mu = cos(theta).  Standard physics conv (theta from +z, phi from +x)."""
    sin_t = math.sqrt(max(0.0, 1.0 - mu * mu))
    cos_t = mu
    sin_p = math.sin(phi)
    cos_p = math.cos(phi)
    Er = sin_t * cos_p * Ex + sin_t * sin_p * Ey + cos_t * Ez
    Et = cos_t * cos_p * Ex + cos_t * sin_p * Ey - sin_t * Ez
    Ep = -sin_p * Ex + cos_p * Ey
    return Er, Et, Ep


def scattnlay_field(x: float, m: complex,
                    kr: float, mu: float, phi: float
                    ) -> tuple[complex, complex, complex]:
    """Total electric field via scattnlay (BH convention).

    scattnlay's coordinate convention: positions (xp, yp, zp) are in units
    of 1/k (dimensionless k*r).  So we pass:
        xp = kr * sin(theta) cos(phi),  etc.
    """
    sin_t = math.sqrt(max(0.0, 1.0 - mu * mu))
    cos_t = mu
    sin_p = math.sin(phi)
    cos_p = math.cos(phi)
    xp = np.array([kr * sin_t * cos_p])
    yp = np.array([kr * sin_t * sin_p])
    zp = np.array([kr * cos_t])
    _, E, _ = fieldnlay(np.array([x]), np.array([m]), xp, yp, zp)
    Ex, Ey, Ez = complex(E[0, 0]), complex(E[0, 1]), complex(E[0, 2])
    return cart_to_spherical(Ex, Ey, Ez, mu, phi)


def miepython_field(x: float, m: complex,
                    kr: float, mu: float, phi: float
                    ) -> tuple[complex, complex, complex]:
    """Total electric field via miepython.e_near (BH convention)."""
    # miepython parameterizes by lambda0, d_sphere, n_env, r.  Choose
    #   lambda0 = 2*pi (so that k = 2*pi*n_env/lambda0 = 1 with n_env=1)
    # then size param x_mp = pi * d_sphere * n_env / lambda0 = d_sphere/2.
    # Setting d_sphere = 2*x makes x_mp = x.
    n_env = 1.0
    lambda0 = 2.0 * math.pi  # so k = 1.0 in physical units
    d_sphere = 2.0 * x       # sphere diameter consistent with size param
    r = kr                   # since k = 1, r = kr
    theta = math.acos(mu)
    E = miepython.e_near(lambda0, d_sphere, m, n_env, r, theta, phi)
    return complex(E[0]), complex(E[1]), complex(E[2])


# ---------------------------------------------------------------------------
# Julia emission
# ---------------------------------------------------------------------------

def jl_complex(z: complex) -> str:
    return f"complex({z.real!r}, {z.imag!r})"


def jl_string(s: str) -> str:
    """Format a Python string as a Julia double-quoted string literal."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def emit_entry(label: str, x: float, m: complex,
               kr: float, mu: float, phi: float,
               Er: complex, Eth: complex, Eph: complex,
               indent: str = "    ") -> str:
    return (
        f"{indent}(label = {jl_string(label)},\n"
        f"{indent} x = {x!r}, m = {jl_complex(m)},\n"
        f"{indent} kr = {kr!r}, μ = {mu!r}, φ = {phi!r},\n"
        f"{indent} E_r = {jl_complex(Er)},\n"
        f"{indent} E_θ = {jl_complex(Eth)},\n"
        f"{indent} E_φ = {jl_complex(Eph)}),"
    )


# ---------------------------------------------------------------------------
# Sanity check: m=1 (vacuum) limit must reproduce the plane wave exactly.
# ---------------------------------------------------------------------------

def vacuum_sanity_check() -> float:
    """At m -> 1 the total field is just the plane wave.  Returns max
    absolute deviation observed across the field-point grid."""
    m_vac = 1.0 + 1e-12j
    x = 1.0  # arbitrary
    max_dev = 0.0
    for kor in KR_OVER_X:
        kr = kor * x
        for mu in MU_GRID:
            for phi in PHI_GRID:
                Er, Et, Ep = scattnlay_field(x, m_vac, kr, mu, phi)
                # Plane wave x-polarized on +z:  E_x = exp(i kr mu).
                Ex = complex(math.cos(kr * mu), math.sin(kr * mu))
                Er_e, Et_e, Ep_e = cart_to_spherical(Ex, 0.0, 0.0, mu, phi)
                dev = max(abs(Er - Er_e), abs(Et - Et_e), abs(Ep - Ep_e))
                if dev > max_dev:
                    max_dev = dev
    return max_dev


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Running m=1 vacuum sanity check ...")
    max_dev = vacuum_sanity_check()
    print(f"  max |E_scattnlay - E_planewave| at m=1+1e-12i = {max_dev:.3e}")
    if max_dev > 1e-6:
        print("  WARNING: vacuum deviation > 1e-6.  scattnlay convention may differ "
              "from BH; investigate before trusting fixtures.")
    else:
        print("  PASSED (< 1e-6).")
    print()

    full_lines: list[str] = []
    miep_lines: list[str] = []

    n_full = 0
    n_miep = 0
    for x, m in CASES:
        print(f"Generating fixtures for x={x}, m={m} ...")
        idx = 0
        for kor in KR_OVER_X:
            kr = kor * x
            for mu in MU_GRID:
                for phi in PHI_GRID:
                    label = (f"x={x}, m={m.real}+{m.imag}im, "
                             f"kr={kr}, μ={mu}, φ={phi}")
                    Er, Et, Ep = scattnlay_field(x, m, kr, mu, phi)
                    full_lines.append(
                        emit_entry(label, x, m, kr, mu, phi, Er, Et, Ep))
                    n_full += 1
                    if idx % MIEP_SUBSET_STRIDE == 0:
                        Er2, Et2, Ep2 = miepython_field(x, m, kr, mu, phi)
                        miep_lines.append(
                            emit_entry(label, x, m, kr, mu, phi,
                                       Er2, Et2, Ep2))
                        n_miep += 1
                    idx += 1

    out = Path(__file__).resolve().parent.parent / "test" / "near_field_references.jl"
    body = (
        "# AUTO-GENERATED by scripts/gen_near_field_references.py — DO NOT EDIT.\n"
        "# Reference near-field values from scattnlay (primary) and miepython\n"
        "# (sanity check; miepython documents e_near as 'not yet verified').\n"
        "# Convention: BH exp(-iωt), m = n + ik, plane wave on +z, polarization x̂,\n"
        "# unit amplitude E_0 = 1.  Field point (kr, μ=cos(θ), φ).\n"
        "# Output: total external field E (Cartesian -> spherical) at each point.\n"
        f"# Vacuum sanity-check max deviation: {max_dev:.3e}\n"
        "\n"
        "const NEAR_FIELD_REFERENCES_SCATTNLAY = [\n"
        + "\n".join(full_lines) + "\n"
        "]\n\n"
        "const NEAR_FIELD_REFERENCES_MIEPYTHON = [\n"
        + "\n".join(miep_lines) + "\n"
        "]\n"
    )
    out.write_text(body)
    print()
    print(f"Wrote {n_full} scattnlay points + {n_miep} miepython points -> {out}")


if __name__ == "__main__":
    main()
