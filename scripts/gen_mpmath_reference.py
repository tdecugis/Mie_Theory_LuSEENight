#!/usr/bin/env python3
"""
Generate an INDEPENDENT high-precision Mie reference using mpmath's
arbitrary-precision Bessel functions.

Pass 2 of the high-precision validation arc. Pass 1 (BigFloat self-consistency
in the Julia code) is done; this Pass 2 is a different code path entirely:

  * Python instead of Julia.
  * mpmath (50 decimal digits) Bessel functions evaluated *directly* per order
    instead of Miller's downward recurrence + Lentz CF.
  * No D_n log-derivative — ψ_n(mx), ψ_n'(mx) come straight out of besselj.

Sign convention (Bohren-Huffman): m = n + ik (k ≥ 0 absorbing).

Definitions used:
    ψ_n(z) = sqrt(π z / 2) · J_{n+1/2}(z)
    χ_n(z) = -z · y_n(z) = -sqrt(π z / 2) · Y_{n+1/2}(z)         (real z)
    ξ_n(z) = ψ_n(z) - i · χ_n(z)
    ψ_n'(z) = ψ_{n-1}(z) - (n/z) ψ_n(z)
    χ_n'(z) = χ_{n-1}(z) - (n/z) χ_n(z)
    ξ_n'(z) = ξ_{n-1}(z) - (n/z) ξ_n(z)

Bohren-Huffman a_n, b_n (eqs. 4.56-4.57):
    a_n = [m ψ_n(mx) ψ_n'(x) − ψ_n(x) ψ_n'(mx)] /
          [m ψ_n(mx) ξ_n'(x) − ξ_n(x) ψ_n'(mx)]
    b_n = [ψ_n(mx) ψ_n'(x) − m ψ_n(x) ψ_n'(mx)] /
          [ψ_n(mx) ξ_n'(x) − m ξ_n(x) ψ_n'(mx)]

Run:
    .venv/bin/python scripts/gen_mpmath_reference.py
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import mpmath as mp

# 50 decimal digits — far above Float64 / Double64 / 256-bit BigFloat (≈77 dps)
# but cheap enough that besselj at order ~N stays tractable.
mp.mp.dps = 50

# Truncation rule. Wiscombe's `+2` constant under-truncates badly at 50 dps
# (loses ~40 digits at small x). Use a generous Neves-Pisignano bump targeting
# `ε = 1e-60` (10 dp below the oracle's working precision) so g, S₁, S₂ —
# which converge slightly slower than Q_sca (Le Ru & Allardice 2014) — also
# come out with full 50-dp precision. Empirically tested: x=10 needs ~N=50,
# x=50 needs ~N=100, to drive S/Q_back below 1e-45.
def truncation_N(x: float) -> int:
    # We need full 50-dp convergence not just on Q_ext / Q_sca but also on
    # Q_back and the S amplitudes, which converge slower (alternating sums
    # / all-orders sums). Empirical: x=50 needs N ≈ x + 60 for 50-dp Q_back.
    # The N-P formula with conservative eps=1e-60 alone is insufficient for
    # the slowly-converging quantities, so we buffer it heavily.
    bump = 0.76 * (x ** (1.0 / 3.0)) * (60.0 ** (2.0 / 3.0)) - 4.1
    np_ = math.floor(x + bump) + 30   # +30 above N-P
    wiscombe = math.floor(x + 4.0 * x ** (1.0 / 3.0) + 2.0)
    explicit_floor = math.floor(x) + 60
    return max(int(np_), int(wiscombe), int(explicit_floor), 35)


def psi(n: int, z: mp.mpc) -> mp.mpc:
    """ψ_n(z) = sqrt(π z / 2) · J_{n+1/2}(z). Works for real or complex z."""
    z = mp.mpc(z)
    return mp.sqrt(mp.pi * z / 2) * mp.besselj(n + mp.mpf("0.5"), z)


def chi(n: int, x: mp.mpf) -> mp.mpf:
    """χ_n(x) = -sqrt(π x / 2) · Y_{n+1/2}(x). Real x only (the host medium)."""
    x = mp.mpf(x)
    return -mp.sqrt(mp.pi * x / 2) * mp.bessely(n + mp.mpf("0.5"), x)


def psi_array(N: int, z: mp.mpc) -> list[mp.mpc]:
    """[ψ_0(z), ψ_1(z), ..., ψ_N(z)] — direct, no recurrence."""
    return [psi(n, z) for n in range(N + 1)]


def chi_array(N: int, x: mp.mpf) -> list[mp.mpf]:
    return [chi(n, x) for n in range(N + 1)]


def deriv_from_lower(n: int, z: mp.mpc, f_n: mp.mpc, f_nm1: mp.mpc) -> mp.mpc:
    """f_n'(z) = f_{n-1}(z) − (n/z) f_n(z)."""
    return f_nm1 - (mp.mpf(n) / z) * f_n


def mie_ab_mpmath(x: float, m_real: float, m_imag: float, N: int):
    """Compute (a_n, b_n) for n=1..N using direct mpmath Bessel evaluations.

    Returns two lists of length N (1-indexed via element 0 = a_1, etc.).
    """
    xf = mp.mpf(x)
    mc = mp.mpc(m_real, m_imag)
    y = mc * xf  # complex argument

    # Build ψ_n(x), ψ_n(y), χ_n(x) for n = 0..N. mpmath evaluates each Bessel
    # call independently (no shared recurrence), which is the "independent
    # algorithm" we want for cross-validation.
    psi_x = psi_array(N, xf)
    psi_y = psi_array(N, y)
    chi_x = chi_array(N, xf)

    a_list = []
    b_list = []
    for n in range(1, N + 1):
        psi_xn   = psi_x[n]
        psi_yn   = psi_y[n]
        chi_xn   = chi_x[n]
        # Derivatives via the standard recurrence f_n' = f_{n-1} − (n/z) f_n.
        psi_xn_p = psi_x[n - 1] - (mp.mpf(n) / xf) * psi_xn
        psi_yn_p = psi_y[n - 1] - (mp.mpf(n) / y) * psi_yn
        chi_xn_p = chi_x[n - 1] - (mp.mpf(n) / xf) * chi_xn

        # ξ_n(x) = ψ_n(x) − i χ_n(x); same for ξ_n'(x).
        xi_xn   = psi_xn   - mp.mpc(0, 1) * chi_xn
        xi_xn_p = psi_xn_p - mp.mpc(0, 1) * chi_xn_p

        # Bohren-Huffman:
        a_num = mc * psi_yn * psi_xn_p - psi_xn * psi_yn_p
        a_den = mc * psi_yn * xi_xn_p  - xi_xn  * psi_yn_p
        b_num = psi_yn * psi_xn_p - mc * psi_xn * psi_yn_p
        b_den = psi_yn * xi_xn_p  - mc * xi_xn  * psi_yn_p

        a_list.append(a_num / a_den)
        b_list.append(b_num / b_den)

    return a_list, b_list


def mie_summaries(x: float, a_list, b_list):
    """Q_ext, Q_sca, Q_back, g from (a_n, b_n) (Bohren-Huffman expressions)."""
    xf = mp.mpf(x)
    N = len(a_list)
    s_ext = mp.mpf(0)
    s_sca = mp.mpf(0)
    s_back = mp.mpc(0)
    s_g_diag = mp.mpf(0)   # Σ (2n+1)/(n(n+1)) Re[a_n conj(b_n)]
    s_g_off  = mp.mpf(0)   # Σ_{n=1..N-1} n(n+2)/(n+1) Re[a_n conj(a_{n+1}) + b_n conj(b_{n+1})]
    for idx in range(N):
        n = idx + 1
        an = a_list[idx]
        bn = b_list[idx]
        s_ext += mp.mpf(2 * n + 1) * (an + bn).real
        s_sca += mp.mpf(2 * n + 1) * (mp.fabs(an) ** 2 + mp.fabs(bn) ** 2)
        s_back += mp.mpf(2 * n + 1) * mp.power(-1, n) * (an - bn)
        s_g_diag += mp.mpf(2 * n + 1) / mp.mpf(n * (n + 1)) * (an * mp.conj(bn)).real
        if idx + 1 < N:
            an1 = a_list[idx + 1]
            bn1 = b_list[idx + 1]
            s_g_off += mp.mpf(n * (n + 2)) / mp.mpf(n + 1) * (
                (an * mp.conj(an1)).real + (bn * mp.conj(bn1)).real
            )
    pref = mp.mpf(2) / (xf * xf)
    Q_ext = pref * s_ext
    Q_sca = pref * s_sca
    Q_back = mp.fabs(s_back) ** 2 / (xf * xf)
    g = (mp.mpf(4) / (xf * xf)) * (s_g_off + s_g_diag) / Q_sca
    return {"Q_ext": Q_ext, "Q_sca": Q_sca, "Q_back": Q_back, "g": g}


def mie_amplitudes(a_list, b_list, mu_list):
    """S1, S2 at each μ ∈ mu_list (Bohren-Huffman §4.4).

    π_n, τ_n via the standard upward recurrence:
        π_1 = 1, π_2 = 3μ
        π_n = (2n−1)/(n−1) μ π_{n−1} − n/(n−1) π_{n−2}
        τ_n = n μ π_n − (n+1) π_{n−1}
    """
    N = len(a_list)
    out_S1 = []
    out_S2 = []
    for mu in mu_list:
        muf = mp.mpf(mu)
        pi_nm1 = mp.mpf(0)   # π_0 ≡ 0
        pi_n   = mp.mpf(1)   # π_1
        S1 = mp.mpc(0)
        S2 = mp.mpc(0)
        for idx in range(N):
            n = idx + 1
            tau_n = mp.mpf(n) * muf * pi_n - mp.mpf(n + 1) * pi_nm1
            coef  = mp.mpf(2 * n + 1) / mp.mpf(n * (n + 1))
            an = a_list[idx]
            bn = b_list[idx]
            S1 += coef * (an * pi_n + bn * tau_n)
            S2 += coef * (an * tau_n + bn * pi_n)
            if idx + 1 < N:
                pi_np1 = (mp.mpf(2 * n + 1) / mp.mpf(n)) * muf * pi_n \
                         - (mp.mpf(n + 1) / mp.mpf(n)) * pi_nm1
                pi_nm1 = pi_n
                pi_n = pi_np1
        out_S1.append(S1)
        out_S2.append(S2)
    return out_S1, out_S2


# ---- Output formatting --------------------------------------------------

def jl_big(z: mp.mpf) -> str:
    """Emit a BigFloat literal as parse(BigFloat, "...") with full mpmath dps."""
    s = mp.nstr(z, mp.mp.dps, strip_zeros=False)
    return f'parse(BigFloat, "{s}")'


def jl_bigc(z: mp.mpc) -> str:
    """Complex{BigFloat} literal."""
    return f"Complex{{BigFloat}}({jl_big(z.real)}, {jl_big(z.imag)})"


def emit_case(case_idx, x, m_real, m_imag, N, summaries, S1_list, S2_list, mu_list):
    lines = []
    lines.append(f"    # case {case_idx}: x = {x}, m = {m_real} + {m_imag}im, N = {N}")
    lines.append(f"    (")
    lines.append(f"        x      = {x!r},")
    lines.append(f"        m_real = {m_real!r},")
    lines.append(f"        m_imag = {m_imag!r},")
    lines.append(f"        N      = {N},")
    lines.append(f"        Q_ext  = {jl_big(summaries['Q_ext'])},")
    lines.append(f"        Q_sca  = {jl_big(summaries['Q_sca'])},")
    lines.append(f"        Q_back = {jl_big(summaries['Q_back'])},")
    lines.append(f"        g      = {jl_big(summaries['g'])},")
    lines.append(f"        S1     = Complex{{BigFloat}}[")
    for s in S1_list:
        lines.append(f"            {jl_bigc(s)},")
    lines.append(f"        ],")
    lines.append(f"        S2     = Complex{{BigFloat}}[")
    for s in S2_list:
        lines.append(f"            {jl_bigc(s)},")
    lines.append(f"        ],")
    lines.append(f"    ),")
    return "\n".join(lines)


# ---- Cases --------------------------------------------------------------

# Selected representatives — not the full Cartesian product. Cover small-x
# (Rayleigh) through resonance regime through large-x. m covers real, weakly
# absorbing, sub-unity, and a water-with-realistic-absorption case.
CASES = [
    # Small / Rayleigh-ish
    (0.5,  1.33, 0.0),
    (0.5,  1.5,  0.1),
    (0.5,  0.75, 0.0),
    # Resonance regime
    (1.0,  1.5,  0.0),
    (1.0,  1.5,  0.1),
    (1.0,  0.75, 0.0),
    # Moderate x
    (5.0,  1.33, 0.0),
    (5.0,  1.5,  0.1),
    (5.0,  1.5,  0.5),
    (5.0,  0.75, 0.0),
    (5.0,  1.05, 0.001),
    # Large
    (10.0, 1.33, 0.0),
    (10.0, 1.5,  0.1),
    (50.0, 1.33, 0.0),
    (50.0, 1.5,  0.1),
    (100.0, 1.33, 0.0),
    (100.0, 1.5,  0.1),
    (200.0, 1.33, 0.0),
    (500.0, 1.33, 0.0),
]

MU_GRID = [-1.0, -0.5, 0.0, 0.5, 1.0]


def main():
    out_path = Path(__file__).resolve().parent.parent / "test" / "mpmath_reference.jl"
    blocks = []
    total_t0 = time.time()
    for idx, (x, mr, mi) in enumerate(CASES, start=1):
        N = truncation_N(x)
        t0 = time.time()
        a, b = mie_ab_mpmath(x, mr, mi, N)
        summ = mie_summaries(x, a, b)
        S1, S2 = mie_amplitudes(a, b, MU_GRID)
        dt = time.time() - t0
        print(f"  case {idx:2d}/{len(CASES)}  x={x:>7g}  m={mr}+{mi}j  N={N:4d}  "
              f"Q_ext≈{float(summ['Q_ext']):.6e}  ({dt:.1f}s)", flush=True)
        blocks.append(emit_case(idx, x, mr, mi, N, summ, S1, S2, MU_GRID))
    total_dt = time.time() - total_t0
    print(f"Total: {total_dt:.1f}s")

    mu_str = "[" + ", ".join(repr(float(v)) for v in MU_GRID) + "]"
    body = (
        "# Auto-generated by scripts/gen_mpmath_reference.py — do not edit by hand.\n"
        f"# Independent oracle: mpmath dps={mp.mp.dps} direct Bessel-function evaluation.\n"
        "# Bohren-Huffman convention m = n + ik (matches our Julia code).\n"
        "# Each numeric value is a BigFloat literal preserving full mpmath precision.\n\n"
        "module MpmathReference\n\n"
        f"const MU = BigFloat{mu_str}\n\n"
        "const CASES = [\n"
        + "\n".join(blocks)
        + "\n]\n\n"
        "end # module\n"
    )
    out_path.write_text(body)
    print(f"Wrote {len(CASES)} cases to {out_path}")


if __name__ == "__main__":
    main()
