#!/usr/bin/env python3
"""Probe scattnlay's stability ceiling for the Moon-at-10MHz problem.

Mätzler (IAP Bern, 2002, §3.1.1) warns that conventional Mie codes break
somewhere in x ∈ [1e4, 1e5] for moderate m″.  We need to verify a Julia
result of |E|² ≈ 1.12e6 right behind the Moon at x ≈ 3.6e5, so first we
need to know whether scattnlay can be used as an oracle here at all.

Strategy: ladder up x = 1e4, 1e5, 3.6e5 with the same m = 2.2 + 0.02i,
each call wrapped in a 5-min timeout and a try/except.  Print the
spherical components (E_r, E_θ, E_φ) and |E|² when it works; the
exception/symptom when it doesn't.

Run:

    cd /path/to/Mie_Theory_LuSEENight && source .venv/bin/activate && \\
        python scripts/check_moon_scattnlay.py
"""

from __future__ import annotations

import math
import signal
import time
import traceback

import numpy as np

from scattnlay import fieldnlay


M = 2.2 + 0.02j

# Moon @ 10 MHz numbers, for reference.
MOON_R = 1.737e6     # metres
LAMBDA = 30.0        # metres
K = 2.0 * math.pi / LAMBDA
MOON_X = K * MOON_R  # ≈ 3.638e5

TIMEOUT_SECONDS = 300  # 5 minutes per call


# ---------------------------------------------------------------------------
# Timeout machinery
# ---------------------------------------------------------------------------

class TimeoutError_(Exception):
    pass


def _alarm_handler(signum, frame):  # noqa: ARG001
    raise TimeoutError_("scattnlay call exceeded timeout")


def call_with_timeout(fn, *args, timeout=TIMEOUT_SECONDS, **kwargs):
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(timeout)
    t0 = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
    return result, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# scattnlay wrapper (mirrors gen_near_field_references.py)
# ---------------------------------------------------------------------------

def cart_to_spherical(Ex, Ey, Ez, mu, phi):
    sin_t = math.sqrt(max(0.0, 1.0 - mu * mu))
    cos_t = mu
    sin_p = math.sin(phi)
    cos_p = math.cos(phi)
    Er = sin_t * cos_p * Ex + sin_t * sin_p * Ey + cos_t * Ez
    Et = cos_t * cos_p * Ex + cos_t * sin_p * Ey - sin_t * Ez
    Ep = -sin_p * Ex + cos_p * Ey
    return Er, Et, Ep


def scattnlay_field(x, m, kr, mu, phi):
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


# ---------------------------------------------------------------------------
# Diagnose one (x, kr/x, mu, phi) point
# ---------------------------------------------------------------------------

def probe(label, x, kor, mu=1.0, phi=0.0):
    kr = kor * x
    print(f"--- {label}")
    print(f"    x = {x:.6g}, m = {M}, kr/x = {kor}, kr = {kr:.6g}, "
          f"mu = {mu}, phi = {phi}")
    try:
        (Er, Et, Ep), elapsed = call_with_timeout(
            scattnlay_field, x, M, kr, mu, phi)
    except TimeoutError_ as e:
        print(f"    TIMEOUT after {TIMEOUT_SECONDS}s: {e}")
        return None
    except Exception as e:  # noqa: BLE001
        print(f"    EXCEPTION after attempting call: "
              f"{type(e).__name__}: {e}")
        traceback.print_exc()
        return None

    intensity = abs(Er) ** 2 + abs(Et) ** 2 + abs(Ep) ** 2

    def fmt(z):
        return f"({z.real:+.6e}{z.imag:+.6e}j)"

    bad = (
        any(math.isnan(c) for z in (Er, Et, Ep) for c in (z.real, z.imag))
        or any(math.isinf(c) for z in (Er, Et, Ep) for c in (z.real, z.imag))
    )
    flag = "  *** NaN/Inf ***" if bad else ""
    print(f"    E_r = {fmt(Er)}")
    print(f"    E_θ = {fmt(Et)}")
    print(f"    E_φ = {fmt(Ep)}")
    print(f"    |E|^2 = {intensity:.6e}{flag}")
    print(f"    elapsed: {elapsed:.2f}s")
    return intensity


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"Moon @ 10 MHz: x = k*R = {MOON_X:.6e}")
    print(f"m = {M}; timeout/call = {TIMEOUT_SECONDS}s")
    print()

    # Stepping stones: confirm scattnlay works at moderate x.
    print("=== Stepping stones (look for breakdown between 1e4 and 1e5) ===")
    probe("x = 1e4, kr/x = 1.016", x=1.0e4, kor=1.016)
    probe("x = 3e4, kr/x = 1.016", x=3.0e4, kor=1.016)
    probe("x = 1e5, kr/x = 1.016", x=1.0e5, kor=1.016)
    probe("x = 3e5, kr/x = 1.016", x=3.0e5, kor=1.016)
    print()

    # Moon scale: the actual cross-check we want.
    print("=== Moon scale (x = k*R_moon) ===")
    probe("Moon antipode (kr/x = 1.016, mu=+1, phi=0)",
          x=MOON_X, kor=1.016, mu=1.0, phi=0.0)
    probe("Moon farther out (kr/x = 1.1)",
          x=MOON_X, kor=1.1, mu=1.0, phi=0.0)
    probe("Moon far field (kr/x = 5)",
          x=MOON_X, kor=5.0, mu=1.0, phi=0.0)


if __name__ == "__main__":
    main()
