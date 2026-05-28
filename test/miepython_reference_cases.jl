# Auto-extracted from https://miepython.readthedocs.io/en/latest/10_basic_tests.html
# Fetched on 2026-04-24.
#
# Each entry mirrors a specific test block on the source page; comments point
# back to the enclosing Python test class / method (the page renders the source
# of a Jupyter notebook — there are no prose "section headings" per case beyond
# the class + method names, so we use those for provenance).
#
# SIGN CONVENTION FOR REFRACTIVE INDEX
# -------------------------------------
# The miepython page consistently writes absorbing indices as `m = n - k*j`
# (negative imaginary part), e.g.:
#   m = 1.33 - 0.00001j        (water, slightly absorbing)
#   m = 1.5  - 1.0 j           (Wiscombe absorbing test series)
#   m = 1.1  - 25 j            (strongly absorbing, an/bn test)
#   m = 10.0 - 10.0 j          (metal-like)
#   m = 1.507 - 0.002 j        (single-angle scatter test)
#   m = 1e-10 - 1e10 j         (limit: perfectly reflecting)
#   m =  0    - 1e10 j         (limit: perfectly reflecting)
# This is the "m = n - ik" convention (time dep. exp(+iωt), k>0 absorbing).
# Bohren & Huffman use the opposite convention (m = n + ik, exp(-iωt)).
# When validating a BH-based Julia implementation, conjugate the m values
# below (i.e. flip the sign of im(m)) before calling the Julia routines —
# or, equivalently, pass `conj(m)` at the API boundary. The magnitudes of
# Qext, Qsca, Qback, g are invariant under this conjugation; S1, S2 pick up
# complex conjugation on each element.
#
# Naming: the page uses `qext, qsca, qback, g` (lowercase). We normalize to
# `Q_ext, Q_sca, Q_back, g` in this file for readability.
#
# Tolerances (`delta=...`) from the Python `assertAlmostEqual` calls are
# preserved so a Julia test can reproduce the same pass/fail criterion.

module MiepythonReferenceCases

# ---------------------------------------------------------------------------
# Low-level coefficient tests: an, bn (Mie expansion coefficients)
# Source: class `low_level`, method `test_02_an_bn`
# Note the page comment: "Test values from Sergio Aragon's Mie Scattering in
# Mathematica". `mie.an_bn(m, x, 0)` returns arrays `a, b`; values below
# reference `a[0]`, `b[0]` (first coefficient, i.e. n=1 in Mie notation) or
# `a[1]`, `b[1]` (second coefficient, n=2) as indicated by `index`.
# ---------------------------------------------------------------------------

const AN_BN_CASES = [
    (
        name    = "aragon_mathematica_x50_m133",
        section = "low_level.test_02_an_bn",
        m       = complex(4.0/3.0, 0.0),
        x       = 50.0,
        index   = 1,                                    # Python a[0], b[0] => n=1
        a       = complex( 0.5311058892948411929, -0.4990314856310943073),
        b       = complex( 0.7919244759352004773, -0.4059311522289938238),
        a_delta = 1e-8, b_delta = 1e-5,
    ),
    (
        name    = "aragon_mathematica_x2_m1p5m1j",
        section = "low_level.test_02_an_bn",
        m       = complex(1.5, -1.0),
        x       = 2.0,
        index   = 1,
        a       = complex( 0.5465202033970914511, -0.1523738572575972279),
        b       = complex( 0.3897147278879423235,  0.2278960752564908264),
        a_delta = 1e-8, b_delta = 1e-5,
    ),
    (
        name    = "aragon_mathematica_x2_m1p1m25j_n2",
        section = "low_level.test_02_an_bn",
        m       = complex(1.1, -25.0),
        x       = 2.0,
        index   = 2,                                    # Python a[1], b[1] => n=2
        a       = complex( 0.324433578437, -0.465627763266),
        b       = complex( 0.060464399088,  0.236805417045),
        a_delta = 1e-4, b_delta = 1e-4,
    ),
]

# ---------------------------------------------------------------------------
# Efficiency cases: (m, x) -> (Q_ext, Q_sca, Q_back, g)
# Missing fields indicate values the page does NOT assert on for that case.
# `Q_back_from_S1` = true means the page derives Q_back from a published S1(180°)
# value rather than asserting a literal Q_back number; the reference Q_back is
# |2*S1/x|^2 and the S1 literal is included so we can reconstruct it exactly.
# ---------------------------------------------------------------------------

const EFFICIENCY_CASES = [
    # -------- non_absorbing ------------------------------------------------
    (
        name    = "bh_dielectric",
        section = "non_absorbing.test_03_bh_dielectric",
        note    = "Bohren & Huffman dielectric example; m=1.55, lambda=0.6328, r=0.525",
        m       = complex(1.55, 0.0),
        x       = 2*pi*0.525/0.6328,                    # page computes x on the fly
        Q_ext   = 3.10543,
        Q_sca   = 3.10543,
        Q_back  = 2.92534,
        g       = 0.63314,
        delta   = 1e-5,
    ),
    (
        name    = "non_dielectric",
        section = "non_absorbing.test_04_non_dielectric",
        note    = "m = 1.55 - 0.1j, lambda=0.6328, r=0.525",
        m       = complex(1.55, -0.1),
        x       = 2*pi*0.525/0.6328,
        Q_ext   = 2.86165188243,
        Q_sca   = 1.66424911991,
        Q_back  = 0.20599534080,
        g       = 0.80128972639,
        delta   = 1e-7,
    ),

    # MIEV0 (Wiscombe) non-absorbing series; Q_back asserted via S1(180°)
    (
        name        = "wiscombe_miev0_case5_nonabs",
        section     = "non_absorbing.test_05_wiscombe_non_absorbing",
        note        = "MIEV0 Test Case 5",
        m           = complex(0.75, 0.0),
        x           = 0.099,
        Q_sca       = 0.000007,
        g           = 0.001448,
        S1_backscat = complex( 1.81756e-8, -1.64810e-4),
        Q_back      = abs2(2*complex( 1.81756e-8, -1.64810e-4)/0.099),
        delta       = 1e-6,
    ),
    (
        name        = "wiscombe_miev0_case6_nonabs",
        section     = "non_absorbing.test_05_wiscombe_non_absorbing",
        note        = "MIEV0 Test Case 6",
        m           = complex(0.75, 0.0),
        x           = 0.101,
        Q_sca       = 0.000008,
        g           = 0.001507,
        S1_backscat = complex( 2.04875e-08, -1.74965e-04),
        Q_back      = abs2(2*complex( 2.04875e-08, -1.74965e-04)/0.101),
        delta       = 1e-6,
    ),
    (
        name        = "wiscombe_miev0_case7_nonabs",
        section     = "non_absorbing.test_05_wiscombe_non_absorbing",
        note        = "MIEV0 Test Case 7",
        m           = complex(0.75, 0.0),
        x           = 10.0,
        Q_sca       = 2.232265,
        g           = 0.896473,
        S1_backscat = complex(-1.07857e00, -3.60881e-02),
        Q_back      = abs2(2*complex(-1.07857e00, -3.60881e-02)/10.0),
        delta       = 1e-6,
    ),
    (
        name        = "wiscombe_miev0_case8_nonabs",
        section     = "non_absorbing.test_05_wiscombe_non_absorbing",
        note        = "MIEV0 Test Case 8",
        m           = complex(0.75, 0.0),
        x           = 1000.0,
        Q_sca       = 1.997908,
        g           = 0.844944,
        S1_backscat = complex( 1.70578e01,  4.84251e02),
        Q_back      = abs2(2*complex( 1.70578e01,  4.84251e02)/1000.0),
        delta       = 1e-6,
    ),

    # OLD MIEV0 (non-absorbing) — Q_back expressed either via S1(180°) or via
    # the published differential-cross-section tabulation 4*sigma_b/x^2.
    (
        name        = "wiscombe_old_miev0_case1",
        section     = "non_absorbing.test_05_old_wiscombe_non_absorbing",
        note        = "OLD MIEV0 Test Case 1",
        m           = complex(1.5, 0.0),
        x           = 10.0,
        Q_sca       = 2.8820,
        Q_sca_delta = 1e-4,
        S1_backscat = complex(4.322e00, 4.868e00),
        Q_back      = abs2(2*complex(4.322e00, 4.868e00)/10.0),
        Q_back_delta = 1e-4,
    ),
    (
        name        = "wiscombe_old_miev0_case2",
        section     = "non_absorbing.test_05_old_wiscombe_non_absorbing",
        note        = "OLD MIEV0 Test Case 2",
        m           = complex(1.5, 0.0),
        x           = 100.0,
        Q_sca       = 2.0944,
        Q_sca_delta = 1e-4,
        S1_backscat = complex(4.077e01, 5.175e01),
        Q_back      = abs2(2*complex(4.077e01, 5.175e01)/100.0),
        Q_back_delta = 1e-4,
    ),
    (
        name        = "wiscombe_old_miev0_case3",
        section     = "non_absorbing.test_05_old_wiscombe_non_absorbing",
        note        = "OLD MIEV0 Test Case 3",
        m           = complex(1.5, 0.0),
        x           = 1000.0,
        Q_sca       = 2.0139,
        Q_sca_delta = 1e-4,
        # page: G = 4 * 2.576e06 / x**2   (published differential backscatter)
        Q_back      = 4*2.576e06/1000.0^2,
        Q_back_delta = 1e-3,
    ),
    (
        name        = "wiscombe_old_miev0_case4",
        section     = "non_absorbing.test_05_old_wiscombe_non_absorbing",
        note        = "OLD MIEV0 Test Case 4",
        m           = complex(1.5, 0.0),
        x           = 5000.0,
        Q_sca       = 2.0086,
        Q_sca_delta = 1e-4,
        # page: G = 4 * 2.378e08 / x**2
        Q_back      = 4*2.378e08/5000.0^2,
        Q_back_delta = 3e-3,
    ),

    # -------- absorbing ---------------------------------------------------
    # Wiscombe water (slightly absorbing) — tolerance 1e-6 unless noted.
    (
        name    = "wiscombe_miev0_case9_water",
        section = "absorbing.test_06_wiscombe_water_absorbing",
        note    = "MIEV0 Test Case 9",
        m       = complex(1.33, -0.00001),
        x       = 1.0,
        Q_sca   = 0.093923,
        g       = 0.184517,
        delta   = 1e-6,
    ),
    (
        name    = "wiscombe_miev0_case10_water",
        section = "absorbing.test_06_wiscombe_water_absorbing",
        note    = "MIEV0 Test Case 10",
        m       = complex(1.33, -0.00001),
        x       = 100.0,
        Q_sca   = 2.096594,
        g       = 0.868959,
        delta   = 1e-6,
    ),
    (
        name    = "wiscombe_miev0_case11_water",
        section = "absorbing.test_06_wiscombe_water_absorbing",
        note    = "MIEV0 Test Case 11",
        m       = complex(1.33, -0.00001),
        x       = 10000.0,
        Q_sca   = 1.723857,
        g       = 0.907840,
        delta   = 1e-6,
    ),

    # Wiscombe absorbing m = 1.5 - 1j
    (
        name    = "wiscombe_miev0_case12",
        section = "absorbing.test_07_wiscombe_absorbing",
        note    = "MIEV0 Test Case 12",
        m       = complex(1.5, -1.0),
        x       = 0.055,
        Q_sca   = 0.000011,
        g       = 0.000491,
        delta   = 1e-6,
    ),
    (
        name    = "wiscombe_miev0_case13",
        section = "absorbing.test_07_wiscombe_absorbing",
        note    = "MIEV0 Test Case 13",
        m       = complex(1.5, -1.0),
        x       = 0.056,
        Q_sca   = 0.000012,
        g       = 0.000509,
        delta   = 1e-6,
    ),
    (
        name    = "wiscombe_miev0_case14",
        section = "absorbing.test_07_wiscombe_absorbing",
        note    = "MIEV0 Test Case 14",
        m       = complex(1.5, -1.0),
        x       = 1.0,
        Q_sca   = 0.6634538,
        g       = 0.192136,
        delta   = 1e-6,
    ),
    (
        name         = "wiscombe_miev0_case15",
        section      = "absorbing.test_07_wiscombe_absorbing",
        note         = "MIEV0 Test Case 15 (loose tolerances: 1e-3 / 1e-2 / 1e-3)",
        m            = complex(1.5, -1.0),
        x            = 100.0,
        Q_sca        = 1.283697,   Q_sca_delta = 1e-3,
        Q_ext        = 2.097502,   Q_ext_delta = 1e-2,
        g            = 0.850252,   g_delta     = 1e-3,
    ),
    (
        name    = "wiscombe_miev0_case16",
        section = "absorbing.test_07_wiscombe_absorbing",
        note    = "MIEV0 Test Case 16",
        m       = complex(1.5, -1.0),
        x       = 10000.0,
        Q_sca   = 1.236575,
        Q_ext   = 2.004368,
        g       = 0.846309,
        delta   = 1e-6,
    ),

    # Wiscombe strongly absorbing / metallic m = 10 - 10j
    (
        name    = "wiscombe_miev0_case17_metal",
        section = "absorbing.test_08_wiscombe_more_absorbing",
        note    = "MIEV0 Test Case 17",
        m       = complex(10.0, -10.0),
        x       = 1.0,
        Q_sca   = 2.049405,
        g       = -0.110664,
        delta   = 1e-6,
    ),
    (
        name    = "wiscombe_miev0_case18_metal",
        section = "absorbing.test_08_wiscombe_more_absorbing",
        note    = "MIEV0 Test Case 18",
        m       = complex(10.0, -10.0),
        x       = 100.0,
        Q_sca   = 1.836785,
        g       = 0.556215,
        delta   = 1e-6,
    ),
    (
        name    = "wiscombe_miev0_case19_metal",
        section = "absorbing.test_08_wiscombe_more_absorbing",
        note    = "MIEV0 Test Case 19",
        m       = complex(10.0, -10.0),
        x       = 10000.0,
        Q_sca   = 1.795393,
        g       = 0.548194,
        delta   = 1e-6,
    ),

    (
        name    = "single_nonmagnetic",
        section = "absorbing.test_09_single_nonmagnetic",
        note    = "m = 1.5 - 0.5j, x = 2.5",
        m       = complex(1.5, -0.5),
        x       = 2.5,
        Q_ext   = 2.562873497454734,
        Q_sca   = 1.097071819088392,
        Q_back  = 0.123586468179818,
        g       = 0.748905978948507,
        delta   = 1e-7,
    ),

    # -------- perfectly_reflecting (m = 0) ---------------------------------
    # The page uses `m = 0` as a sentinel for a perfectly reflecting sphere.
    # Our Julia Mie implementation may require the limit `m -> inf + inf*j`
    # (or a dedicated PEC branch); reconcile at the call site.
    (
        name    = "wiscombe_pec_case0",
        section = "perfectly_reflecting.test_11_wiscombe_perfectly_reflecting",
        note    = "MIEV0 PEC Test Case 0 (perfectly reflecting sphere, m=0 sentinel)",
        m       = complex(0.0, 0.0),
        x       = 0.001,
        Q_sca   = 3.3333e-12,
        delta   = 1e-13,
    ),
    (
        name         = "wiscombe_pec_case1",
        section      = "perfectly_reflecting.test_11_wiscombe_perfectly_reflecting",
        note         = "MIEV0 PEC Test Case 1",
        m            = complex(0.0, 0.0),
        x            = 0.099,
        Q_sca        = 0.000321,   Q_sca_delta = 1e-4,
        g            = -0.397357,  g_delta     = 1e-3,
    ),
    (
        name         = "wiscombe_pec_case2",
        section      = "perfectly_reflecting.test_11_wiscombe_perfectly_reflecting",
        note         = "MIEV0 PEC Test Case 2",
        m            = complex(0.0, 0.0),
        x            = 0.101,
        Q_sca        = 0.000348,   Q_sca_delta = 1e-4,
        g            = -0.397262,  g_delta     = 1e-3,
    ),
    (
        name         = "wiscombe_pec_case3",
        section      = "perfectly_reflecting.test_11_wiscombe_perfectly_reflecting",
        note         = "MIEV0 PEC Test Case 3",
        m            = complex(0.0, 0.0),
        x            = 100.0,
        Q_sca        = 2.008102,   Q_sca_delta = 1e-4,
        g            = 0.500926,   g_delta     = 1e-4,
    ),
    (
        name         = "wiscombe_pec_case4",
        section      = "perfectly_reflecting.test_11_wiscombe_perfectly_reflecting",
        note         = "MIEV0 PEC Test Case 4",
        m            = complex(0.0, 0.0),
        x            = 10000.0,
        Q_sca        = 2.000289,   Q_sca_delta = 1e-4,
        g            = 0.500070,   g_delta     = 1e-4,
    ),

    # -------- small spheres (small.test_10_small_spheres) ------------------
    # These cases assert on Q_ext and g (rather than Q_sca). Many duplicate
    # (m, x) pairs from other suites — intentional: they check the small-x
    # asymptotic path through the code.
    (
        name    = "small_m0p75_x0p099",
        section = "small.test_10_small_spheres",
        note    = "MIEV0 small-sphere Case 5 echo",
        m       = complex(0.75, 0.0),
        x       = 0.099,
        Q_ext   = 0.000007,
        g       = 0.001448,
        delta   = 1e-6,
    ),
    (
        name    = "small_m0p75_x0p101",
        section = "small.test_10_small_spheres",
        note    = "MIEV0 small-sphere Case 6 echo",
        m       = complex(0.75, 0.0),
        x       = 0.101,
        Q_ext   = 0.000008,
        g       = 0.001507,
        delta   = 1e-6,
    ),
    (
        name    = "small_m1p5m1j_x0p055",
        section = "small.test_10_small_spheres",
        m       = complex(1.5, -1.0),
        x       = 0.055,
        Q_ext   = 0.101491,
        g       = 0.000491,
        delta   = 1e-6,
    ),
    (
        name    = "small_m1p5m1j_x0p056",
        section = "small.test_10_small_spheres",
        m       = complex(1.5, -1.0),
        x       = 0.056,
        Q_ext   = 0.103347,
        g       = 0.000509,
        delta   = 1e-6,
    ),
    (
        name    = "small_m_1e-10_m_1e10j_x0p099",
        section = "small.test_10_small_spheres",
        note    = "Perfectly-reflecting limit via m = 1e-10 - 1e10j",
        m       = complex(1e-10, -1e10),
        x       = 0.099,
        Q_ext   = 0.000321,
        Q_ext_delta = 1e-6,
        g       = -0.397357,
        g_delta = 1e-4,
    ),
    (
        name    = "small_m_1e-10_m_1e10j_x0p101",
        section = "small.test_10_small_spheres",
        note    = "Perfectly-reflecting limit via m = 1e-10 - 1e10j",
        m       = complex(1e-10, -1e10),
        x       = 0.101,
        Q_ext   = 0.000348,
        g       = -0.397262,
        delta   = 1e-6,
    ),
    (
        name    = "small_m_0_m_1e10j_x0p099",
        section = "small.test_10_small_spheres",
        note    = "Perfectly-reflecting limit via m = 0 - 1e10j",
        m       = complex(0.0, -1e10),
        x       = 0.099,
        Q_ext   = 0.000321,
        Q_ext_delta = 1e-6,
        g       = -0.397357,
        g_delta = 1e-4,
    ),
    (
        name    = "small_m_0_m_1e10j_x0p101",
        section = "small.test_10_small_spheres",
        note    = "Perfectly-reflecting limit via m = 0 - 1e10j",
        m       = complex(0.0, -1e10),
        x       = 0.101,
        Q_ext   = 0.000348,
        Q_ext_delta = 1e-6,
        g       = -0.397262,
        g_delta = 1e-4,
    ),
]

# ---------------------------------------------------------------------------
# Angle-resolved scattering (S1, S2 amplitude functions)
# Source: class `angle_scattering`.
#
# For test_12_scatter_function the page multiplies the raw S1/S2 by
# sqrt(pi * x^2 * Q_ext) before asserting — the reference values below are
# the NORMALIZED ones (i.e. S1_norm = S1_raw * sqrt(pi*x^2*Q_ext)). Keep this
# in mind when comparing to Bohren-Huffman S1, S2 conventions: miepython's
# native S1/S2 are normalized so that sum |S|^2 over all solid angle gives 1;
# multiplying by sqrt(pi*x^2*Q_ext) recovers the conventional (unnormalized)
# far-field amplitude.
# ---------------------------------------------------------------------------

const PHASE_FUNCTION_CASES = [
    (
        name    = "scatter_function_x1_m1p5m1j",
        section = "angle_scattering.test_12_scatter_function",
        note    = "S1, S2 multiplied by sqrt(pi*x^2*Qext) before comparison.",
        x       = 1.0,
        m       = complex(1.5, -1.0),
        # theta grid: 0:30:180 degrees (7 points), mu = cos(theta)
        theta_deg = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0],
        mu        = [cosd(0.0), cosd(30.0), cosd(60.0), cosd(90.0),
                     cosd(120.0), cosd(150.0), cosd(180.0)],
        S1 = ComplexF64[
            complex( 0.584080,  0.190515),   # theta =   0
            complex( 0.565702,  0.187200),   # theta =  30
            complex( 0.517525,  0.178443),   # theta =  60
            complex( 0.456340,  0.167167),   # theta =  90
            complex( 0.400212,  0.156643),   # theta = 120
            complex( 0.362157,  0.149391),   # theta = 150
            complex( 0.348844,  0.146829),   # theta = 180
        ],
        S2 = ComplexF64[
            complex( 0.584080,  0.190515),
            complex( 0.500161,  0.145611),
            complex( 0.287964,  0.041054),
            complex( 0.0362285,-0.0618265),
            complex(-0.174875, -0.122959),
            complex(-0.305682, -0.143846),
            complex(-0.348844, -0.146829),
        ],
        delta = 1e-6,
    ),
    (
        name    = "single_angle_backscatter",
        section = "angle_scattering.test_13_single_angle",
        note    = "Single mu = -1 (backscatter); S1/S2 NOT renormalized on the page.",
        x       = 0.7086,
        m       = complex(1.507, -0.002),
        mu      = [-1.0],
        S1      = ComplexF64[complex( 0.02452300864212876,  0.29539154027629805)],
        S2      = ComplexF64[complex(-0.02452300864212876, -0.29539154027629805)],
        delta   = 1e-6,
    ),
]

end # module
