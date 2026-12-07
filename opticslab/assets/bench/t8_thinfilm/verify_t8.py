"""E-level / closed-form physics verification for T8 (Variable-Angle Spectroscopic Thin-Film Reflectometry).

References:
  - Born & Wolf (1999), 'Principles of Optics', 7th ed., Section 1.6 (Characteristic Matrix of a Stratified Medium).
  - Macleod (2010), 'Thin-Film Optical Filters', 4th ed., CRC Press.
  - Abeles (1949), 'Sur la determination de l'indice et de l'epaisseur des couches minces transparentes', C.R. Acad. Sci.

Checks:
  1. Bare substrate (d=0): exact match to Fresnel s/p equations and exact Brewster zero R_p(arctan(n_sub)) == 0.
  2. Lossless energy conservation R + T == 1.0 to < 1e-14 for arbitrary multi-layer stacks (s & p pol, oblique angle).
  3. Quarter-wave AR coating (n1 = sqrt(n0*n_sub), d1 = lam/(4*n1)) gives exact R == 0 at normal incidence.
  4. Half-wave absentee layer (n1*d1 = lam/2) gives exact R == R_bare_substrate.
  5. Abeles Brewster condition: at theta = arctan(n_film), p-pol reflectance equals bare substrate R_p regardless
     of film thickness d (fringes vanish completely at film's Brewster angle!).
  6. 10-layer quarter-wave Bragg mirror (HL)^5 exact analytic peak reflectance (Macleod Eq. 5.15) to < 1e-13.
"""
import math, sys
import numpy as np


def tmm_reflectance(lam_nm, theta0_deg, layers, n_sub, pol="s", n0=1.0):
    """Exact 2x2 Abeles transfer-matrix reflectance R and transmittance T for isotropic lossless dielectric layers.
    layers: list of (n_layer_or_array, d_nm) from incident side (air) to substrate.
    Supports vectorized lam_nm (1D array) or scalar."""
    lam = np.atleast_1d(np.asarray(lam_nm, dtype=float))
    th0 = math.radians(float(theta0_deg))
    s0 = n0 * math.sin(th0)
    c0 = math.cos(th0)
    eta0 = n0 * c0 if pol == "s" else n0 / c0

    ns = np.broadcast_to(np.asarray(n_sub, dtype=complex), lam.shape)
    cs = np.sqrt(1.0 - (s0 / ns) ** 2)
    etas = ns * cs if pol == "s" else ns / cs

    # Accumulate 2x2 matrix elements M00, M01, M10, M11 vectorized over lam
    m00 = np.ones(lam.shape, dtype=complex)
    m01 = np.zeros(lam.shape, dtype=complex)
    m10 = np.zeros(lam.shape, dtype=complex)
    m11 = np.ones(lam.shape, dtype=complex)

    for n_lay, d_nm in layers:
        nj = np.broadcast_to(np.asarray(n_lay, dtype=complex), lam.shape)
        cj = np.sqrt(1.0 - (s0 / nj) ** 2)
        etaj = nj * cj if pol == "s" else nj / cj
        delta = (2.0 * math.pi / lam) * nj * float(d_nm) * cj
        cd = np.cos(delta)
        sd = np.sin(delta)
        a00, a01 = cd, (1j / etaj) * sd
        a10, a11 = 1j * etaj * sd, cd
        n00 = m00 * a00 + m01 * a10
        n01 = m00 * a01 + m01 * a11
        n10 = m10 * a00 + m11 * a10
        n11 = m10 * a01 + m11 * a11
        m00, m01, m10, m11 = n00, n01, n10, n11

    B = m00 + m01 * etas
    C = m10 + m11 * etas
    r = (eta0 * B - C) / (eta0 * B + C)
    R = np.abs(r) ** 2
    T = 4.0 * eta0 * np.real(etas) / (np.abs(eta0 * B + C) ** 2)
    if np.ndim(lam_nm) == 0:
        return float(R[0]), float(T[0])
    return np.real(R), np.real(T)


def run_all_checks():
    checks = []

    # 1. Bare substrate Fresnel & Brewster angle
    n_sub = 1.52
    th_B = math.degrees(math.atan(n_sub))
    Rp_B, _ = tmm_reflectance(600.0, th_B, [], n_sub, pol="p")
    Rs_0, _ = tmm_reflectance(600.0, 0.0, [], n_sub, pol="s")
    R0_ref = ((1.0 - n_sub) / (1.0 + n_sub)) ** 2
    checks.append(("Bare substrate normal Fresnel & Brewster R_p==0",
                   Rp_B < 1e-15 and abs(Rs_0 - R0_ref) < 1e-15,
                   f"Rp(theta_B)={Rp_B:.2e}, R(0)={Rs_0:.8f} vs {R0_ref:.8f}"))

    # 2. Lossless energy conservation R + T == 1 for multi-layer oblique stack
    lams = np.linspace(400.0, 900.0, 100)
    stack = [(2.15, 180.0), (1.46, 310.0), (1.85, 95.0)]
    max_err = 0.0
    for pol in ("s", "p"):
        for th in (0.0, 35.0, 68.0):
            R, T = tmm_reflectance(lams, th, stack, 1.78, pol=pol)
            max_err = max(max_err, float(np.max(np.abs(R + T - 1.0))))
    checks.append(("Multi-layer oblique R + T == 1 (s & p)", max_err < 1e-14, f"max_err={max_err:.2e}"))

    # 3. Quarter-wave AR coating
    n1_ar = math.sqrt(n_sub)
    d1_ar = 600.0 / (4.0 * n1_ar)
    R_ar, _ = tmm_reflectance(600.0, 0.0, [(n1_ar, d1_ar)], n_sub, pol="s")
    checks.append(("Quarter-wave AR coating R==0", R_ar < 1e-15, f"R_ar={R_ar:.2e}"))

    # 4. Half-wave absentee layer
    R_hw, _ = tmm_reflectance(600.0, 0.0, [(2.10, 600.0 / (2.0 * 2.10))], n_sub, pol="s")
    checks.append(("Half-wave absentee layer R==R_sub", abs(R_hw - R0_ref) < 1e-15, f"diff={abs(R_hw - R0_ref):.2e}"))

    # 5. Abeles Brewster condition: at theta = arctan(n_film), R_p(film) == R_p(bare sub) for ANY thickness d
    n_f = 1.92
    th_Bf = math.degrees(math.atan(n_f))
    Rp_sub, _ = tmm_reflectance(600.0, th_Bf, [], 1.52, pol="p")
    diffs = [abs(tmm_reflectance(600.0, th_Bf, [(n_f, d)], 1.52, pol="p")[0] - Rp_sub) for d in (123.0, 287.0, 541.0)]
    checks.append(("Abeles Brewster invariance across thickness", max(diffs) < 1e-14, f"max_diff={max(diffs):.2e}"))

    # 6. 10-layer quarter-wave Bragg mirror (HL)^5 exact Macleod Eq. 5.15
    nH, nL = 2.30, 1.46
    dH, dL = 600.0 / (4 * nH), 600.0 / (4 * nL)
    bragg = [(nH, dH), (nL, dL)] * 5
    R_bragg, _ = tmm_reflectance(600.0, 0.0, bragg, n_sub, pol="s")
    # Effective admittance of (HL)^5 on n_sub: Y = (nH/nL)^(2*5) * n_sub? Wait: (HL) transforms Y -> (nH/nL)^2 * Y!
    Y_eff = ((nH / nL) ** 10) * n_sub
    R_bragg_ref = ((1.0 - Y_eff) / (1.0 + Y_eff)) ** 2
    checks.append(("10-layer (HL)^5 Bragg mirror vs Macleod formula",
                   abs(R_bragg - R_bragg_ref) < 1e-13, f"R={R_bragg:.10f} vs {R_bragg_ref:.10f}"))

    bad = 0
    for name, ok, info in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {info}")
        if not ok:
            bad += 1
    print(f"\nT8 physics verify: {len(checks) - bad}/{len(checks)} passed")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
