"""Physics core and quantitative E-level verification for T14: Variable-Angle Spectroscopic Rotating-Analyzer Ellipsometry.

References:
  - Azzam, R. M. A. & Bashara, N. M. (1977), Ellipsometry and Polarized Light, Ch. 4 (RAE Jones calculus).
  - Fujiwara, H. (2007), Spectroscopic Ellipsometry: Principles and Applications, Ch. 2 & 4.
  - Malitson, I. H. (1965), "Interspecimen Comparison of the Refractive Index of Fused Silica",
    J. Opt. Soc. Am. 55(10), 1205-1209 (exact Sellmeier for fused silica substrate).
"""
import cmath, json, math, os
import numpy as np

# Exact Malitson (1965) Fused Silica Sellmeier coefficients (lambda in um)
SILICA_B = (0.6961663, 0.4079426, 0.8974794)
SILICA_C = (0.0684043 ** 2, 0.1162414 ** 2, 9.896161 ** 2)


def n_silica(lam_nm):
    """Exact Malitson (1965) refractive index of fused silica."""
    l2 = (lam_nm * 1e-3) ** 2
    s = 1.0
    for b, c in zip(SILICA_B, SILICA_C):
        s += b * l2 / (l2 - c)
    return float(math.sqrt(s))


def film_nk(lam_nm, n633, B_n, k633):
    """Absorbing film complex refractive index n(lam) + i*k(lam) with Cauchy dispersion + UV-tail absorption:
       n(lam) = n633 + B_n * (lam_um^-2 - 0.6328^-2)
       k(lam) = k633 * (0.6328 / lam_um)^1.5
    """
    lu = lam_nm * 1e-3
    n_val = n633 + B_n * (1.0 / (lu * lu) - 1.0 / (0.6328 * 0.6328))
    k_val = max(0.0, k633 * ((0.6328 / lu) ** 1.5))
    return complex(n_val, k_val)


def _cos_theta_complex(n0, sin_t0, n_layer):
    """Complex cos(theta) in absorbing medium ensuring Im(n_layer * cos_theta) >= 0 (decaying wave for exp(-i w t))."""
    sin_t = (n0 * sin_t0) / n_layer
    c = cmath.sqrt(1.0 - sin_t * sin_t)
    if (n_layer * c).imag < 0.0:
        c = -c
    return c


def fresnel_film_rp_rs(lam_nm, theta_deg, n1_complex, d_nm, n_sub_complex, n0=1.0):
    """Exact Airy complex reflection coefficients (r_p, r_s) for an absorbing thin film of thickness d_nm
    on a semi-infinite substrate in ambient n0 (e^{-i w t} convention, n = n + i k, k >= 0).
    Uses Mueller/Nebraska ellipsometry convention so at normal incidence r_p = -r_s (Wait: standard Fresnel
    r_p = (n_j cos_i - n_i cos_j)/(n_j cos_i + n_i cos_j), r_s = (n_i cos_i - n_j cos_j)/(n_i cos_i + n_j cos_j);
    at theta=0, r_p = -r_s => rho = -1 -> Delta = 180 deg, matching standard ellipsometry convention!).
    """
    th = math.radians(theta_deg)
    c0 = complex(math.cos(th), 0.0)
    s0 = math.sin(th)
    n0c = complex(n0, 0.0)
    c1 = _cos_theta_complex(n0c, s0, n1_complex)
    c2 = _cos_theta_complex(n0c, s0, n_sub_complex)

    r01_p = (n1_complex * c0 - n0c * c1) / (n1_complex * c0 + n0c * c1)
    r12_p = (n_sub_complex * c1 - n1_complex * c2) / (n_sub_complex * c1 + n1_complex * c2)
    r01_s = (n0c * c0 - n1_complex * c1) / (n0c * c0 + n1_complex * c1)
    r12_s = (n1_complex * c1 - n_sub_complex * c2) / (n1_complex * c1 + n_sub_complex * c2)

    beta = (2.0 * math.pi * d_nm / lam_nm) * n1_complex * c1
    e2ib = cmath.exp(2j * beta)  # Im(beta) >= 0 => |e2ib| <= 1

    rp = (r01_p + r12_p * e2ib) / (1.0 + r01_p * r12_p * e2ib)
    rs = (r01_s + r12_s * e2ib) / (1.0 + r01_s * r12_s * e2ib)
    return rp, rs


def psi_delta_deg(rp, rs):
    """Return ellipsometric angles (Psi_deg in [0, 90], Delta_deg in (-180, 180]) from rho = rp / rs."""
    rho = rp / rs
    psi = math.degrees(math.atan(abs(rho)))
    delta = math.degrees(cmath.phase(rho))
    return float(psi), float(delta)


def rae_fourier_coeffs(rho, P_true_deg, comp_in=False, delta_C_deg=90.0):
    """Exact Rotating-Analyzer Ellipsometer normalized Fourier coefficients (alpha, beta) for
       I(A) = I0 * [1 + alpha * cos(2A) + beta * sin(2A)]
    with polarizer at P_true_deg and optional p-axis compensator retardance delta_C_deg.
    """
    P = math.radians(P_true_deg)
    rho_eff = rho * (cmath.exp(1j * math.radians(delta_C_deg)) if comp_in else 1.0)
    Ep = rho_eff * math.cos(P)
    Es = complex(math.sin(P), 0.0)
    denom = abs(Ep) ** 2 + abs(Es) ** 2
    alpha = (abs(Ep) ** 2 - abs(Es) ** 2) / denom
    beta = (2.0 * (Ep * Es.conjugate()).real) / denom
    return float(alpha), float(beta)


def run_verification():
    checks = []
    lam = 632.8
    ns = complex(n_silica(lam), 0.0)
    nf = complex(2.25, 0.25)

    # 1. Exact Malitson (1965) Fused Silica index at 632.8 nm (literature: 1.45702)
    checks.append(dict(name="malitson_silica_632_8nm", ok=abs(ns.real - 1.45702) < 5e-5, n=round(ns.real, 6)))

    # 2. Zero-thickness limit (d=0) matches bare substrate Fresnel & Brewster angle (Psi=0 at atan(ns))
    th_b = math.degrees(math.atan(ns.real))
    rp_b, rs_b = fresnel_film_rp_rs(lam, th_b, nf, 0.0, ns)
    psi_b, _ = psi_delta_deg(rp_b, rs_b)
    checks.append(dict(name="zero_thickness_brewster", ok=(abs(rp_b) < 1e-14 and psi_b < 1e-12),
                       theta_B=round(th_b, 4), psi_deg=psi_b))

    # 3. Optically thick absorbing film limit (d -> 5000 nm): total reflection converges to bulk r01
    rp_inf, rs_inf = fresnel_film_rp_rs(lam, 65.0, nf, 5000.0, ns)
    # Direct bulk interface air -> nf
    th = math.radians(65.0)
    c0 = complex(math.cos(th), 0.0)
    c1 = _cos_theta_complex(1.0 + 0j, math.sin(th), nf)
    r01_p = (nf * c0 - c1) / (nf * c0 + c1)
    r01_s = (c0 - nf * c1) / (c0 + nf * c1)
    thick_err = max(abs(rp_inf - r01_p), abs(rs_inf - r01_s))
    checks.append(dict(name="thick_absorbing_bulk_limit", ok=thick_err < 1e-10, err=thick_err))

    # 4. Passive energy bound |r_p|^2 <= 1, |r_s|^2 <= 1 across angles and absorbing films
    max_R = 0.0
    for th_d in [20.0, 50.0, 70.0, 82.0]:
        for d_nm in [30.0, 95.0, 210.0]:
            rp, rs = fresnel_film_rp_rs(lam, th_d, nf, d_nm, ns)
            max_R = max(max_R, abs(rp) ** 2, abs(rs) ** 2)
    checks.append(dict(name="passive_reflectance_bound", ok=max_R <= 1.0 + 1e-14, max_R=round(max_R, 6)))

    # 5. Exact RAE Fourier harmonic equivalence against direct Jones analyzer sweep I(A) = |Ep cos A + Es sin A|^2
    rp, rs = fresnel_film_rp_rs(lam, 68.0, nf, 110.0, ns)
    rho = rp / rs
    P_deg, dC = 43.2, 86.5
    alpha, beta = rae_fourier_coeffs(rho, P_deg, comp_in=True, delta_C_deg=dC)
    A = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    Ep = rho * cmath.exp(1j * math.radians(dC)) * math.cos(math.radians(P_deg))
    Es = math.sin(math.radians(P_deg))
    I_direct = np.abs(Ep * np.cos(A) + Es * np.sin(A)) ** 2
    I_norm = I_direct / np.mean(I_direct)
    a_num = 2.0 * float(np.mean(I_norm * np.cos(2.0 * A)))
    b_num = 2.0 * float(np.mean(I_norm * np.sin(2.0 * A)))
    rae_err = max(abs(alpha - a_num), abs(beta - b_num))
    checks.append(dict(name="rae_jones_fourier_exact", ok=rae_err < 1e-13, err=rae_err))

    # 6. Exact straight-through calibration identities: alpha = -sin(2*dP), beta(comp_in, P=45) = cos(delta_C)
    dP = 2.7
    a_st, _ = rae_fourier_coeffs(1.0 + 0j, 45.0 + dP, comp_in=False)
    _, b_st_c = rae_fourier_coeffs(1.0 + 0j, 45.0, comp_in=True, delta_C_deg=dC)
    cal_err = max(abs(a_st - (-math.sin(math.radians(2.0 * dP)))), abs(b_st_c - math.cos(math.radians(dC))))
    checks.append(dict(name="straight_through_calibration_identities", ok=cal_err < 1e-14, err=cal_err))

    for c in checks:
        c["ok"] = bool(c["ok"])
    passed = sum(1 for c in checks if c["ok"])
    out = dict(passed=passed, total=len(checks), all_ok=(passed == len(checks)), checks=checks)
    out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_t14.json")
    json.dump(out, open(out_p, "w"), indent=2)
    for c in checks:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: { {k: v for k, v in c.items() if k not in ('name', 'ok')} }")
    print(f"T14 physics verification: {passed}/{len(checks)}")
    return out


if __name__ == "__main__":
    res = run_verification()
    raise SystemExit(0 if res["all_ok"] else 1)
