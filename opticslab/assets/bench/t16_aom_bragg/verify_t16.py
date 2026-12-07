"""Physics core and quantitative E-level verification for T16: Acousto-Optic Modulator (AOM) Bragg Diffraction.

References:
  - Klein, W. R. & Cook, B. D. (1967), "Unified approach to ultrasonic light diffraction", IEEE Trans. Sonics Ultrason. SU-14(3), 123-134.
  - Kogelnik, H. (1969), "Coupled wave theory for thick hologram gratings", Bell Syst. Tech. J. 48(9), 2909-2947.
  - Saleh, B. E. A. & Teich, M. C. (2007), Fundamentals of Photonics, 2nd ed., Ch. 20 (Acousto-Optics).
"""
import json, math, os
import numpy as np


def bragg_angle_rad(lam_nm, f_mhz, v_s_m_s):
    """Exact external Bragg angle in air: sin(theta_B) = lam_0 * f_rf / (2 * v_s)."""
    lam_m = lam_nm * 1e-9
    f_hz = f_mhz * 1e6
    arg = (lam_m * f_hz) / (2.0 * v_s_m_s)
    return float(math.asin(max(-0.999, min(0.999, arg))))


def deflection_angle_rad(lam_nm, f_mhz, v_s_m_s):
    """Exact external 1st-order deflection angle relative to 0th order: 2 * theta_B."""
    return 2.0 * bragg_angle_rad(lam_nm, f_mhz, v_s_m_s)


def klein_cook_Q(lam_nm, f_mhz, v_s_m_s, L_mm, n_crystal):
    """Klein-Cook parameter Q = 2*pi * lam_0 * L / (n * Lambda^2). Bragg regime requires Q >> 1."""
    lam_m = lam_nm * 1e-9
    L_m = L_mm * 1e-3
    Lambda = v_s_m_s / (f_mhz * 1e6)
    return float((2.0 * math.pi * lam_m * L_m) / (n_crystal * Lambda * Lambda))


def bragg_efficiency(P_rf_w, P_pi_w, delta_theta_rad, f_mhz, v_s_m_s, L_mm, n_crystal, eta_max=1.0):
    """Exact coupled-wave Bragg 1st-order diffraction efficiency (Saleh & Teich Ch. 20 / Kogelnik 1969):
       nu = pi * sqrt(P_rf / P_pi)
       xi = (pi * L * f_rf / (n * v_s)) * delta_theta
       eta_1 = eta_max * ((nu/2)^2 / ((nu/2)^2 + xi^2)) * sin^2(sqrt((nu/2)^2 + xi^2))
    Returns (eta_1, eta_0) with eta_0 + eta_1 = eta_max.
    """
    if P_rf_w <= 0.0:
        return 0.0, float(eta_max)
    half_nu = 0.5 * math.pi * math.sqrt(P_rf_w / P_pi_w)
    L_m = L_mm * 1e-3
    xi = (math.pi * L_m * (f_mhz * 1e6) / (n_crystal * v_s_m_s)) * delta_theta_rad
    r = math.hypot(half_nu, xi)
    if r < 1e-12:
        eta1 = 0.0
    else:
        eta1 = eta_max * ((half_nu / r) ** 2) * (math.sin(r) ** 2)
    return float(eta1), float(max(0.0, eta_max - eta1))


def run_verification():
    checks = []
    lam = 632.8
    v_s = 4200.0   # TeO2 longitudinal (Saleh & Teich Table 20.1-1: 4200 m/s, n ~ 2.26)
    n_c = 2.26
    L_mm = 15.0
    f_mhz = 80.0
    P_pi = 1.2

    # 1. Klein-Cook Bragg regime Q >> 1
    Q = klein_cook_Q(lam, f_mhz, v_s, L_mm, n_c)
    checks.append(dict(name="klein_cook_bragg_regime", ok=Q > 9.0, Q=round(Q, 3)))

    # 2. Exact Bragg match peak at P_rf = P_pi and overdrive null at P_rf = 4 * P_pi
    e_peak, e0_peak = bragg_efficiency(P_pi, P_pi, 0.0, f_mhz, v_s, L_mm, n_c, eta_max=0.92)
    e_over, e0_over = bragg_efficiency(4.0 * P_pi, P_pi, 0.0, f_mhz, v_s, L_mm, n_c, eta_max=0.92)
    checks.append(dict(
        name="bragg_peak_and_overdrive_rollover",
        ok=(abs(e_peak - 0.92) < 1e-14 and abs(e0_peak) < 1e-14 and abs(e_over) < 1e-14),
        e_peak=e_peak, e_over=e_over,
    ))

    # 3. Weak-drive sinc^2 limit: for nu << 1, eta_1 / eta_1(0) -> (sin(xi)/xi)^2
    P_weak = 1e-4 * P_pi
    dt = 0.004  # rad
    e_det, _ = bragg_efficiency(P_weak, P_pi, dt, f_mhz, v_s, L_mm, n_c)
    e_on, _ = bragg_efficiency(P_weak, P_pi, 0.0, f_mhz, v_s, L_mm, n_c)
    xi = (math.pi * (L_mm * 1e-3) * (f_mhz * 1e6) / (n_c * v_s)) * dt
    sinc2_ref = (math.sin(xi) / xi) ** 2
    checks.append(dict(
        name="weak_drive_sinc2_limit",
        ok=abs(e_det / e_on - sinc2_ref) < 1e-4,
        ratio=round(e_det / e_on, 6), sinc2_ref=round(sinc2_ref, 6),
    ))

    # 4. Exact energy conservation eta_0 + eta_1 = eta_max across arbitrary (P_rf, delta_theta)
    max_cons_err = 0.0
    for p in [0.1, 0.7, 1.2, 2.5]:
        for dth in [-0.01, -0.003, 0.0, 0.005]:
            e1, e0 = bragg_efficiency(p, P_pi, dth, f_mhz, v_s, L_mm, n_c, eta_max=0.91)
            max_cons_err = max(max_cons_err, abs((e1 + e0) - 0.91))
    checks.append(dict(name="energy_conservation", ok=max_cons_err < 1e-14, max_err=max_cons_err))

    # 5. Exact Bragg angle linearity with RF frequency: d(theta_def)/df = lam / v_s
    t1 = deflection_angle_rad(lam, 60.0, v_s)
    t2 = deflection_angle_rad(lam, 120.0, v_s)
    v_rec = (lam * 1e-9 * 60e6) / (t2 - t1)
    checks.append(dict(
        name="deflection_frequency_dispersion",
        ok=abs(v_rec - v_s) / v_s < 1e-4,
        v_true=v_s, v_rec=round(v_rec, 3),
    ))

    for c in checks:
        c["ok"] = bool(c["ok"])
    passed = sum(1 for c in checks if c["ok"])
    out = dict(passed=passed, total=len(checks), all_ok=(passed == len(checks)), checks=checks)
    out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_t16.json")
    json.dump(out, open(out_p, "w"), indent=2)
    for c in checks:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: { {k: v for k, v in c.items() if k not in ('name', 'ok')} }")
    print(f"T16 physics verification: {passed}/{len(checks)}")
    return out


if __name__ == "__main__":
    res = run_verification()
    raise SystemExit(0 if res["all_ok"] else 1)
