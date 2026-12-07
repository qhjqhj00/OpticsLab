"""Physics core and quantitative E-level verification for T13: Single-Mode Fiber Coupling & 5-DOF Alignment.

References:
  - Kogelnik, H. (1964), "Coupling and conversion coefficients for optical modes", Proc. Symp. Quasi-Optics, 333-347.
  - Joyce, W. B. & DeLoach, B. C. (1984), "Alignment of Gaussian beams", Applied Optics 23(23), 4187-4196.
  - Marcuse, D. (1977), "Loss analysis of single-mode fiber splices", Bell Syst. Tech. J. 56(5), 703-718.
"""
import cmath, json, math, os
import numpy as np

# Standard Thorlabs-like aspheric coupling lens inventory (focal lengths in mm)
LENS_INVENTORY_MM = [4.51, 6.24, 8.00, 11.00, 15.29, 18.40]


def gaussian_focus(w_col_mm, f_mm, lam_nm):
    """Focus a collimated Gaussian beam (1/e^2 radius w_col_mm) with a thin lens of focal length f_mm.
    Returns (w0_um, zR_um) at the back focal plane.
    """
    lam_mm = lam_nm * 1e-6
    w0_mm = (lam_mm * f_mm) / (math.pi * w_col_mm)
    w0_um = w0_mm * 1e3
    lam_um = lam_nm * 1e-3
    zR_um = (math.pi * w0_um * w0_um) / lam_um
    return float(w0_um), float(zR_um)


def overlap_1d(w0_um, dz_um, dx_um, dtheta_rad, wf_um, lam_nm):
    """Exact 1D Gaussian-to-Gaussian complex mode power coupling efficiency eta_1d in [0, 1].
    Incoming beam: waist radius w0_um at z=0, evaluated at fiber facet z = dz_um,
    with lateral offset dx_um and angular tilt dtheta_rad relative to a flat-wavefront
    fiber mode of waist radius wf_um.
    """
    lam_um = lam_nm * 1e-3
    k = 2.0 * math.pi / lam_um  # rad / um
    zR = math.pi * w0_um * w0_um / lam_um
    q = complex(dz_um, zR)
    w = w0_um * math.sqrt(1.0 + (dz_um / zR) ** 2)

    # Field exponents: E_in(u) ~ exp(-alpha_in (u - dx)^2 + i k dtheta u), E_f(u) ~ exp(-alpha_f u^2)
    # where alpha_in = i * k / (2 * q) = 1/w^2 + i k / (2 R)
    alpha_in = 1j * k / (2.0 * q)
    alpha_f = 1.0 / (wf_um * wf_um)
    A = alpha_in + alpha_f
    B = 2.0 * alpha_in * dx_um + 1j * k * dtheta_rad
    C = -alpha_in * (dx_um * dx_um)

    # Integral I = (4/(pi^2 w^2 wf^2))^(1/4) * sqrt(pi / A) * exp(C + B^2/(4A))
    exponent = 2.0 * (C + (B * B) / (4.0 * A)).real
    eta = (2.0 / (w * wf_um * abs(A))) * math.exp(max(-700.0, min(0.0, exponent)))
    return float(max(0.0, min(1.0, eta)))


def coupling_efficiency_2d(w0x_um, w0y_um, dzx_um, dzy_um, dx_um, dy_um, dtx_rad, dty_rad, wf_um, lam_nm):
    """Exact 2D power coupling efficiency eta = eta_x * eta_y."""
    ex = overlap_1d(w0x_um, dzx_um, dx_um, dtx_rad, wf_um, lam_nm)
    ey = overlap_1d(w0y_um, dzy_um, dy_um, dty_rad, wf_um, lam_nm)
    return float(ex * ey)


def beam_radius_at_z(w0_um, dz_um, lam_nm):
    lam_um = lam_nm * 1e-3
    zR = math.pi * w0_um * w0_um / lam_um
    return float(w0_um * math.sqrt(1.0 + (dz_um / zR) ** 2))


def run_verification():
    checks = []
    lam = 1550.0
    wf = 5.2  # SMF-28 mode field radius (MFD = 10.4 um)
    zR = math.pi * wf * wf / (lam * 1e-3)

    # 1. Exact unity at perfect match
    eta1 = coupling_efficiency_2d(wf, wf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, wf, lam)
    checks.append(dict(name="perfect_match_unity", ok=abs(eta1 - 1.0) < 1e-14, eta=eta1))

    # 2. Kogelnik pure waist mismatch: (2 w0 wf / (w0^2 + wf^2))^2
    w0 = 3.4
    eta_w = coupling_efficiency_2d(w0, w0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, wf, lam)
    eta_w_ref = (2.0 * w0 * wf / (w0 * w0 + wf * wf)) ** 2
    checks.append(dict(name="kogelnik_waist_mismatch", ok=abs(eta_w - eta_w_ref) < 1e-14,
                       err=abs(eta_w - eta_w_ref)))

    # 3. Marcuse pure lateral offset: exp(-(dx^2 + dy^2)/wf^2)
    dx, dy = 2.3, -1.7
    eta_lat = coupling_efficiency_2d(wf, wf, 0.0, 0.0, dx, dy, 0.0, 0.0, wf, lam)
    eta_lat_ref = math.exp(-(dx * dx + dy * dy) / (wf * wf))
    checks.append(dict(name="marcuse_lateral_offset", ok=abs(eta_lat - eta_lat_ref) < 1e-14,
                       err=abs(eta_lat - eta_lat_ref)))

    # 4. Marcuse pure angular tilt: exp(-(pi wf theta / lam)^2)
    tx, ty = 0.045, -0.030
    eta_ang = coupling_efficiency_2d(wf, wf, 0.0, 0.0, 0.0, 0.0, tx, ty, wf, lam)
    eta_ang_ref = math.exp(-((math.pi * wf / (lam * 1e-3)) ** 2) * (tx * tx + ty * ty))
    checks.append(dict(name="marcuse_angular_tilt", ok=abs(eta_ang - eta_ang_ref) < 1e-14,
                       err=abs(eta_ang - eta_ang_ref)))

    # 5. Joyce & DeLoach pure longitudinal defocus: 1 / (1 + (dz / (2 zR))^2)
    dz = 85.0
    eta_z = coupling_efficiency_2d(wf, wf, dz, dz, 0.0, 0.0, 0.0, 0.0, wf, lam)
    eta_z_ref = 1.0 / (1.0 + (dz / (2.0 * zR)) ** 2)
    checks.append(dict(name="joyce_deloach_defocus", ok=abs(eta_z - eta_z_ref) < 1e-14,
                       err=abs(eta_z - eta_z_ref)))

    # 6. Direct 1D numerical quadrature check with simultaneous waist mismatch + defocus + lateral + tilt!
    w0_t, dz_t, dx_t, dt_t = 4.1, 63.0, 2.7, 0.038
    lam_um = lam * 1e-3
    k = 2.0 * math.pi / lam_um
    zR_t = math.pi * w0_t * w0_t / lam_um
    q_t = complex(dz_t, zR_t)
    w_t = w0_t * math.sqrt(1.0 + (dz_t / zR_t) ** 2)
    u = np.linspace(-80.0, 80.0, 8001)
    du = u[1] - u[0]
    E1 = (2.0 / (math.pi * w_t * w_t)) ** 0.25 * np.exp(-1j * k / (2.0 * q_t) * (u - dx_t) ** 2 + 1j * k * dt_t * u)
    E2 = (2.0 / (math.pi * wf * wf)) ** 0.25 * np.exp(-(u * u) / (wf * wf))
    ov_num = abs(np.sum(E1 * np.conj(E2)) * du) ** 2
    ov_ana = overlap_1d(w0_t, dz_t, dx_t, dt_t, wf, lam)
    checks.append(dict(name="coupled_quadrature_agreement", ok=abs(ov_num - ov_ana) < 1e-11,
                       num=round(float(ov_num), 10), ana=round(ov_ana, 10), err=abs(float(ov_num) - ov_ana)))

    for c in checks:
        c["ok"] = bool(c["ok"])
    passed = sum(1 for c in checks if c["ok"])
    out = dict(passed=passed, total=len(checks), all_ok=(passed == len(checks)), checks=checks)
    out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_t13.json")
    json.dump(out, open(out_p, "w"), indent=2)
    for c in checks:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: { {k: v for k, v in c.items() if k not in ('name', 'ok')} }")
    print(f"T13 physics verification: {passed}/{len(checks)}")
    return out


if __name__ == "__main__":
    res = run_verification()
    raise SystemExit(0 if res["all_ok"] else 1)
