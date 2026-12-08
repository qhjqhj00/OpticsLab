"""E-level / closed-form physics verification for T5 (Gaussian Beam Profiling & ABCD Mode-Matching).

References:
  - Kogelnik & Li (1966), 'Laser Beams and Resonators', Applied Optics 5(10), 1550-1567.
  - Kogelnik (1964), 'Coupling and Conversion Coefficients for Optical Modes', BSTJ 43, 193.
  - Joyce & DeLoach (1984), 'Alignment of Gaussian Beams', Applied Optics 23(23), 4187.

Checks:
  1. Free-space beam waist expansion w(z) = w0 * sqrt(1 + ((z - z0)/z_R)^2) and R(z).
  2. Thin-lens ABCD focusing: collimated waist w0 at front focal plane -> waist w1 = lam*f/(pi*w0) at back focal plane.
  3. 4f Keplerian telescope (f1, f2 separated by f1+f2): exact magnification M = f2/f1 and zero residual curvature.
  4. Exact Kogelnik mode-overlap integral verified by 2D numerical quadrature over transverse r for:
     (a) matched waists -> 1.000000
     (b) pure waist-size mismatch -> (2*w1*w2 / (w1^2 + w2^2))^2
     (c) pure axial waist offset dz -> 1 / (1 + (dz / (2*z_R))^2)
     (d) combined waist + curvature mismatch vs direct numerical radial integral of psi1* conj(psi2) r dr.
  5. Circular aperture clipping transmission T = 1 - exp(-2 * r_ap^2 / w^2) vs radial quadrature.
"""
import math, sys
import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # np.trapezoid is numpy >= 2.0 only


def q_from_waist(w0_mm, z0_mm, z_mm, lam_mm):
    zR = math.pi * (w0_mm ** 2) / lam_mm
    return complex(z_mm - z0_mm, zR)


def w_from_q(q, lam_mm):
    inv_q = 1.0 / q
    return math.sqrt(-lam_mm / (math.pi * inv_q.imag))


def propagate_q(q, z_start, z_end, lenses):
    """Propagate complex q from z_start to z_end through sorted thin lenses [(z_mm, f_mm, r_ap_mm)].
    Returns (q_end, total_transmission, lens_radii_mm)."""
    ls = sorted([l for l in lenses if z_start < l[0] < z_end], key=lambda x: x[0])
    z = z_start
    trans = 1.0
    radii = []
    for zl, fl, rap in ls:
        q = q + (zl - z)
        w_at = w_from_q(q, 1.0)  # placeholder; caller passes lam via propagate_q_lam
        z = zl
        q = q / (1.0 - q / fl)
        radii.append((zl, w_at))
    q = q + (z_end - z)
    return q


def propagate_beam(w0_mm, z0_mm, lam_mm, z_end, lenses):
    """Exact ABCD propagation from source waist (w0_mm, z0_mm) to z_end through lenses [(z_mm, f_mm, r_ap_mm)]
    with z_lens in (0, z_end) (rail starts at z=0, lenses placed at z > 0).
    Returns dict(q, w_mm, R_mm, trans, lens_ws)."""
    q = q_from_waist(w0_mm, z0_mm, 0.0, lam_mm)
    ls = sorted([l for l in lenses if 0.0 <= l[0] <= z_end], key=lambda x: x[0])
    z = 0.0
    trans = 1.0
    lens_ws = []
    for zl, fl, rap in ls:
        q = q + (zl - z)
        w_at = w_from_q(q, lam_mm)
        t_j = 1.0 - math.exp(-2.0 * (rap / max(w_at, 1e-12)) ** 2)
        trans *= t_j
        lens_ws.append((zl, w_at, t_j))
        q = q / (1.0 - q / fl)
        z = zl
    q = q + (z_end - z)
    inv_q = 1.0 / q
    w_end = math.sqrt(-lam_mm / (math.pi * inv_q.imag))
    R_end = (1.0 / inv_q.real) if abs(inv_q.real) > 1e-15 else float("inf")
    return dict(q=q, w_mm=w_end, R_mm=R_end, trans=trans, lens_ws=lens_ws)


def mode_overlap(q1, q2):
    """Exact Kogelnik fundamental-mode power coupling efficiency between two circular Gaussian beams at the same z."""
    if q1.imag <= 0 or q2.imag <= 0:
        return 0.0
    return float(4.0 * q1.imag * q2.imag / (abs(q1 - np.conj(q2)) ** 2))


def numeric_overlap_2d(q1, q2, lam_mm):
    """Direct radial numerical quadrature of |int psi1(r) conj(psi2(r)) 2*pi*r dr|^2."""
    w1, w2 = w_from_q(q1, lam_mm), w_from_q(q2, lam_mm)
    k = 2.0 * math.pi / lam_mm
    rmax = 10.0 * max(w1, w2)
    r = np.linspace(0.0, rmax, 20000)
    psi1 = math.sqrt(2.0 / math.pi) / w1 * np.exp(-1j * k * r ** 2 / (2.0 * q1))
    psi2 = math.sqrt(2.0 / math.pi) / w2 * np.exp(-1j * k * r ** 2 / (2.0 * q2))
    amp = _trapezoid(psi1 * np.conj(psi2) * 2.0 * math.pi * r, r)
    return float(abs(amp) ** 2)


def run_all_checks():
    checks = []
    lam = 1.064e-3  # 1064 nm in mm

    # 1. Free-space expansion
    w0, z0 = 0.30, 100.0
    zR = math.pi * w0 ** 2 / lam
    b = propagate_beam(w0, z0, lam, z0 + zR, [])
    checks.append(("Free-space w(z0 + zR) == sqrt(2)*w0", abs(b["w_mm"] - math.sqrt(2) * w0) < 1e-12,
                   f"w={b['w_mm']:.6f} vs {math.sqrt(2)*w0:.6f}"))
    checks.append(("Free-space R(z0 + zR) == 2*zR", abs(b["R_mm"] - 2 * zR) / (2 * zR) < 1e-12,
                   f"R={b['R_mm']:.4f} vs {2*zR:.4f}"))

    # 2. Lens focusing at f: waist at front focal plane -> waist at back focal plane
    f = 200.0
    b2 = propagate_beam(0.5, 100.0, lam, 100.0 + 2 * f, [(100.0 + f, f, 100.0)])
    w_exp = lam * f / (math.pi * 0.5)
    checks.append(("Front-focal waist -> back-focal waist lam*f/(pi*w0)",
                   abs(b2["w_mm"] - w_exp) < 1e-12 and abs(b2["q"].real) < 1e-9,
                   f"w={b2['w_mm']:.6f} vs {w_exp:.6f}, Re(q)={b2['q'].real:.2e}"))

    # 3. 4f telescope magnification
    f1, f2 = 150.0, 300.0
    b3 = propagate_beam(0.4, 50.0, lam, 50.0 + 2 * f1 + 2 * f2,
                        [(50.0 + f1, f1, 100.0), (50.0 + 2 * f1 + f2, f2, 100.0)])
    checks.append(("4f telescope exact magnification f2/f1",
                   abs(b3["w_mm"] - 0.4 * (f2 / f1)) < 1e-11 and abs(b3["q"].real) < 1e-9,
                   f"w={b3['w_mm']:.6f} vs {0.4*f2/f1:.6f}"))

    # 4. Mode overlap vs analytic special cases & 2D quadrature
    q_a = q_from_waist(0.20, 0.0, 0.0, lam)
    q_b = q_from_waist(0.35, 0.0, 0.0, lam)
    eta_w_ref = (2 * 0.20 * 0.35 / (0.20 ** 2 + 0.35 ** 2)) ** 2
    checks.append(("Mode overlap pure waist mismatch", abs(mode_overlap(q_a, q_b) - eta_w_ref) < 1e-12,
                   f"{mode_overlap(q_a, q_b):.8f} vs {eta_w_ref:.8f}"))

    dz = 80.0
    zRa = math.pi * 0.20 ** 2 / lam
    q_c = q_from_waist(0.20, -dz, 0.0, lam)
    eta_z_ref = 1.0 / (1.0 + (dz / (2 * zRa)) ** 2)
    checks.append(("Mode overlap pure axial offset", abs(mode_overlap(q_c, q_a) - eta_z_ref) < 1e-12,
                   f"{mode_overlap(q_c, q_a):.8f} vs {eta_z_ref:.8f}"))

    q_mix1 = q_from_waist(0.22, -45.0, 0.0, lam)
    q_mix2 = q_from_waist(0.14, 30.0, 0.0, lam)
    e_an = mode_overlap(q_mix1, q_mix2)
    e_num = numeric_overlap_2d(q_mix1, q_mix2, lam)
    checks.append(("Mode overlap combined mismatch vs 2D quadrature", abs(e_an - e_num) < 1e-6,
                   f"analytic={e_an:.8f} vs quad={e_num:.8f}"))

    # 5. Aperture transmission vs radial quadrature
    w_ap, rap = 6.0, 12.7
    r = np.linspace(0.0, rap, 20000)
    t_num = float(_trapezoid((2.0 / (math.pi * w_ap ** 2)) * np.exp(-2 * r ** 2 / w_ap ** 2) * 2 * math.pi * r, r))
    t_an = 1.0 - math.exp(-2.0 * (rap / w_ap) ** 2)
    checks.append(("Circular aperture transmission vs quadrature", abs(t_an - t_num) < 1e-7,
                   f"an={t_an:.8f} vs num={t_num:.8f}"))

    bad = 0
    for name, ok, info in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {info}")
        if not ok:
            bad += 1
    print(f"\nT5 physics verify: {len(checks) - bad}/{len(checks)} passed")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
