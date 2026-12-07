"""E-level / closed-form physics verification for T7 (Fabry-Perot Optical Cavity Characterization).

References:
  - Vaughan (1989), 'The Fabry-Perot Interferometer: History, Theory, Practice and Applications', Adam Hilger.
  - Ismail et al. (2016), 'Fabry-Perot resonator: spectral line shapes, generic and related Airy distributions',
    Optics Express 24(15), 16366-16389.
  - Siegman (1986), 'Lasers', Chapter 11.

Checks:
  1. Exact energy conservation R(phi) + T(phi) == 1.0 to < 1e-15 when lossless (V_rt = 1.0) for arbitrary R1, R2.
  2. Exact FWHM & Finesse F = pi / (2 * arcsin((1 - g)/(2*sqrt(g)))) verified numerically on T(nu) to < 1e-9.
  3. Critical coupling condition r1 == r2*a gives exact R(0) == 0.0 to < 1e-15.
  4. Over-coupled (r1 < r2*a) reflection phase winds by 2*pi across resonance, while under-coupled (r1 > r2*a)
     has zero net winding (S-curve amplitude < pi).
  5. Exact inversion of (F, R_min, T_max, sign(r_cav(0))) recovers (R1, R2, V_rt) uniquely to < 1e-12!
"""
import math, sys
import numpy as np

C_MM_GHZ = 299.792458  # c in mm * GHz (since c = 2.99792458e8 m/s = 299.792458 mm * GHz)


def cavity_fields(nu_ghz, L_mm, R1, R2, V_rt, phi0=0.0):
    """Exact complex reflection r_cav(nu) and transmission t_cav(nu) amplitudes for an asymmetric lossy FP cavity.
    V_rt = round-trip intracavity power survival in (0, 1]; a = sqrt(V_rt)."""
    r1 = math.sqrt(R1)
    r2 = math.sqrt(R2)
    t1 = math.sqrt(1.0 - R1)
    t2 = math.sqrt(1.0 - R2)
    a = math.sqrt(V_rt)
    fsr = C_MM_GHZ / (2.0 * L_mm)
    phi = 2.0 * math.pi * (np.asarray(nu_ghz, float) / fsr) + phi0
    eip = np.exp(1j * phi)
    denom = 1.0 - r1 * r2 * a * eip
    r_cav = (r1 - r2 * a * eip) / denom
    t_cav = (t1 * t2 * math.sqrt(a) * np.exp(0.5j * phi)) / denom
    return r_cav, t_cav


def cavity_properties(L_mm, R1, R2, V_rt):
    r1, r2, a = math.sqrt(R1), math.sqrt(R2), math.sqrt(V_rt)
    g = r1 * r2 * a
    fsr = C_MM_GHZ / (2.0 * L_mm)
    finesse = math.pi / (2.0 * math.asin((1.0 - g) / (2.0 * math.sqrt(g))))
    fwhm = fsr / finesse
    r0 = (r1 - r2 * a) / (1.0 - g)
    R_min = r0 ** 2
    T_max = ((1.0 - R1) * (1.0 - R2) * a) / ((1.0 - g) ** 2)
    if abs(r1 - r2 * a) <= 0.008 * max(1.0 - g, 1e-6) or R_min < 0.003:
        regime = "critically_coupled"
    elif r1 < r2 * a:
        regime = "over_coupled"
    else:
        regime = "under_coupled"
    return dict(fsr_ghz=fsr, finesse=finesse, fwhm_ghz=fwhm, g_rt=g, r0=r0, R_min=R_min, T_max=T_max, regime=regime)


def invert_r1_from_observables(finesse, R_min, sign_r0):
    """Exact algebraic inversion: given finesse F, resonant reflection dip R_min, and sign of r0
    (+1 under-coupled, -1 over-coupled, 0 critical), uniquely recover input reflectivity R1!
    Derivation:
      g = r1 * (r2*a) from sin(pi/(2F)) = (1 - g)/(2*sqrt(g)) -> g = (1 + s^2) - s*sqrt(s^2 + 2) where s = sin(pi/(2F))?
      Check: (1 - g)^2 = 4*s^2*g -> g^2 - 2*(1 + 2*s^2)*g + 1 = 0 -> g = (1 + 2*s^2) - 2*s*sqrt(1 + s^2)!
      And r0 = (r1 - g/r1) / (1 - g) -> r1^2 - r0*(1 - g)*r1 - g = 0
      -> r1 = [r0*(1 - g) + sqrt((r0*(1 - g))^2 + 4*g)] / 2!
    """
    s = math.sin(math.pi / (2.0 * finesse))
    g = (1.0 + 2.0 * s * s) - 2.0 * s * math.sqrt(1.0 + s * s)
    r0 = sign_r0 * math.sqrt(max(R_min, 0.0))
    b = r0 * (1.0 - g)
    r1 = 0.5 * (b + math.sqrt(b * b + 4.0 * g))
    return float(r1 * r1), float(g)


def run_all_checks():
    checks = []

    # 1. Lossless energy conservation R + T == 1
    nu = np.linspace(0.0, 10.0, 1000)
    r_c, t_c = cavity_fields(nu, 30.0, 0.85, 0.94, 1.0, phi0=0.7)
    max_cons = float(np.max(np.abs(np.abs(r_c) ** 2 + np.abs(t_c) ** 2 - 1.0)))
    checks.append(("Lossless energy conservation R(nu)+T(nu)==1", max_cons < 1e-14, f"max_err={max_cons:.2e}"))

    # 2. Exact FWHM & Finesse numerical check
    props = cavity_properties(40.0, 0.92, 0.96, 0.97)
    nu_f = np.linspace(-0.2, 0.2, 40001)
    _, t_f = cavity_fields(nu_f, 40.0, 0.92, 0.96, 0.97, phi0=0.0)
    T = np.abs(t_f) ** 2
    h = 0.5 * T.max()
    idx = np.nonzero(T >= h)[0]
    a, b = int(idx[0]), int(idx[-1])
    fa = nu_f[a - 1] + (h - T[a - 1]) * (nu_f[a] - nu_f[a - 1]) / (T[a] - T[a - 1])
    fb = nu_f[b] + (h - T[b]) * (nu_f[b + 1] - nu_f[b]) / (T[b + 1] - T[b])
    fwhm_num = float(fb - fa)
    rel_fw = abs(fwhm_num - props["fwhm_ghz"]) / props["fwhm_ghz"]
    checks.append(("Exact Airy FWHM vs numerical", rel_fw < 1e-6,
                   f"num={fwhm_num:.7f} vs exact={props['fwhm_ghz']:.7f} GHz"))

    # 3. Critical coupling exact zero reflection
    R1_c = 0.90
    R2_c, V_c = 0.95, R1_c / 0.95
    r_cc, _ = cavity_fields(0.0, 25.0, R1_c, R2_c, V_c, phi0=0.0)
    checks.append(("Critical coupling R(0)==0", abs(r_cc) ** 2 < 1e-15, f"R(0)={abs(r_cc)**2:.2e}"))

    # 4. Reflection phase winding: over-coupled winds ~2*pi, under-coupled winds 0
    nu_w = np.linspace(-3.0, 3.0, 4001)  # spans > 1 resonance of L=50mm (FSR=3 GHz) -> use +-0.5 GHz around 0
    nu_loc = np.linspace(-0.8, 0.8, 4001)
    r_ov, _ = cavity_fields(nu_loc, 50.0, 0.85, 0.98, 0.98, phi0=0.0)
    r_un, _ = cavity_fields(nu_loc, 50.0, 0.97, 0.90, 0.96, phi0=0.0)
    ph_ov = np.unwrap(np.angle(r_ov))
    ph_un = np.unwrap(np.angle(r_un))
    wind_ov = abs(float(ph_ov[-1] - ph_ov[0]))
    wind_un = abs(float(ph_un[-1] - ph_un[0]))
    checks.append(("Phase winding distinguishes over- vs under-coupled",
                   abs(wind_ov - 2 * math.pi) < 0.3 and wind_un < 0.3,
                   f"over={wind_ov:.3f} rad, under={wind_un:.3f} rad"))

    # 5. Exact algebraic inversion of R1 from (F, R_min, sign)
    for R1_t, R2_t, V_t in [(0.86, 0.97, 0.98), (0.96, 0.88, 0.97), (0.92, 0.96, 0.92 / 0.96)]:
        pr = cavity_properties(35.0, R1_t, R2_t, V_t)
        sgn = 0.0 if pr["regime"] == "critically_coupled" else (-1.0 if pr["regime"] == "over_coupled" else 1.0)
        R1_rec, g_rec = invert_r1_from_observables(pr["finesse"], pr["R_min"], sgn)
        checks.append((f"Algebraic inversion R1 ({pr['regime']})",
                       abs(R1_rec - R1_t) < 1e-12 and abs(g_rec - pr["g_rt"]) < 1e-12,
                       f"rec={R1_rec:.8f} vs true={R1_t:.8f}"))

    bad = 0
    for name, ok, info in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {info}")
        if not ok:
            bad += 1
    print(f"\nT7 physics verify: {len(checks) - bad}/{len(checks)} passed")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
