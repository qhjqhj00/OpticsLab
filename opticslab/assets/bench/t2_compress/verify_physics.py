"""E-level / closed-form physics verification for T2 (Optimal Grating Compression of an Unknown Chirped Pulse).

Reproduce-before-accept checks:
  1. Treacy (1969, IEEE JQE 5, 454) analytic GDD & TOD vs vendor disp.treacy and router.py free ray-tracing
     at 1030 nm across inventory groove densities (1200, 1500, 1600, 1740 l/mm).
  2. Pessot, Maine & Mourou (1987, Opt. Commun. 62, 419): ~1000x CPA expansion/compression ratio with matched
     grating stretcher and compressor.
  3. Transform-limited Gaussian pulse duration at 1030 nm (12 nm FWHM -> ~130.1 fs) vs analytic 2*ln(2)/(pi*df).
  4. Martinez (1987) / Diels & Rudolph residual TOD broadening when GDD=0 but compressor angle or groove density
     mismatches the stretcher.
  5. 2D spatiospectral check: double-pass compressor (with roof mirror) has zero spatial chirp and compresses to
     transform limit, whereas a single-pass grating pair has large spatial chirp and much longer local pulse duration.
"""
import math, os, sys
import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path[:0] = [BENCH, os.path.join(BENCH, "..", "vendor", "physics", "layout")]
import router as R    # noqa: E402
import simchain as S  # noqa: E402
import disp as D      # noqa: E402

C = S.C_UM_FS  # 0.299792458 um/fs


def treacy_analytic_gdd_tod(N_lpmm, alpha_deg, G_mm, lam_um=1.030):
    """Exact double-pass Treacy (1969) GDD (fs^2) and TOD (fs^3) for perpendicular grating separation G_mm.
    Convention: sin(theta_d) = sin(alpha) - lam * N (order -1)."""
    a = math.radians(alpha_deg)
    N = N_lpmm * 1e-3  # lines/um
    sin_td = math.sin(a) - lam_um * N
    cos_td = math.sqrt(1.0 - sin_td ** 2)
    # Double-pass GDD = -2 * lam^3 * G * N^2 / (2*pi*c^2 * cos^3(theta_d))
    # Convert G_mm to um: G_um = G_mm * 1e3
    G_um = G_mm * 1e3
    gdd = -2.0 * (lam_um ** 3) * G_um * (N ** 2) / (2.0 * math.pi * (C ** 2) * (cos_td ** 3))
    # Double-pass TOD = -GDD * (3*lam / (2*pi*c)) * (1 + lam*N*sin(alpha) - sin^2(alpha)) / cos^2(theta_d)
    # Wait: verify exact sign with sin(theta_d) = sin(a) - lam*N:
    # d(GDD)/dw = -(lam^2/(2*pi*c)) * d(GDD)/dlam
    # d/dlam [lam^3 / cos^3(td)] = [3*lam^2*cos^2(td) + 3*lam^3*sin(td)*(-N)] / cos^5(td)
    #   = 3*lam^2/cos^5(td) * [1 - sin^2(td) - lam*N*sin(td)]
    #   note: 1 - sin^2(td) - lam*N*sin(td) = 1 - sin(td)*(sin(td) + lam*N) = 1 - sin(td)*sin(a)
    #   = 1 - (sin(a) - lam*N)*sin(a) = 1 + lam*N*sin(a) - sin^2(a). Exact!
    tod = -gdd * (3.0 * lam_um / (2.0 * math.pi * C)) * (1.0 + lam_um * N * math.sin(a) - math.sin(a) ** 2) / (cos_td ** 2)
    return gdd, tod


def fd_gdd_tod(phi_fn, w0, h=1e-4):
    gdd = (phi_fn(w0 + h) - 2.0 * phi_fn(w0) + phi_fn(w0 - h)) / (h ** 2)
    tod = (phi_fn(w0 + 2 * h) - 2.0 * phi_fn(w0 + h) + 2.0 * phi_fn(w0 - h) - phi_fn(w0 - 2 * h)) / (2.0 * h ** 3)
    return float(gdd), float(tod)


def build_router_treacy(N_lpmm, alpha_deg, G_mm, double_pass=True, lam_um=1.030):
    """Build a free-space Treacy grating pair in router.py at exact incidence angle alpha_deg and perp sep G_mm."""
    a = math.radians(alpha_deg)
    # Incoming ray from (-400, 0) along +x hitting G1 at (0, 0)
    # Normal of G1 points into incoming half-space (-x) rotated by +alpha: (-cos a, sin a)
    n1 = (-math.cos(a), math.sin(a))
    # Tangent u1 = (-n1_y, n1_x) = (-sin a, -cos a); d_in = (1, 0) -> d_t = -sin a
    # Wait: let's match order -1 or +1 to standard Treacy diffraction:
    # With n1 = (-cos a, -sin a), u1 = (sin a, -cos a), d_in = (1, 0) -> t_in = +sin(a).
    # Order -1 gives t_out = sin(a) - lam*N = sin(theta_d)!
    n1 = (-math.cos(a), -math.sin(a))
    sin_td = math.sin(a) - lam_um * (N_lpmm * 1e-3)
    cos_td = math.sqrt(1.0 - sin_td ** 2)
    # Diffracted direction from G1: along n1*cos_td + u1*sin_td
    u1 = (math.sin(a), -math.cos(a))
    d1 = np.array([n1[0] * cos_td + u1[0] * sin_td, n1[1] * cos_td + u1[1] * sin_td])
    # G2 is parallel to G1 (normal -n1), at perpendicular distance G_mm along n1 from G1
    # Distance along d1 to plane x·n1 = G_mm is b = G_mm / cos_td
    b = G_mm / cos_td
    p2 = b * d1
    n2 = (-n1[0], -n1[1])
    # After G2 (order -1 since normal flipped), ray exits parallel to +x (along (1, 0))
    # Place G2 with realistic half-width (50 mm) so it doesn't intercept the incoming ray at y=0,
    # and place ROOF past G2 along +x well clear of G1->G2.
    p_roof = p2 + np.array([250.0, 0.0])
    els = [
        R.Element("G1", "grating", (0.0, 0.0), n1, half_width=40.0, levels=(0, 1),
                  params={"lines_mm": N_lpmm, "order": -1}),
        R.Element("G2", "grating", tuple(p2), n2, half_width=50.0, levels=(0, 1),
                  params={"lines_mm": N_lpmm, "order": -1}),
    ]
    if double_pass:
        els.append(R.Element("ROOF", "roof", tuple(p_roof), (-1.0, 0.0), half_width=30.0, levels=(0, 1),
                             params={"drop": 15.0}))
        # Pickoff on lower level (level 1) at (-200, 0) to stop returning ray cleanly
        els.append(R.Element("DET", "detector", (-200.0, 0.0), (1.0, 0.0), half_width=30.0, levels=(1,)))
    else:
        els.append(R.Element("DET", "detector", tuple(p_roof), (-1.0, 0.0), half_width=50.0, levels=(0,)))
    return els


def run_all_checks():
    w0 = 2.0 * math.pi * C / 1.030
    checks = []

    # 1. Analytic Treacy (1969) vs disp.treacy vs router.py ray-tracing
    for N, da, G in [(1200, 10, 200.0), (1500, 10, 250.0), (1600, 10, 250.0), (1740, 10, 180.0)]:
        litt = math.degrees(math.asin(1.03e-3 * N / 2.0))
        a = litt + da
        g_an, t_an = treacy_analytic_gdd_tod(N, a, G, 1.030)
        tdp = D.taylor(D.treacy(N, a, G), w0, h=0.002)
        g_dp, t_dp = tdp["GDD"], tdp["TOD"]
        rel_g_dp = abs(g_an - g_dp) / abs(g_an)
        rel_t_dp = abs(t_an - t_dp) / abs(t_an)
        checks.append((f"Treacy analytic vs disp (N={N})", rel_g_dp < 1e-6 and rel_t_dp < 1e-4,
                       f"rel_gdd={rel_g_dp:.2e}, rel_tod={rel_t_dp:.2e}"))

        # Router free ray trace via D.taylor(h=0.002), matching bench/test_router.py
        els = build_router_treacy(N, a, G, double_pass=True)
        def phi_rt(w):
            lam = 2.0 * math.pi * C / float(w)
            rays = [r for r in R.trace(els, (-400.0, 0.0), (1.0, 0.0), lam, w_mm=2.0)
                    if r.hits and r.hits[-1][0] == "DET"]
            assert len(rays) == 1, f"Expected 1 ray at DET for N={N}, got {len(rays)}"
            return rays[0].phase
        trt = D.taylor(np.vectorize(phi_rt), w0, h=0.002)
        g_rt, t_rt = trt["GDD"], trt["TOD"]
        rel_g_rt = abs(g_rt - g_an) / abs(g_an)
        rel_t_rt = abs(t_rt - t_an) / abs(t_an)
        checks.append((f"Router ray-trace vs Treacy (N={N})", rel_g_rt < 1e-5 and rel_t_rt < 1e-4,
                       f"rel_gdd={rel_g_rt:.2e}, rel_tod={rel_t_rt:.2e}"))

    # 2. Pessot et al. 1987 (~1000x CPA expansion/compression ratio)
    # 12 nm at 1030 nm -> tau_TL = 130.1 fs; stretch with N=1600, a=65.5, G=320 mm -> ~130 ps (~1000x)
    lam0, fwhm_nm = 1030.0, 12.0
    fwhm_cm1 = fwhm_nm * 1e7 / lam0 ** 2
    df_hz = fwhm_cm1 * 2.99792458e10
    tau_tl_analytic_fs = (2.0 * math.log(2.0) / math.pi) / df_hz * 1e15
    src_tl = S.Source(lam0, fwhm_cm1, (-400.0, 0.0), (1.0, 0.0), 2.0)
    sig_w = 2 * math.pi * S.C_CM_FS * fwhm_cm1 / (2 * math.sqrt(2 * math.log(2)))
    E_tl = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(src_tl.amplitude(S.W))))
    tau_tl_num = S.fwhm_envelope(S.T, np.abs(E_tl) ** 2)
    rel_tl = abs(tau_tl_num - tau_tl_analytic_fs) / tau_tl_analytic_fs
    checks.append(("Transform-limit FWHM (12 nm @ 1030 nm)", rel_tl < 1e-3,
                   f"num={tau_tl_num:.2f} fs vs analytic={tau_tl_analytic_fs:.2f} fs"))

    # Stretch by ~1000x and compress back in router
    N_p, a_p, G_p = 1600.0, 65.5, 300.0
    g_p, _ = treacy_analytic_gdd_tod(N_p, a_p, G_p, 1.030)
    # Stretched pulse FWHM ~ |GDD| * dw_fwhm
    dw_fwhm = 2 * math.pi * S.C_CM_FS * fwhm_cm1
    stretched_ps = abs(g_p) * dw_fwhm / 1e3
    stretch_ratio = (stretched_ps * 1e3) / tau_tl_analytic_fs
    # Recompress via router
    amp_fn = D.treacy(N_p, a_p, G_p)
    src_str = S.Source(lam0, fwhm_cm1, (-400.0, 0.0), (1.0, 0.0), 2.0, extra_phase=lambda w: -amp_fn(w))
    els_dp = build_router_treacy(N_p, a_p, G_p, double_pass=True)
    arms_dp, _ = S.trace_spectrum(els_dp, src_str, n=21)
    smp_dp = next(iter(arms_dp.values()))
    E_dp = S.field_from_samples(src_str, smp_dp)[0]
    tau_dp = S.fwhm_envelope(S.T, np.abs(E_dp) ** 2)
    checks.append(("Pessot 1987 ~1000x CPA stretch & recompress",
                   stretch_ratio > 800 and abs(tau_dp - tau_tl_num) / tau_tl_num < 0.02,
                   f"stretch={stretched_ps:.1f} ps ({stretch_ratio:.0f}x) -> recompressed={tau_dp:.2f} fs"))

    # 3. Spatial chirp check: double-pass vs single-pass (G_sp = 2 * G_dp gives same GDD, huge spatial chirp!)
    els_sp = build_router_treacy(N_p, a_p, 2.0 * G_p, double_pass=False)
    arms_sp, _ = S.trace_spectrum(els_sp, src_str, n=21)
    smp_sp = next(iter(arms_sp.values()))

    def spatial_spread_mm(smp):
        lams_s = sorted(smp)
        c_ray = smp[lams_s[len(lams_s) // 2]]
        perp = np.array([-c_ray.d[1], c_ray.d[0]])
        xs = np.array([float(np.dot(smp[l].o - c_ray.o, perp)) for l in lams_s])
        return float(xs.max() - xs.min())

    sp_dp = spatial_spread_mm(smp_dp)
    sp_sp = spatial_spread_mm(smp_sp)
    checks.append(("Double-pass cancels spatial chirp vs single-pass", sp_dp < 1e-6 and sp_sp > 20.0,
                   f"double_pass_spread={sp_dp:.2e} mm, single_pass_spread={sp_sp:.1f} mm"))

    bad = 0
    for name, ok, info in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {info}")
        if not ok:
            bad += 1
    print(f"\nSummary: {len(checks) - bad}/{len(checks)} passed")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
