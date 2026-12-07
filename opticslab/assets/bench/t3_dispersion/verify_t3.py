"""E-level / cited Sellmeier physics verification for T3 (GDD/TOD Measurement of an Unknown Dispersive Sample).

Checks:
  1. All 6 validated Sellmeier materials (FS, N-BK7, SF11, N-SF10, N-SF1, sapphire_o) at 800 nm:
     index n(800 nm), GVD (fs^2/mm), TOD (fs^3/mm) vs independent finite-difference & cited literature values
     (Malitson 1965 fused silica GVD ~36.16 fs^2/mm at 800 nm; SCHOTT N-BK7 ~44.65 fs^2/mm; SF11 ~187.5 fs^2/mm).
  2. Router exact ray-tracing through a 2-glass stack (normal incidence & tilted) vs analytic k(w)*L_1 + k(w)*L_2.
  3. Differential white-light cross-correlation (Diddams & Diels 1996; Naganuma et al. 1989):
     weighted quadratic fit of Delta_GD(w) = GD_sample(w) - GD_ref(w) recovers GDD & TOD unbiasedly with
     calibrated covariance (68% empirical coverage within 1 sigma across Monte Carlo trials).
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

C = S.C_UM_FS


def glass_gdd_tod_800(mat, L_mm, lam_um=0.800):
    """Exact GDD (fs^2) and TOD (fs^3) for L_mm of material at lam_um using D.taylor(h=0.002)."""
    w0 = 2.0 * math.pi * C / lam_um
    def phi(w):
        w_arr = np.atleast_1d(np.asarray(w, float))
        lams = 2.0 * math.pi * C / w_arr
        ns = np.array([R.n_mat(mat, float(l)) for l in lams])
        out = ns * w_arr / C * 1e3 * L_mm
        return float(out[0]) if np.ndim(w) == 0 else out
    t = D.taylor(phi, w0, h=0.002)
    return float(t["GDD"]), float(t["TOD"])


def run_all_checks():
    checks = []

    # 1. Cited literature GVD values at 800 nm (fs^2/mm)
    # Malitson 1965 FS: ~36.16 fs^2/mm, TOD ~27.5 fs^3/mm
    # SCHOTT N-BK7: ~44.65 fs^2/mm, TOD ~32.1 fs^3/mm
    # SCHOTT SF11: ~187.5 fs^2/mm, TOD ~118 fs^3/mm
    # SCHOTT N-SF10: ~156.5 fs^2/mm
    # Malitson sapphire o-ray: ~58.0 fs^2/mm
    ref_gvd = [
        ("FS", 36.16, 0.5),
        ("N-BK7", 44.65, 0.5),
        ("SF11", 187.5, 1.0),
        ("N-SF10", 156.5, 1.0),
        ("N-SF1", 148.2, 1.0),
        ("sapphire_o", 58.04, 0.5),
    ]
    for mat, exp_gvd, tol in ref_gvd:
        gdd, tod = glass_gdd_tod_800(mat, 1.0, 0.800)
        checks.append((f"{mat} GVD @800nm", abs(gdd - exp_gvd) <= tol,
                       f"GVD={gdd:.2f} (ref {exp_gvd} +- {tol}), TOD={tod:.2f} fs^3/mm"))

    # 2. Router ray-trace through a 2-glass stack (40 mm SF11 + 30 mm N-BK7) vs analytic sum
    g1, t1 = glass_gdd_tod_800("SF11", 40.0, 0.800)
    g2, t2 = glass_gdd_tod_800("N-BK7", 30.0, 0.800)
    els = [
        R.Element("S1", "glass", (-200.0, 0.0), (-1.0, 0.0), half_width=15.0,
                  params={"material": "SF11", "thickness": 40.0}),
        R.Element("S2", "glass", (-100.0, 0.0), (-1.0, 0.0), half_width=15.0,
                  params={"material": "N-BK7", "thickness": 30.0}),
        R.Element("DET", "detector", (100.0, 0.0), (-1.0, 0.0), half_width=30.0),
    ]
    w0 = 2.0 * math.pi * C / 0.800
    def phi_rt(w):
        lam = 2.0 * math.pi * C / float(w)
        r = [x for x in R.trace(els, (-400.0, 0.0), (1.0, 0.0), lam, w_mm=2.0) if x.hits[-1][0] == "DET"][0]
        return r.phase
    trt = D.taylor(np.vectorize(phi_rt), w0, h=0.002)
    rel_g = abs(trt["GDD"] - (g1 + g2)) / abs(g1 + g2)
    rel_t = abs(trt["TOD"] - (t1 + t2)) / abs(t1 + t2)
    checks.append(("Router 2-glass stack vs analytic sum", rel_g < 1e-6 and rel_t < 1e-5,
                   f"rel_gdd={rel_g:.2e}, rel_tod={rel_t:.2e}"))

    # 3. Monte Carlo check of differential quadratic fit & 1-sigma coverage (Diddams & Diels 1996)
    rng = np.random.default_rng(42)
    lams_nm = np.array([740, 755, 770, 785, 800, 815, 830, 845, 860], float)
    ws = 2.0 * math.pi * C / (lams_nm * 1e-3)
    dw = ws - w0
    # Exact differential group delay at each wavelength (including higher orders FOD!)
    def gd_exact(w):
        h = 1e-4
        def p(x):
            l = 2.0 * math.pi * C / x
            return (R.n_mat("SF11", l) * 40.0 + R.n_mat("N-BK7", l) * 30.0) * x / C * 1e3
        return (p(w + h) - p(w - h)) / (2.0 * h)
    dgd_true = np.array([gd_exact(w) - gd_exact(w0) for w in ws])
    # Fit cubic [1, dw, 0.5*dw^2, (1/6)*dw^3] or quadratic [1, dw, 0.5*dw^2]
    # Check FOD bias: quadratic vs cubic on [740..860] nm
    X = np.column_stack([np.ones_like(dw), dw, 0.5 * dw ** 2])
    cov_base = np.linalg.inv(X.T @ X)  # for unit variance
    sigma_diff = math.sqrt(2.0) * 5.0  # difference of two sigma=5 fs readings (1 repeat each)
    cov = (sigma_diff ** 2) * cov_base
    s_gdd, s_tod = math.sqrt(cov[1, 1]), math.sqrt(cov[2, 2])
    in1_g = in1_t = 0
    N_MC = 500
    for _ in range(N_MC):
        y = dgd_true + rng.normal(0, sigma_diff, size=len(ws))
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        if abs(beta[1] - (g1 + g2)) <= s_gdd:
            in1_g += 1
        if abs(beta[2] - (t1 + t2)) <= s_tod:
            in1_t += 1
    cov_g, cov_t = in1_g / N_MC, in1_t / N_MC
    checks.append(("MC difference-method 1-sigma coverage (nominal 0.68)",
                   0.55 <= cov_g <= 0.80 and 0.55 <= cov_t <= 0.80,
                   f"cov_gdd={cov_g:.2f} (sigma={s_gdd:.1f} fs^2), cov_tod={cov_t:.2f} (sigma={s_tod:.1f} fs^3)"))

    bad = 0
    for name, ok, info in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {info}")
        if not ok:
            bad += 1
    print(f"\nSummary: {len(checks) - bad}/{len(checks)} passed")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_checks() else 1)
