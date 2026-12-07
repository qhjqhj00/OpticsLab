"""T10 expert procedure and baselines, run through the agent's own tools (noise, backlash, laser offset included) and
with the agent's catalog (Tamošauskas) only.

expert:   autocollimate the front face (α0), coarse + fine angle scans at two wavelengths read on the wavemeter, always
          approaching from below; fit sinc² (catalog Δk) → peak angle and L; two-wavelength solve → handedness s and θc;
          predict the stage angle for λ_target.
one_scan: one fine scan near the tuning edge, assumes α0 = 0 and s = +1 (no autocollimation).
naive:    no measurement: label cut, α0 = 0, s = +1, L = 0.65 mm (mid of the plausible range).
"""
import math, os, sys
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import env_t10 as E   # noqa: E402

NC = E.n_cat


def _psi(a, alpha0, lam):
    return math.asin(math.sin(math.radians(a - alpha0)) / NC("o", lam))


def _stage_for(theta_int_deg, theta_c, s, alpha0, lam):
    """Stage reading that gives internal propagation angle θ (deg) at λ (catalog model)."""
    psi = math.radians(theta_int_deg - theta_c) * s
    return alpha0 + math.degrees(math.asin(NC("o", lam) * math.sin(psi)))


def _med3(y):
    arr = np.asarray(y, float)
    if len(arr) < 3:
        return arr.copy()
    out = arr.copy()
    out[1:-1] = np.median(np.vstack([arr[:-2], arr[1:-1], arr[2:]]), axis=0)
    out[0] = float(np.median(arr[:3]))
    out[-1] = float(np.median(arr[-3:]))
    return out


def fit_peak(angles, vals, lam, alpha0):
    """Fit A·sinc²(Δk_cat(θ(a)) L_eff/2) + c with robust soft_l1 loss against power-meter glitches."""
    a = np.asarray(angles, float); y = np.asarray(vals, float)
    ys = _med3(y)
    th_pm = math.radians(E.pm_angle_deg(lam, NC)); no1 = NC("o", lam)

    def model(p):
        apk, L, A, c = p
        out = []
        for ai in a:
            psi = _psi(ai, alpha0, lam); psi0 = _psi(apk, alpha0, lam)
            th = th_pm + (psi - psi0)
            dk = 4 * math.pi / (lam * 1e-6) * (E.ne_theta(th, lam / 2, NC) - no1)
            x = dk * (L / math.cos(psi)) / 2
            out.append(A * (1.0 if abs(x) < 1e-12 else (math.sin(x) / x) ** 2) + c)
        return np.array(out)

    i = int(np.argmax(ys)); half = ys[i] / 2
    above = a[ys > half]
    w_ext = max(above.max() - above.min(), 0.05) if len(above) > 1 else 0.3
    L0 = float(np.clip(E.acceptance_fwhm_mrad(math.degrees(th_pm), lam, 1.0, NC) / (math.radians(w_ext) / no1 * 1e3), 0.1, 3))
    r = least_squares(lambda p: model(p) - y, [a[i], L0, max(ys[i], 0.05), 0.0],
                      bounds=([a.min(), 0.05, 0, -1], [a.max(), 5.0, 10 * max(ys[i], 0.1), 1]),
                      loss="soft_l1", f_scale=0.03)
    J = r.jac
    mad = float(np.median(np.abs(r.fun))) / 0.6745
    s2 = max(mad * mad, 1e-6)
    try:
        cov = np.linalg.inv(J.T @ J) * s2
        sd = np.sqrt(np.abs(np.diag(cov)))
    except np.linalg.LinAlgError:
        sd = np.array([0.05, 0.1, 0, 0])
    return float(r.x[0]), float(r.x[1]), float(sd[0]), float(sd[1]), float(r.x[2])


def _from_below(env, a):
    env.rotate(a - 0.5); env.rotate(a)


def autocollimate(env):
    for a in (0.0, -3.0, 3.0, -6.0, 6.0):
        _from_below(env, a); r = env.retro()
        if "reflection_deviation_deg" in r:
            break
    else:
        return None
    est = a - r["reflection_deviation_deg"] / 2
    vals = []
    for _ in range(3):
        _from_below(env, est); r = env.retro()
        vals.append(est - r["reflection_deviation_deg"] / 2)
    return float(np.mean(vals))


def peak_at(env, lam_dial, lo, hi, coarse=0.1, retune=True, fine_only_if_signal=False):
    if retune:
        env.set_wavelength(lam_dial)
        lam = env.wavemeter()["vacuum_wavelength_nm"]
    else:
        lam = None
    env.rotate(max(-35.0, lo - 0.5))
    sc = env.scan(lo, hi, coarse)
    a = np.array(sc["stage_deg"]); y = np.array(sc["shg_au"])
    ys = _med3(y)
    pk_val = float(ys.max())
    if fine_only_if_signal and pk_val < 0.05:
        return lam, sc["stage_deg"], sc["shg_au"], pk_val
    apk0 = float(a[int(np.argmax(ys))])
    above = a[ys > 0.5 * pk_val]
    w = max(float(above.max() - above.min()) if len(above) > 1 else 0.3, 0.1)
    f_lo = max(-35.0, apk0 - 1.6 * w)
    f_hi = min(35.0, apk0 + 1.6 * w)
    env.rotate(max(-35.0, f_lo - 0.5))
    fs = env.scan(f_lo, f_hi, max(w / 25, 0.002), avg=2)
    return lam, fs["stage_deg"], fs["shg_au"], float(_med3(fs["shg_au"]).max())


def expert(env):
    h = env.h; lab = h["label_cut_deg"]; lt = h["lam_target_nm"]
    alpha0 = autocollimate(env)
    if alpha0 is None:
        alpha0 = 0.0
    # wavelength 1: near the long edge (closest to the target); search the plausible ±2.5° cut range, both handedness
    l1 = 975.0
    cand = [_stage_for(E.pm_angle_deg(l1, NC), lab + d, s, alpha0, l1) for d in (-2.7, 2.7) for s in (1, -1)]
    lam1, a1s, y1s, _ = peak_at(env, l1, max(-35, min(cand) - 0.5), min(35, max(cand) + 0.5))
    a1, L1, sa1, sL1, _ = fit_peak(a1s, y1s, lam1, alpha0)
    # wavelength 2: tune once, coarse-scan both handedness candidates, then fine-scan ONLY the true peak!
    l2 = 820.0
    env.set_wavelength(l2)
    lam2 = env.wavemeter()["vacuum_wavelength_nm"]
    psi1 = math.degrees(_psi(a1, alpha0, lam1)); th1, th2 = E.pm_angle_deg(lam1, NC), E.pm_angle_deg(lam2, NC)
    c2 = [_stage_for(th2, th1 - s * psi1, s, alpha0, lam2) for s in (1, -1)]
    coarse_hits = []
    for c in c2:
        lo2, hi2 = max(-35.0, c - 1.5), min(35.0, c + 1.5)
        env.rotate(max(-35.0, lo2 - 0.5))
        sc2 = env.scan(lo2, hi2, 0.05)
        a_c = np.array(sc2["stage_deg"]); y_c = _med3(sc2["shg_au"])
        pk_c = float(y_c.max())
        coarse_hits.append((pk_c, a_c, y_c))
        if pk_c >= 0.20:
            break
    pk2, a_c, y_c = max(coarse_hits, key=lambda t: t[0])
    apk0 = float(a_c[int(np.argmax(y_c))])
    above = a_c[y_c > 0.5 * pk2]
    w2_est = max(float(above.max() - above.min()) if len(above) > 1 else 0.3, 0.1)
    f_lo = max(-35.0, apk0 - 1.6 * w2_est)
    f_hi = min(35.0, apk0 + 1.6 * w2_est)
    env.rotate(max(-35.0, f_lo - 0.5))
    fs2 = env.scan(f_lo, f_hi, max(w2_est / 25, 0.002), avg=2)
    a2s, y2s = fs2["stage_deg"], fs2["shg_au"]
    a2, L2, sa2, sL2, _ = fit_peak(a2s, y2s, lam2, alpha0)
    p1, p2 = math.degrees(_psi(a1, alpha0, lam1)), math.degrees(_psi(a2, alpha0, lam2))
    t1, t2 = E.pm_angle_deg(lam1, NC), E.pm_angle_deg(lam2, NC)
    s = 1.0 if (t1 - t2) * (p1 - p2) > 0 else -1.0
    c1, c2_ = t1 - s * p1, t2 - s * p2               # cut angle inferred at each wavelength (differ by the catalog error)
    th_c = 0.5 * (c1 + c2_)
    # target: anchor on the wavelength closest to it and extrapolate the catalog-error trend linearly in λ
    c_t = c1 + (c1 - c2_) * (lt - lam1) / (lam1 - lam2)
    a_t = _stage_for(E.pm_angle_deg(lt, NC), c_t, s, alpha0, lt)
    w1, w2 = 1 / max(sL1, 1e-4) ** 2, 1 / max(sL2, 1e-4) ** 2
    L = (w1 * L1 + w2 * L2) / (w1 + w2)
    sL = math.sqrt(1 / (w1 + w2) + (0.02 * L) ** 2)
    s_th = math.sqrt(0.5 * (sa1 ** 2 + sa2 ** 2) / 1.66 ** 2 + (0.5 * abs(c1 - c2_)) ** 2 + 0.05 ** 2)   # + catalog term
    return dict(cut_angle_deg=th_c, sigma_cut_deg=s_th, length_mm=L, sigma_length_mm=sL, stage_deg_target=a_t,
                handedness=s, alpha0_deg=alpha0)


def one_scan(env):
    h = env.h; lab = h["label_cut_deg"]; lt = h["lam_target_nm"]
    l1 = 975.0
    cand = [_stage_for(E.pm_angle_deg(l1, NC), lab + d, s, 0.0, l1) for d in (-2.7, 2.7) for s in (1, -1)]
    lo = max(-35, min(cand) - 4.5); hi = min(35, max(cand) + 4.5)
    lam1, a1s, y1s, _ = peak_at(env, l1, lo, hi)
    a1, L1, sa1, sL1, _ = fit_peak(a1s, y1s, lam1, 0.0)
    th_c = E.pm_angle_deg(lam1, NC) - math.degrees(_psi(a1, 0.0, lam1))
    a_t = _stage_for(E.pm_angle_deg(lt, NC), th_c, 1.0, 0.0, lt)
    return dict(cut_angle_deg=th_c, sigma_cut_deg=0.1, length_mm=L1, sigma_length_mm=max(sL1, 0.02 * L1),
                stage_deg_target=a_t)


def naive(env):
    h = env.h
    a_t = _stage_for(E.pm_angle_deg(h["lam_target_nm"], NC), h["label_cut_deg"], 1.0, 0.0, h["lam_target_nm"])
    return dict(cut_angle_deg=h["label_cut_deg"], sigma_cut_deg=0.1, length_mm=0.65, sigma_length_mm=0.1,
                stage_deg_target=a_t)
