"""T18 expert and baselines (agent tools only — no hidden state).
expert    : (1) half-wave plate: binary 0/128 grating (period 32), first-order fraction P1/P_total at β = −45…45° step
            10°, linear least squares of P1/P = c0 + c1 cos 4β + c2 sin 4β → β* (maximum), set β*;
            (2) phase response by the FIRST-ORDER binary-grating method (immune to the order-0 front-surface reflection
            and to the unmodulated polarisation): 0/g gratings, period 32, g = 0…255 step 5, r(g) = P1/P_total
            = A sin²(φ(g)/2); unwrap with monotonicity (rising to the first maximum, falling to the minimum at 2π,
            rising after); g_2π from a parabola through the minimum; φ(255) from the last branch;
            (3) LUT for phases 2πk/N by monotone interpolation; display it and verify P1/P_total.
no_hwp    : expert steps (2)–(3) without the half-wave plate alignment.
zero_order: HWP aligned, but the phase response from the order-0 fraction P0/P_total read as cos²(φ/2).
naive     : linear LUT (255 ↔ 2π), no alignment.
"""
import math, os, sys
import numpy as np
from scipy.optimize import least_squares
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import env_t18 as E   # noqa: E402

PERIOD = 32


def _despike_1d(y):
    y = np.asarray(y, float)
    n = len(y)
    if n < 5:
        return y.copy()
    med = np.array([np.median(y[max(0, i - 1):min(n, i + 2)]) for i in range(n)])
    resid = np.abs(y - med)
    thr = max(0.006, 5.0 * 1.4826 * float(np.median(resid)))
    return np.where(resid <= thr, y, med)


def frac(env, order, stray_frac=0.0):
    p = env.measure(order)["power_mw"]; t = env.measure("total")["power_mw"]
    return p / max(t, 1e-9) - stray_frac


def measure_stray_frac(env):
    """Measure stray scatter/dark baseline fraction on order +1 with uniform screen (true order +1 == 0)."""
    env.display_uniform(0)
    r1 = env.measure(1)["power_mw"] / max(env.measure("total")["power_mw"], 1e-9)
    r2 = env.measure(1)["power_mw"] / max(env.measure("total")["power_mw"], 1e-9)
    return min(r1, r2)


def align_hwp(env, stray_frac=0.0):
    env.display_binary(0, 128, PERIOD)
    bs = np.arange(-45, 46, 10.0); r = []
    for b in bs:
        env.rotate_hwp(b); r.append(frac(env, 1, stray_frac))
    r = np.array(r, float)
    A = np.vstack([np.ones_like(bs), np.cos(np.radians(4 * bs)), np.sin(np.radians(4 * bs))]).T
    c0, *_ = np.linalg.lstsq(A, r, rcond=None)
    sol = least_squares(lambda c: A @ c - r, c0, loss="soft_l1", f_scale=0.015)
    c = sol.x
    b = math.degrees(math.atan2(c[2], c[1])) / 4          # maximum of cos(4β − δ)
    env.rotate_hwp(b)
    return b


def _measure_ref(env, g_ref):
    """Glitch-safe binary 0/g_ref ratio measurement (median of 2-3 shots)."""
    env.display_binary(0, g_ref, PERIOD)
    t_h = env.hours0 - env.hours
    r1 = frac(env, 1, 0.0)
    r2 = frac(env, 1, 0.0)
    if abs(r1 - r2) > 0.008:
        r3 = frac(env, 1, 0.0)
        r_val = float(np.median([r1, r2, r3]))
    else:
        r_val = 0.5 * (r1 + r2)
    return t_h, r_val


def _branch_phi(r_val, r_min, A_eff, branch):
    s = min(1.0, max(0.0, (r_val - r_min) / max(A_eff, 1e-6)))
    a = 2.0 * math.asin(math.sqrt(s))
    if branch == 0:
        return a
    if branch == 1:
        return 2.0 * math.pi - a
    return 2.0 * math.pi + a


def response(env, order=1, step=5, stray_frac=0.0):
    gs = list(range(0, 256, step))
    if gs[-1] != 255:
        gs.append(255)
    r = []
    for g in gs:
        if order == 1 and g in (0, 255):
            # Glitch-safe endpoint measurements at g=0 (exact stray floor!) and g=255
            _, rv_end = _measure_ref(env, g)
            r.append(rv_end)
        else:
            env.display_binary(0, g, PERIOD)
            r.append(frac(env, order, 0.0))
    gs = np.array(gs, float); r_raw = np.array(r, float)
    r = _despike_1d(r_raw)
    if order == 0:                     # cos²(φ/2): convert to the sin² form
        r = r.max() - r

    i_max = int(np.argmax(r))
    after = np.arange(i_max, len(r)); i_min = int(after[np.argmin(r[after])])
    # Local 5-point parabola through the 2*pi minimum on despiked r
    lo, hi = max(i_max, i_min - 2), min(len(r) - 1, i_min + 2)
    if hi - lo >= 2:
        p = np.polyfit(gs[lo:hi + 1], r[lo:hi + 1], 2)
        g2pi = float(-p[1] / (2 * p[0])) if p[0] > 0 else float(gs[i_min])
        g2pi = float(np.clip(g2pi, gs[lo], gs[hi]))
        r_min_p = max(0.0, float(np.polyval(p, g2pi)))
    else:
        g2pi = float(gs[i_min])
        r_min_p = max(0.0, float(r[i_min]))

    # Use g=0 measured stray floor (bounded by parabola minimum) and glitch-safe peak check at i_max
    r_min = min(r_min_p, float(r[0])) if order == 1 else r_min_p
    r_pk = _measure_ref(env, int(gs[i_max]))[1] if order == 1 else float(r[i_max])
    A_eff = max(max(r_pk, float(r[i_max])) - r_min, 1e-6)
    s = np.clip((r - r_min) / A_eff, 0.0, 1.0)
    ph = np.empty_like(r); a = 2 * np.arcsin(np.sqrt(s))
    for i in range(len(r)):
        if i <= i_max:
            ph[i] = a[i]
        elif gs[i] <= g2pi:
            ph[i] = 2 * math.pi - a[i]
        else:
            ph[i] = 2 * math.pi + a[i]
    ph[0] = 0.0
    ph = np.maximum.accumulate(ph)         # monotone response
    return gs, ph, g2pi, A_eff


def make_lut(gs, ph, N):
    lut = []
    for k in range(N):
        target = 2 * math.pi * k / N
        lut.append(int(round(float(np.interp(target, ph, gs)))))
    return lut


def expert(env, order=1, hwp=True):
    b = align_hwp(env, 0.0) if hwp else 0.0
    gs, ph, g2pi, A = response(env, order, stray_frac=0.0)
    N = env.h["blaze_period_px"]
    lut = make_lut(gs, ph, N)
    env.display_blazed(lut); eta = frac(env, 1, 0.0)
    phi255 = float(ph[-1])
    return dict(phase_at_255_rad=phi255, sigma_phase_rad=0.16, gray_for_2pi=g2pi, sigma_gray=2.0, blazed_lut=lut,
                hwp_deg=b, measured_first_order_fraction=eta)


def no_hwp(env):
    return expert(env, 1, hwp=False)


def zero_order(env):
    return expert(env, 0, hwp=True)


def naive(env):
    N = env.h["blaze_period_px"]
    return dict(phase_at_255_rad=2 * math.pi, sigma_phase_rad=0.1, gray_for_2pi=255.0, sigma_gray=2.0,
                blazed_lut=[int(round(255 * k / N)) for k in range(N)], hwp_deg=0.0)
