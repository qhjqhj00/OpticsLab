"""T19 lab Z-scan analysis software (the standard Sheik-Bahae thin-sample formulas; generic least squares).
normalise(z, det, ref, wing_frac)  det/ref divided by the mean of the outer wing_frac of the points on both ends
fit(z, T, model, z0_mm, zf_mm, temporal)   x = (z − zf)/z0
  'open'   : temporal 'gaussian': T = (1/(√π q)) ∫ ln(1 + q e^{−τ²}) dτ ; 'flat': T = ln(1 + q)/q ;  q = q_fit/(1 + x²)
  'closed' : small-aperture, small-phase limit: T = 1 + 4 Δφ_fit x / ((x² + 9)(x² + 1))   (x > 0 after the focus;
             Δφ_fit > 0 gives a pre-focal valley and post-focal peak)
  each model has a free overall scale c (wings); z0 and zf are fitted unless given.
Returns the parameters with 1σ (covariance × reduced χ²). Nothing here knows about pulses' peak vs time average, the
aperture transmittance, Fresnel losses or effective lengths — those are the experimenter's job.
"""
import math
import numpy as np
from scipy.optimize import least_squares

_TAU = np.linspace(-4, 4, 161); _DT = _TAU[1] - _TAU[0]


def _open_gauss(q):
    q = np.atleast_1d(np.asarray(q, float)); out = np.ones_like(q)
    m = q > 1e-9
    qq = q[m][:, None]
    out[m] = (np.log1p(qq * np.exp(-_TAU ** 2)[None, :]).sum(axis=1) * _DT) / (math.sqrt(math.pi) * q[m])
    return out


def _open_flat(q):
    q = np.atleast_1d(np.asarray(q, float)); out = np.ones_like(q); m = q > 1e-9
    out[m] = np.log1p(q[m]) / q[m]
    return out


def normalise(z, det, ref=None, wing_frac=0.15, robust=False):
    z = np.asarray(z, float); y = np.asarray(det, float)
    if ref is not None:
        y = y / np.asarray(ref, float)
    o = np.argsort(z); z, y = z[o], y[o]
    n = max(1, int(round(wing_frac * len(z))))
    wings = np.r_[y[:n], y[-n:]]
    base = float(np.median(wings)) if robust else float(np.mean(wings))
    return z, y / base


def fit(z, T, model="open", z0_mm=None, zf_mm=None, temporal="gaussian", robust=False):
    z = np.asarray(z, float); T = np.asarray(T, float)
    if len(z) < 6:
        raise ValueError("need ≥ 6 points")
    T_init = np.array([np.median(T[max(0, i - 1):min(len(T), i + 2)]) for i in range(len(T))]) if robust else T
    p0 = []
    if model == "open":
        p0 += [max(1e-3, 2 * (1 - float(T_init.min())))]; names = ["q_fit"]
    elif model == "closed":
        i, j = int(np.argmin(T_init)), int(np.argmax(T_init))
        p0 += [(float(T_init.max()) - float(T_init.min())) / 0.406 * (1 if z[i] < z[j] else -1)]; names = ["dphi_fit"]
    else:
        raise ValueError("models: open | closed")
    zr = (z.max() - z.min())
    if zf_mm is None:
        names.append("zf_mm"); p0.append(float(z[np.argmin(T_init)] if model == "open" else 0.5 * (z[np.argmin(T_init)] + z[np.argmax(T_init)])))
    if z0_mm is None:
        names.append("z0_mm"); p0.append(zr / 8 if model == "open" else max(abs(z[np.argmax(T_init)] - z[np.argmin(T_init)]) / 1.7, zr / 50))
    names.append("scale"); p0.append(1.0)

    def model_fn(p):
        d = dict(zip(names, p)); zf = d.get("zf_mm", zf_mm); z0 = d.get("z0_mm", z0_mm); x = (z - zf) / z0
        if model == "open":
            q = d["q_fit"] / (1 + x ** 2)
            return d["scale"] * (_open_gauss(q) if temporal == "gaussian" else _open_flat(q))
        return d["scale"] * (1 + 4 * d["dphi_fit"] * x / ((x ** 2 + 9) * (x ** 2 + 1)))

    lo = [-np.inf] * len(p0); hi = [np.inf] * len(p0)
    if model == "open":
        lo[0] = 0.0
    if "z0_mm" in names:
        lo[names.index("z0_mm")] = zr / 1000
    loss_kw = dict(loss="soft_l1", f_scale=0.008) if robust else dict(loss="linear")
    r = least_squares(lambda p: model_fn(p) - T, p0, bounds=(lo, hi), **loss_kw)
    dof = max(1, len(T) - len(p0))
    if robust:
        sig_r = max(1e-4, 1.4826 * float(np.median(np.abs(r.fun))))
        chi2 = sig_r ** 2
    else:
        chi2 = float((r.fun ** 2).sum() / dof)
    try:
        sd = np.sqrt(np.abs(np.diag(np.linalg.inv(r.jac.T @ r.jac) * chi2)))
    except np.linalg.LinAlgError:
        sd = np.full(len(p0), float("nan"))
    out = dict(model=model, temporal=temporal if model == "open" else None, rms_residual=float(math.sqrt((r.fun ** 2).mean())),
               n_points=len(z))
    for k, v, e in zip(names, r.x, sd):
        out[k] = float(v); out["sigma_" + k] = float(e)
    if zf_mm is not None:
        out["zf_mm"] = zf_mm
    if z0_mm is not None:
        out["z0_mm"] = z0_mm
    return out


def fit_caustic(z, w_um, lam_nm=800.0):
    """w(z)² = w0² (1 + ((z − zf)/z0)²), z0 = π w0²/λ (M² = 1) → w0, zf."""
    z = np.asarray(z, float); w = np.asarray(w_um, float)
    def f(p):
        w0, zf = p; z0 = math.pi * (w0 * 1e-3) ** 2 / (lam_nm * 1e-6)
        return w0 * np.sqrt(1 + ((z - zf) / z0) ** 2) / w - 1
    i = int(np.argmin(w)); r = least_squares(f, [float(w[i]), float(z[i])])
    dof = max(1, len(z) - 2); chi2 = float((r.fun ** 2).sum() / dof)
    sd = np.sqrt(np.abs(np.diag(np.linalg.pinv(r.jac.T @ r.jac) * chi2)))
    w0, zf = r.x; z0 = math.pi * (w0 * 1e-3) ** 2 / (lam_nm * 1e-6)
    return dict(w0_um=float(w0), sigma_w0_um=float(sd[0]), zf_mm=float(zf), sigma_zf_mm=float(sd[1]), z0_mm=float(z0))
