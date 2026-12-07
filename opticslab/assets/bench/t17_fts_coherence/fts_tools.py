"""T17 lab FTS software (generic, no task physics).
  spectrum(opd_cm, signal, apodization, zero_fill, band)  magnitude spectrum of a uniformly sampled interferogram
      DC (mean) removed, window over the record (boxcar | happ-genzel | blackman-harris), zero-filled FFT;
      x axis = wavenumber in cm⁻¹ = 1/OPD units as assigned by the clock (reference clock: vacuum-equivalent OPD of
      the HeNe fringes; stage clock: twice the nominal stage reading)
  find_peaks(x, y, window, min_rel_height)   local maxima with 3-point parabolic interpolation
  fit_points(x, y, model, sigma_y)           weighted least squares: 'line' (y = a + b x) or 'gaussian' (A, x0, FWHM)
"""
import math
import numpy as np
from scipy.optimize import least_squares


def spectrum(opd_cm, signal, apodization="happ-genzel", zero_fill=4, band=(11000.0, 14500.0), despike=False):
    x = np.asarray(opd_cm, float); y = np.asarray(signal, float).copy()
    if len(x) < 16:
        raise ValueError("need ≥ 16 samples")
    dx = np.diff(x)
    if np.max(np.abs(dx - dx.mean())) > 1e-3 * abs(dx.mean()):
        raise ValueError("samples are not uniformly spaced")
    dx = float(abs(dx.mean())); n = len(y)
    if despike and n >= 31:
        # Carrier-safe envelope despiker: preserves high-frequency fringes (even near Nyquist at ZPD!)
        # by comparing |y - mean| against a local 31-sample 90th-percentile amplitude envelope.
        from scipy.ndimage import percentile_filter
        y0 = y - np.median(y)
        ay = np.abs(y0)
        env_loc = percentile_filter(ay, percentile=90, size=31, mode="nearest")
        noise_floor = max(1e-6, 1.4826 * float(np.median(ay)))
        bad = ay > (2.1 * env_loc + 6.0 * noise_floor)
        if np.any(bad):
            y[bad] = float(np.median(y))
    y = y - y.mean()
    t = np.linspace(-1, 1, n)
    if apodization == "boxcar":
        w = np.ones(n)
    elif apodization == "happ-genzel":
        w = 0.54 + 0.46 * np.cos(math.pi * t)
    elif apodization == "blackman-harris":
        a = (0.35875, 0.48829, 0.14128, 0.01168); w = sum(((-1) ** i) * a[i] * np.cos(i * math.pi * (t + 1)) for i in range(4))
    else:
        raise ValueError("apodization: boxcar | happ-genzel | blackman-harris")
    zf = int(max(1, min(int(zero_fill), 16)))
    N = 1 << int(math.ceil(math.log2(n * zf)))
    F = np.abs(np.fft.rfft(y * w, N)) * 2 / w.sum()
    s = np.fft.rfftfreq(N, dx)
    m = (s >= band[0]) & (s <= band[1])
    return s[m], F[m], dict(resolution_cm1=round(1 / (n * dx), 5), sample_spacing_um=round(dx * 1e4, 6),
                            nyquist_cm1=round(1 / (2 * dx), 2), n_samples=n, fft_points=N)


def find_peaks(x, y, window=None, min_rel_height=0.05, max_peaks=200):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if window:
        lo, hi = min(window), max(window); m = (x >= lo) & (x <= hi); x, y = x[m], y[m]
    if len(x) < 3:
        return []
    thr = min_rel_height * y.max()
    i = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] >= thr))[0] + 1
    out = []
    for j in i:
        a, b, c = y[j - 1], y[j], y[j + 1]; den = a - 2 * b + c
        d = 0.5 * (a - c) / den if den != 0 else 0.0
        out.append((float(x[j] + d * (x[j + 1] - x[j])), float(b - 0.25 * (a - c) * d)))
    out.sort(key=lambda t: -t[1])
    return sorted(out[:max_peaks])


def fit_points(x, y, model="line", sigma_y=None):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("need ≥ 3 points, equal lengths")
    w = np.ones_like(y) if sigma_y is None else 1 / np.asarray(sigma_y, float)
    if model == "line":
        A = np.vstack([np.ones_like(x), x]).T * w[:, None]
        p, *_ = np.linalg.lstsq(A, y * w, rcond=None)
        r = (y - (p[0] + p[1] * x)) * w; dof = max(1, len(x) - 2); chi2 = float((r ** 2).sum() / dof)
        cov = np.linalg.inv(A.T @ A) * (chi2 if sigma_y is None else max(chi2, 1.0))
        return dict(model="line", intercept=float(p[0]), slope=float(p[1]), sigma_intercept=float(math.sqrt(cov[0, 0])),
                    sigma_slope=float(math.sqrt(cov[1, 1])), reduced_chi2=round(chi2, 4), rms_residual=float(np.std(r / w)))
    if model == "gaussian":
        i = int(np.argmax(y)); p0 = [float(y[i]), float(x[i]), float((x.max() - x.min()) / 3)]
        f = lambda p: p[0] * np.exp(-4 * math.log(2) * (x - p[1]) ** 2 / p[2] ** 2)
        r = least_squares(lambda p: (f(p) - y) * w, p0)
        dof = max(1, len(x) - 3); chi2 = float((r.fun ** 2).sum() / dof)
        cov = np.linalg.pinv(r.jac.T @ r.jac) * (chi2 if sigma_y is None else max(chi2, 1.0))
        sd = np.sqrt(np.abs(np.diag(cov)))
        return dict(model="gaussian", amplitude=float(r.x[0]), centre=float(r.x[1]), fwhm=float(abs(r.x[2])),
                    sigma_amplitude=float(sd[0]), sigma_centre=float(sd[1]), sigma_fwhm=float(sd[2]), reduced_chi2=round(chi2, 4))
    raise ValueError("models: line | gaussian")
