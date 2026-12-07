"""T20 lab PSD software (generic; Berg-Sørensen & Flyvbjerg, Rev. Sci. Instrum. 75, 594 (2004) conventions, one-sided).
psd(volts, fs, n_blocks)  block-averaged one-sided periodogram P_k = 2|FFT|² Δt/N (V²/Hz), mean of n_blocks blocks,
                          frequencies k/T_block (no window); ∫ P df = variance.
fit(f, P, model, f_min, f_max, exclude, n_blocks)  maximum likelihood for block-averaged periodograms (Gamma-distributed:
     minimises Σ [P/model + ln model], via deviance residuals; Nørrelykke & Flyvbjerg, RSI 81, 075103 (2010)), parameters fc (Hz),
     D (V²/s) and a white floor P_floor:
  'lorentzian'     P = D / (π² (fc² + f²)) + floor
  'aliased'        P = 2 Δt σ² (1 − c²) / (1 + c² − 2c cos 2πfΔt) + floor, c = e^{−2π fc Δt}, σ² = D/(2π fc)
                   (exact for a sampled Ornstein–Uhlenbeck process)
  'aliased_diode'  Σ_n L(f + n f_s) g(f + n f_s) + floor, L = continuous Lorentzian, g = α² + (1 − α²)/(1 + (f/f_3dB)²)
                   (the parasitic-filter model of Berg-Sørensen et al. 2003, aliased exactly — closed-form sum over all n);
                   also returns f_3dB and α
  σ: inverse Fisher information (Jacobian of the deviance residuals) × reduced deviance.
spike(f, P, f_drive, fit_result, half_width_bins)   excess power (V²) at the drive: Σ (P_k − model_k) Δf over the bins
                   within ±half_width of the drive frequency (put f_drive on a bin: T_block·f_drive integer).
"""
import math
import numpy as np
from scipy.optimize import least_squares



def psd(v, fs, n_blocks=1):
    v = np.asarray(v, float); nb = max(1, int(n_blocks)); L = len(v) // nb
    if L < 64:
        raise ValueError("blocks too short")
    blocks = v[:L * nb].reshape(nb, L); blocks = blocks - blocks.mean(axis=1, keepdims=True)
    F = np.fft.rfft(blocks, axis=1); dt = 1 / fs
    P = (2 * np.abs(F) ** 2 * dt / L).mean(axis=0)
    f = np.fft.rfftfreq(L, dt)
    return f[1:-1], P[1:-1], dict(block_s=L * dt, df=1 / (L * dt), n_blocks=nb, nyquist=fs / 2)


def _lor(f, fc, D):
    return D / (math.pi ** 2 * (fc ** 2 + f ** 2))


def alias_sum(a, f, fs):
    """Σ_n 1/(a² + (f + n fs)²) = (π/(a fs)) sinh(2πa/fs) / (cosh(2πa/fs) − cos(2πf/fs))   (exact)."""
    x = 2 * math.pi * a / fs
    if x > 700:
        return math.pi / (a * fs) * np.ones_like(np.asarray(f, float))
    return math.pi / (a * fs) * math.sinh(x) / (math.cosh(x) - np.cos(2 * math.pi * np.asarray(f, float) / fs))


def aliased_filtered(f, fc, D, f3, al, fs):
    """Σ_n L(f + n fs) g(f + n fs), L = D/(π²(fc² + f²)), g = α² + (1 − α²)/(1 + (f/f3)²), in closed form
    (partial fractions: 1/((fc²+f²)(1+f²/f3²)) = f3²/(f3²−fc²) [1/(fc²+f²) − 1/(f3²+f²)])."""
    Af = alias_sum(fc, f, fs)
    if abs(f3 - fc) < 1e-6 * fc:
        f3 = fc * (1 + 1e-6)
    return D / math.pi ** 2 * (al ** 2 * Af + (1 - al ** 2) * f3 ** 2 / (f3 ** 2 - fc ** 2) * (Af - alias_sum(f3, f, fs)))


def model(f, p, kind, fs):
    dt = 1 / fs
    if kind == "lorentzian":
        fc, D, fl = p; return _lor(f, fc, D) + fl
    if kind == "aliased":
        fc, D, fl = p; c = math.exp(-2 * math.pi * fc * dt); s2 = D / (2 * math.pi * fc)
        return 2 * dt * s2 * (1 - c * c) / (1 + c * c - 2 * c * np.cos(2 * math.pi * f * dt)) + fl
    if kind == "aliased_diode":
        fc, D, fl, f3, al = p
        return aliased_filtered(f, fc, D, f3, al, fs) + fl
    raise ValueError("models: lorentzian | aliased | aliased_diode")


def fit(f, P, kind, fs, f_min=None, f_max=None, exclude=None, n_blocks=1):
    f = np.asarray(f, float); P = np.asarray(P, float)
    m = np.ones(len(f), bool)
    if f_min is not None:
        m &= f >= f_min
    if f_max is not None:
        m &= f <= f_max
    for lo, hi in (exclude or []):
        m &= ~((f >= lo) & (f <= hi))
    f, P = f[m], P[m]
    if len(f) < 10:
        raise ValueError("fewer than 10 points in the fit range")
    lowP = P[: max(3, len(P) // 50)].mean(); fl0 = float(P[-max(3, len(P) // 50):].mean()) * 0.1
    # initial fc: frequency where P falls to half its low-frequency plateau
    half = np.where(P < lowP / 2)[0]; fc0 = float(f[half[0]]) if len(half) else float(f[len(f) // 4])
    D0 = lowP * math.pi ** 2 * fc0 ** 2
    p0 = [fc0, D0, fl0]; lo = [1e-3, 0, 0]; hi = [fs, np.inf, np.inf]; names = ["fc_hz", "D_V2_per_s", "floor_V2_per_hz"]
    if kind == "aliased_diode":
        p0 += [5000.0, 0.3]; lo += [100.0, 0.0]; hi += [fs * 4, 1.0]; names += ["f3dB_hz", "alpha_diode"]
    sc = np.array(p0, float); sc[sc == 0] = 1.0
    def res(q):
        u = P / np.maximum(model(f, q * sc, kind, fs), 1e-300)
        return np.sign(u - 1) * np.sqrt(np.maximum(2 * (u - 1 - np.log(u)), 0.0))
    r = least_squares(res, np.ones(len(p0)), bounds=(np.array(lo) / sc, np.array(hi) / sc), x_scale="jac")
    dof = max(1, len(f) - len(p0)); chi2 = float((r.fun ** 2).sum() / dof)
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac) * chi2
        sd = np.sqrt(np.abs(np.diag(cov))) * sc
    except np.linalg.LinAlgError:
        sd = np.full(len(p0), float("nan"))
    out = dict(model=kind, n_points=int(len(f)), reduced_chi2_x_nblocks=round(chi2 * max(1, n_blocks), 3))
    for k, v, e in zip(names, r.x * sc, sd):
        out[k] = float(v); out["sigma_" + k] = float(e)
    out["_p"] = [float(v) for v in r.x * sc]
    return out


def spike(f, P, f_drive, fit_result, fs, half_width_bins=2):
    f = np.asarray(f, float); P = np.asarray(P, float); i = int(np.argmin(np.abs(f - f_drive)))
    df = f[1] - f[0]; sl = slice(max(0, i - half_width_bins), i + half_width_bins + 1)
    bg = model(f[sl], fit_result["_p"], fit_result["model"], fs)
    return dict(excess_power_V2=float(((P[sl] - bg) * df).sum()), bin_hz=float(f[i]), bin_width_hz=float(df))
