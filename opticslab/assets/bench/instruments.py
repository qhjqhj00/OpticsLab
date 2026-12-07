"""Lab v3 instruments (step 3): raw data with noise, from a field / ray samples produced by bench/simchain.py.
Every reading is something the agent must interpret (traces, spectra, images), not a pre-digested number.
Noise model (per reading): multiplicative 2 % + additive 0.5 % of the trace maximum (spectra, traces, images);
arrival times σ = 5 fs; power 1 %. The rng is per instance (hidden state), so repeated readings differ."""
import math
import numpy as np
import simchain as S
import v3_physics as V3

C_CM_FS = S.C_CM_FS


def _noisy(y, rng, mult=0.025, add=0.008, baseline_frac=0.015, outlier_prob=0.012, outlier_scale=0.15):
    y = np.asarray(y, float)
    m = y.max() if y.size and y.max() > 0 else 1.0
    out = y * (1 + rng.normal(0, mult, y.shape)) + rng.normal(0, add * m, y.shape)
    if hasattr(rng, "random"):
        out = V3.add_baseline_and_outliers(
            out, rng, baseline_frac=baseline_frac,
            outlier_prob=outlier_prob, outlier_scale=outlier_scale,
        )
    return out


def spectrometer(nu_abs_cm1, S_spec, rng, start_cm1, stop_cm1, resolution_cm1=1.0, points=200):
    """Spectrum on a grid of `points` between start and stop (cm⁻¹), convolved with a Gaussian instrument function of
    FWHM resolution_cm1. (Fibre vs free-space collection is chosen upstream in simchain.sfg_spectrum.)"""
    order = np.argsort(nu_abs_cm1)
    x, y = nu_abs_cm1[order], S_spec[order]
    dx = float(np.median(np.diff(x)))
    sig = resolution_cm1 / (2 * math.sqrt(2 * math.log(2))) / dx
    k = np.arange(-int(5 * sig) - 1, int(5 * sig) + 2)
    ker = np.exp(-0.5 * (k / max(sig, 1e-9)) ** 2); ker /= ker.sum()
    yc = np.convolve(y, ker, mode="same")
    grid = np.linspace(start_cm1, stop_cm1, points)
    return dict(wavenumber_cm1=grid.round(3).tolist(), intensity=_noisy(np.interp(grid, x, yc), rng).round(6).tolist())


def autocorrelator(E, rng, range_fs=20000.0, step_fs=50.0):
    """Intensity autocorrelation trace of the field E(t) (simchain grid)."""
    I = np.abs(E) ** 2
    F = np.fft.fft(I)
    ac = np.fft.fftshift(np.real(np.fft.ifft(F * np.conj(F))))
    ac /= ac.max()
    grid = np.arange(-range_fs / 2, range_fs / 2 + 1e-9, step_fs)
    return dict(delay_fs=grid.tolist(), signal=_noisy(np.interp(grid, S.T, ac), rng).round(5).tolist())


def shg_frog(E, rng, range_fs=20000.0, n_delay=64, n_freq=64, span_cm1=None):
    """SHG-FROG trace |∫E(t)E(t−τ)e^{iΩt}dt|² on n_delay × n_freq points. Ω is the offset of the SH frequency from
    2ω0 (the FFT of the envelope product is already in SH frequency). The frequency window is ±span_cm1/2; by default
    ±4 rms widths of the delay-integrated SH spectrum (set physically, not in grid samples)."""
    taus = np.linspace(-range_fs / 2, range_fs / 2, n_delay)
    rows = []
    for tau in taus:
        sig = E * np.roll(E, int(round(tau / S.DT)))
        rows.append(np.abs(np.fft.fftshift(np.fft.fft(np.fft.ifftshift(sig)))) ** 2)
    rows = np.array(rows)
    sp = rows.sum(0)
    mu = float((sp * S.NU).sum() / sp.sum())
    rms = float(np.sqrt((sp * (S.NU - mu) ** 2).sum() / sp.sum()))
    half = 0.5 * span_cm1 if span_cm1 else 4 * rms
    grid = np.linspace(mu - half, mu + half, n_freq)
    trace = np.array([np.interp(grid, S.NU, r) for r in rows])
    trace = trace / trace.max()
    return dict(delay_fs=taus.round(1).tolist(), freq_offset_cm1=grid.round(3).tolist(),
                trace=_noisy(trace, rng).round(5).tolist())


def cross_correlator(samples, src, rng, wavelengths_nm):
    """Arrival time (fs) of spectral components relative to the centre wavelength, from the traced group delay."""
    lams = np.array(sorted(samples)); ws = 2 * math.pi * S.C_UM_FS / lams
    ph = np.array([samples[l].phase for l in lams]) + np.array([src.phase(w) for w in ws])
    o = np.argsort(ws); ws, ph = ws[o], ph[o]
    gd = np.gradient(ph, ws)
    g0 = float(np.interp(src.w0, ws, gd))
    out = {}
    for l in wavelengths_nm[:3]:
        w = 2 * math.pi * S.C_UM_FS / (l * 1e-3)
        if not (ws[0] <= w <= ws[-1]):
            out[str(l)] = None
        else:
            val = float(np.interp(w, ws, gd) - g0 + rng.normal(0, 7.5))
            if hasattr(rng, "random"):
                val = V3.scalar_outlier(val, rng, prob=0.04, sigma_glitch=35.0)
            out[str(l)] = val
    return dict(arrival_fs=out)


def power_meter(samples, src, rng, input_mW=1000.0):
    lams = np.array(sorted(samples)); ws = 2 * math.pi * S.C_UM_FS / lams
    wt = src.amplitude(ws - src.w0) ** 2
    P = float(np.sum(np.array([samples[l].power for l in lams]) * wt) / np.sum(wt))
    val = input_mW * P * (1 + rng.normal(0, 0.015))
    if hasattr(rng, "random"):
        val = max(0.0, V3.scalar_outlier(val, rng, prob=0.03, sigma_glitch=0.08 * max(val, 1.0)))
    return dict(power_mW=round(val, 3))


def camera(samples, src, rng, pixels=32, field_mm=12.0):
    """Beam image (pixels × pixels) at the tap: in-plane coordinate = position along the local transverse axis of each
    wavelength's ray (spatial chirp shows up as elongation), vertical Gaussian of radius w."""
    lams = np.array(sorted(samples))
    rays = [samples[l] for l in lams]
    d0 = rays[len(rays) // 2].d
    perp = np.array([-d0[1], d0[0]]); c0 = rays[len(rays) // 2].o
    xs = np.array([float(np.dot(r.o - c0, perp)) for r in rays])
    wt = src.amplitude(2 * math.pi * S.C_UM_FS / lams - src.w0) ** 2 * np.array([r.power for r in rays])
    g = np.linspace(-field_mm / 2, field_mm / 2, pixels)
    X, Y = np.meshgrid(g, g)
    w = src.beam_radius_mm
    img = sum(wi * np.exp(-2 * ((X - xi) ** 2 + Y ** 2) / w ** 2) for xi, wi in zip(xs, wt))
    img = img / img.max()
    cx = float((img * X).sum() / img.sum())
    return dict(image=_noisy(img, rng).round(4).tolist(), pixel_mm=float(g[1] - g[0]),
                centroid_mm=round(cx + rng.normal(0, 0.01), 3))
