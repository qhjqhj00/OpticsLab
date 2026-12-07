"""Spectral-interferometry analysis software (generic, no task physics): Fourier-transform sideband filtering of one
spectrum and a weighted polynomial fit of the unwrapped spectral phase φ(k), k = 2π/λ (µm⁻¹).

Returns: opd_fft_um (|OPD| from the FFT sideband peak, parabolic interpolation), the phase fit around k0
  φ(k) = φ0 + φ1 (k − k0) + φ2 (k − k0)²/2 + φ3 (k − k0)³/6
  phi0_rad (wrapped to (−π, π]), group_opd_um = φ1, phi2_um2, phi3_um3, their 1σ, the fringe visibility, and the
  sideband separation from DC. The positive-frequency sideband is always used, so the sign of the OPD is NOT
  determined by a single spectrum (cos is even); a reversed OPD conjugates the phase.
"""
import math
import numpy as np


def analyze(wl_nm, counts, k0=None, opd_min_um=40.0, opd_window_um=None, background=None):
    wl = np.asarray(wl_nm, float) * 1e-3; y = np.asarray(counts, float)
    if background is not None:
        y = y - np.asarray(background, float)
    k = 2 * np.pi / wl
    order = np.argsort(k); k, y = k[order], y[order]
    N = 8192
    ku = np.linspace(k[0], k[-1], N); yu = np.interp(ku, k, y)
    # no moving-average DC removal (its box-filter sidelobe made a spurious peak near 1070 µm — 2026-11-21): the
    # Hanning taper confines the DC term to |OPD| ≲ 40 µm, and the sideband search starts at opd_min_um
    dc = np.full_like(yu, float(np.mean(yu))) if background is None else 0 * yu
    sig = (yu - dc) * np.hanning(N)
    F = np.fft.rfft(sig); dk = ku[1] - ku[0]
    opd_axis = np.fft.rfftfreq(N, d=dk) * 2 * np.pi          # µm (conjugate of k)
    m = opd_axis > opd_min_um
    if opd_window_um:
        m &= (opd_axis >= min(opd_window_um)) & (opd_axis <= max(opd_window_um))
    if not m.any():
        return dict(ok=False, error="no OPD bins in the window")
    a = np.abs(F); i = int(np.argmax(np.where(m, a, 0)))
    if 0 < i < len(a) - 1:
        y0, y1, y2 = np.log(a[i - 1] + 1e-30), np.log(a[i] + 1e-30), np.log(a[i + 1] + 1e-30)
        di = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
    else:
        di = 0.0
    opd_pk = float((i + di) * (opd_axis[1] - opd_axis[0]))
    # noise floor over the band the PIXELS can carry (|OPD| below the pixel Nyquist): beyond it the interpolated
    # spectrum has almost no noise, which made the median far too low (spurious detections, 2026-11-21)
    nyq = np.pi / float(np.median(np.abs(np.diff(k))))
    band = (opd_axis > opd_min_um) & (opd_axis < nyq)
    noise = float(np.median(a[band])) if band.sum() > 10 else 0.0
    if a[i] < 30 * max(noise, 1e-30):          # max of ~4000 noise bins reaches ~12× median by chance
        return dict(ok=True, fringes_found=False, opd_fft_um=opd_pk, peak_to_noise=float(a[i] / max(noise, 1e-30)),
                    note="no fringe sideband above the noise")
    # sideband filter: flat-topped super-Gaussian (order 8) around the peak, half width 0.7 × the peak OPD: passes a
    # chirped (dispersed) sideband undistorted and suppresses DC (at distance 1 × OPD) by ~1e-4. (A narrow Gaussian
    # window biased φ2 by −15 % at 134 µm OPD — found in verify_t9 V3, 2026-11-21.)
    w = max(0.7 * opd_pk, 3 * (opd_axis[1] - opd_axis[0]))
    full = np.fft.fftfreq(N, d=dk) * 2 * np.pi
    G = np.exp(-0.5 * ((full - opd_pk) / w) ** 8)
    Fc = np.fft.fft(sig) * G
    z = np.fft.ifft(Fc) / np.maximum(np.hanning(N), 1e-3)
    A = np.abs(z); ph = np.unwrap(np.angle(z))
    sel = (A > 0.3 * A[N // 8: -N // 8].max()) & (np.arange(N) > N // 16) & (np.arange(N) < N - N // 16)
    if sel.sum() < 20:
        return dict(ok=False, error="phase support too small")
    k0 = float(k0) if k0 else float(np.sum(ku[sel] * A[sel] ** 2) / np.sum(A[sel] ** 2))
    x = ku[sel] - k0; W = A[sel] ** 2
    X = np.vstack([np.ones_like(x), x, x ** 2 / 2, x ** 3 / 6]).T
    sw = np.sqrt(W / W.max())
    coef, *_ = np.linalg.lstsq(X * sw[:, None], ph[sel] * sw, rcond=None)
    res = ph[sel] - X @ coef
    s2 = float(np.sum(W * res ** 2) / np.sum(W)) * len(x) / max(1, len(x) - 4)
    neff = float(np.sum(W) ** 2 / np.sum(W ** 2))
    cov = np.linalg.inv((X * sw[:, None]).T @ (X * sw[:, None])) * s2 * len(x) / max(neff, 1.0)
    sd = np.sqrt(np.abs(np.diag(cov)))
    vis = float(2 * np.median(A[sel]) / max(np.median(np.abs(dc[sel]) if background is None else np.abs(yu[sel]) + 1e-9), 1e-9))
    phi0 = float((coef[0] + np.pi) % (2 * np.pi) - np.pi)
    return dict(ok=True, fringes_found=True, opd_fft_um=opd_pk, k0_um_inv=k0, lambda0_nm=2 * np.pi / k0 * 1e3,
                phi0_rad=phi0, sigma_phi0_rad=float(sd[0]), group_opd_um=float(coef[1]), sigma_group_opd_um=float(sd[1]),
                phi2_um2=float(coef[2]), sigma_phi2_um2=float(sd[2]), phi3_um3=float(coef[3]), sigma_phi3_um3=float(sd[3]),
                visibility=round(vis, 4), peak_to_noise=float(a[i] / max(noise, 1e-30)))
