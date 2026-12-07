"""T20 expert and baselines (agent tools and software only — no hidden state).
expert : touch the surface; FAR position (piezo +25 µm): active calibration — drive 150 nm at 32 Hz, record 30 s at
         65.536 kHz, PSD in 30 blocks (1 s, drive on a bin), 'aliased_diode' fit 30 Hz–30 kHz excluding the drive bin,
         β_det = √(W_ex / W_th), W_th = A²/(2(1 + fc²/fd²)); γ = kT β²/D; bead radius from γ with Faxén at
         h ≈ R + s·25 µm, s = 0.82 ± 0.08 (typical focal-shift factor; solved jointly with R);
         FINAL position (piezo +3 µm above touch): the same active calibration → κ = 2πγ fc, β_det.
passive: final position only, no drive; 'aliased_diode' fit; nominal R (1.00 µm), Faxén at h = R + 1.0·3 µm (no focal
         shift) → γ; β_det = √(D_V/D_phys), κ = 2πγ fc.
naive  : 'lorentzian' fit 10 Hz–Nyquist, Stokes drag without Faxén, nominal R.
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import env_t20 as E   # noqa: E402
import psd_tools as P  # noqa: E402

FS = 65536.0; T_REC = 30.0; NB = 30; FD = 32.0; A_NM = 150.0
Z_FAR, Z_FINAL = 25.0, 3.0


def _find_rfi_exclusions(f, Pk, df, f_min=30.0, f_max=30000.0, fd=None):
    """Detect narrowband electronic RFI outlier bins via local sliding median (non-oracle)."""
    from scipy.ndimage import median_filter
    m = (f >= f_min) & (f <= f_max)
    fm, pm = f[m], Pk[m]
    med = median_filter(pm, size=15, mode="nearest")
    bad = pm > 2.6 * med
    excl = []
    if fd is not None:
        excl.append((fd - 1.5 * df, fd + 1.5 * df))
    for fb in fm[bad]:
        if fd is not None and abs(fb - fd) <= 2.0 * df:
            continue
        # Exclude ±2.5 bins around each detected RFI line to remove rectangular-window spectral side-lobes
        excl.append((float(fb - 2.5 * df), float(fb + 2.5 * df)))
    return excl


def active(env, fs=FS, T=T_REC, nb=NB, A=A_NM, fd=FD):
    env.set_drive(A, fd)
    r = env.record(T, fs)
    f, Pk, info = P.psd(r["volts"], fs, nb)
    excl = _find_rfi_exclusions(f, Pk, info["df"], 30, 30000, fd=fd)
    ft = P.fit(f, Pk, "aliased_diode", fs, 30, 30000, excl, nb)
    sp = P.spike(f, Pk, fd, ft, fs, 1)
    fc = ft["fc_hz"]; Wth = (A * 1e-9) ** 2 / (2 * (1 + fc ** 2 / fd ** 2))
    beta = math.sqrt(max(sp["excess_power_V2"], 1e-30) / Wth)          # V/m
    kT = E.KB * env.thermometer()["T_K"]
    gam = kT * beta ** 2 / ft["D_V2_per_s"]
    env.set_drive(0, 0)
    return dict(fc=fc, s_fc=ft["sigma_fc_hz"], D=ft["D_V2_per_s"], s_D=ft["sigma_D_V2_per_s"], beta=beta, gamma=gam,
                kappa=2 * math.pi * gam * fc)


def radius_from_gamma(gam, T_K, dz, s=0.82):
    eta = E.eta_water(T_K); R = gam / (6 * math.pi * eta) * 1e6
    for _ in range(30):
        R = gam / (6 * math.pi * eta * E.faxen_par(R, R + s * dz)) * 1e6
    return R


def expert(env):
    zt = env.touch_surface()["z_touch_um"]
    env.move_z(zt + Z_FAR); a1 = active(env)
    T_K = env.thermometer()["T_K"]
    R = radius_from_gamma(a1["gamma"], T_K, Z_FAR)
    R_lo, R_hi = radius_from_gamma(a1["gamma"], T_K, Z_FAR, 0.90), radius_from_gamma(a1["gamma"], T_K, Z_FAR, 0.74)
    env.move_z(zt + Z_FINAL); a2 = active(env)
    rel_g = math.hypot(a2["s_D"] / a2["D"], 2 * 0.01)                   # D fit ⊕ spike/β (≈1 %)
    return dict(kappa_pN_per_um=a2["kappa"] * 1e6, sigma_kappa=a2["kappa"] * 1e6 * math.hypot(rel_g, a2["s_fc"] / a2["fc"], 0.01),
                detector_V_per_um=a2["beta"] * 1e-6, sigma_detector=a2["beta"] * 1e-6 * 0.015,
                bead_radius_um=R, sigma_radius_um=math.hypot(abs(R_hi - R_lo) / 2, R * math.hypot(a1["s_D"] / a1["D"], 0.015)),
                info=dict(a1=a1, a2=a2))


def passive(env, faxen=True, kind="aliased_diode", fmin=30, R_um=E.R_NOM_UM):
    zt = env.touch_surface()["z_touch_um"]; env.move_z(zt + Z_FINAL)
    r = env.record(T_REC, FS); f, Pk, info = P.psd(r["volts"], FS, NB)
    ft = P.fit(f, Pk, kind, FS, fmin, 30000 if kind != "lorentzian" else FS / 2, None, NB)
    T_K = env.thermometer()["T_K"]; R = R_um * 1e-6
    gam = 6 * math.pi * E.eta_water(T_K) * R * (E.faxen_par(R_um, R_um + Z_FINAL) if faxen else 1.0)
    Dp = E.KB * T_K / gam; beta = math.sqrt(ft["D_V2_per_s"] / Dp)
    k = 2 * math.pi * gam * ft["fc_hz"]
    return dict(kappa_pN_per_um=k * 1e6, sigma_kappa=k * 1e6 * 0.02, detector_V_per_um=beta * 1e-6, sigma_detector=beta * 1e-6 * 0.02,
                bead_radius_um=R_um, sigma_radius_um=0.03)


def naive(env):
    return passive(env, faxen=False, kind="lorentzian", fmin=10)
