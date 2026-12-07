"""T20 physics verification (reproduce-before-accept) → verify_t20.json
V1 the spectral-synthesis record agrees with a direct time-domain OU + filter simulation (16× oversampled, exact-step
   filter) and with the closed-form PSD: block PSD ratios within 3 % in every decade band
V2 closed-form alias sum = direct summation (|n| ≤ 2·10⁶, vectorised) to 1e-6
V3 Faxén parallel series (coefficients 9/16, 1/8, 45/256, 1/16; Schäffer et al., Langmuir 23, 3654 (2007)): at h/R = 2
   the factor is 1/0.7214355 = 1.38612; first-order (Lorentz) limit 1 + 9R/(16h) at h/R = 1000 to 1e-6
V4 active calibration: spike excess power = (βA)² |H(fd)|² / (2(1 + fc²/fd²)) recovered by psd_tools.spike to 3 %
V5 equipartition: with no parasitic filter (α = 1) the variance of V/β = kT/κ to 2 %
V6 water viscosity (Vogel) at 298.15 K: 0.890 mPa·s (IAPWS 2008: 0.8900)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, math, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import env_t20 as E, psd_tools as P   # noqa: E402

R = {}
fs = 65536.0
e = E.T20Env(3); h = e.h; e.touch_surface(); e.move_z(h["z_touch"] + 10)
ra = e.record(20, fs)["volts"]; rb = e.record_timedomain(20, fs, 16)
fa, Pa, _ = P.psd(ra, fs, 40); fb, Pb, _ = P.psd(rb, fs, 40); Pt = e.spectrum_one_sided(fa, fs) + 2 * h["noise_V"] ** 2 / fs
Pb = Pb + 2 * h["noise_V"] ** 2 / fs                 # the time-domain check has no electronic noise
bands = []
for lo, hi in ((30, 300), (300, 3000), (3000, 30000)):
    m = (fa >= lo) & (fa < hi); bands.append(((Pa[m] / Pt[m]).mean(), (Pb[m] / Pt[m]).mean()))
R["V1_synthesis_vs_timedomain"] = dict(bands=bands, ok=all(abs(a - 1) < 0.03 and abs(b - 1) < 0.03 for a, b in bands))
f = np.array([10.0, 1000.0, 20000.0, 32000.0]); a = 800.0
nn = np.arange(-2_000_000, 2_000_001, dtype=float)
direct = np.array([np.sum(1 / (a ** 2 + (x + nn * fs) ** 2)) for x in f])
R["V2_alias_closed_form"] = dict(max_rel=float(np.abs(P.alias_sum(a, f, fs) / direct - 1).max()),
                                 ok=float(np.abs(P.alias_sum(a, f, fs) / direct - 1).max()) < 1e-6)
fx = E.faxen_par(1.0, 2.0); f100 = E.faxen_par(1.0, 1000.0)
R["V3_faxen"] = dict(factor_h2R=fx, factor_h1000R=f100, ok=abs(fx - 1 / 0.7214355) < 1e-6 and abs(f100 - (1 + 9 / 16000)) < 1e-6)
e4 = E.T20Env(5); h4 = e4.h; e4.touch_surface(); e4.move_z(h4["z_touch"] + 20); A, fd = 200.0, 32.0
e4.set_drive(A, fd); r = e4.record(30, fs)["volts"]; f4, P4, _ = P.psd(r, fs, 30)
ft = P.fit(f4, P4, "aliased_diode", fs, 30, 30000, [(fd - 1.5, fd + 1.5)], 30); sp = P.spike(f4, P4, fd, ft, fs, 1)
tr = e4.truth(); Hd = abs(e4._H(fd)) ** 2
pred = (tr["beta_V_um"] * 1e6 * A * 1e-9) ** 2 * Hd / (2 * (1 + tr["fc"] ** 2 / fd ** 2))
R["V4_drive_spike"] = dict(measured=sp["excess_power_V2"], predicted=pred, ok=abs(sp["excess_power_V2"] / pred - 1) < 0.03)
e5 = E.T20Env(6); e5.h["alpha_diode"] = 1.0; e5.h["noise_V"] = 0.0; e5.touch_surface(); e5.move_z(e5.h["z_touch"] + 15)
v = e5.record(30, fs)["volts"] / (e5.beta_det() * 1e6)
var_pred = E.KB * e5.h["T_K"] / e5.kappa()
R["V5_equipartition"] = dict(ratio=float(v.var() / var_pred), ok=abs(v.var() / var_pred - 1) < 0.02)
eta = E.eta_water(298.15) * 1e3; R["V6_viscosity"] = dict(mPa_s=eta, ok=abs(eta - 0.8900) < 0.003)
R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict))
json.dump(R, open(os.path.join(HERE, "verify_t20.json"), "w"), indent=1, default=float)
for k, v in R.items():
    print(k, v)
