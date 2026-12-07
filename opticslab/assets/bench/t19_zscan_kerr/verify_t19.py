"""T19 physics verification (reproduce-before-accept) → verify_t19.json. References: Sheik-Bahae, Said, Wei, Hagan,
Van Stryland, IEEE JQE 26, 760 (1990) [SB90].
V1 pure Kerr, small aperture, small phase: peak–valley separation Δz_pv = 1.7 z0 (SB90 eq. 24: ≈ 1.7 z0)
V2 ΔT_pv = 0.406 (1 − S)^0.25 |⟨Δφ0⟩|, ⟨Δφ0⟩ = Δφ0/√2 for Gaussian pulses (SB90 eqs. 25, 29), within 5 %
V3 positive n2: pre-focal valley, post-focal peak (self-focusing)
V4 open aperture with 2PA = SB90 eq. 41 (temporal Gaussian) evaluated by zscan_tools, to 2e-3
V5 linear transmission = (1 − R)² e^{−αL}
V6 sample out: far-field aperture transmittance S = 1 − exp(−2 a²/w_a²), w_a = λ d/(π w0)  (Fresnel–Hankel numerics), 1e-3
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, math, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import env_t19 as E, zscan_tools as Z   # noqa: E402

R = {}
e = E.T19Env(2); h = e.h; h["beta"] = 1e-14; h["bg_amp"] = 0; h["bg_ripple"] = 0
w0 = h["w0_um"]; z0 = math.pi * (w0 * 1e-4) ** 2 / E.LAM_CM * 10; zf = h["zf_mm"]; Le = E.leff_cm(h)
dphi0 = 0.1; I = dphi0 / (E.K * h["n2"] * Le); Eu = I / E.i0_inside(h, 1.0, 0)
ap = 0.5
zs = np.linspace(zf - 4 * z0, zf + 4 * z0, 401)
lin = np.array([e.signals(z, 1e-9, ap) for z in zs]); nl = np.array([e.signals(z, Eu, ap) for z in zs])
T = (nl[:, 1] / Eu) / (lin[:, 1] / 1e-9)
S = e.signals(30, 1e-9, ap)[1] / e.signals(30, 1e-9, 40)[1]
ip, iv = int(np.argmax(T)), int(np.argmin(T))
R["V1_dz_pv"] = dict(ratio=abs(zs[ip] - zs[iv]) / z0, ok=abs(abs(zs[ip] - zs[iv]) / z0 - 1.7) < 0.06)
pred = 0.406 * (1 - S) ** 0.25 * dphi0 / math.sqrt(2)
R["V2_dT_pv"] = dict(measured=float(T.max() - T.min()), predicted=pred, S=S, ok=abs((T.max() - T.min()) / pred - 1) < 0.05)
R["V3_prefocal_valley"] = dict(z_valley=float(zs[iv] - zf), z_peak=float(zs[ip] - zf), ok=zs[iv] < zf < zs[ip])
e2 = E.T19Env(3); h2 = e2.h; q0 = 0.6; I2 = q0 / (h2["beta"] * E.leff_cm(h2)); Eu2 = I2 / E.i0_inside(h2, 1.0, 0)
z02 = math.pi * (h2["w0_um"] * 1e-4) ** 2 / E.LAM_CM * 10; zz = np.linspace(h2["zf_mm"] - 5 * z02, h2["zf_mm"] + 5 * z02, 41)
To = np.array([e2.signals(z, Eu2, 40)[0] / Eu2 / (e2.signals(z, 1e-9, 40)[0] / 1e-9) for z in zz])
x = (zz - h2["zf_mm"]) / z02; Tp = Z._open_gauss(q0 / (1 + x ** 2))
R["V4_open_2pa"] = dict(max_err=float(np.abs(To - Tp).max()), ok=float(np.abs(To - Tp).max()) < 2e-3)
o, _ = e2.signals(30, 1e-9, 40); Tl = o / 1e-9; Tp = (1 - E.fresnel_R(h2["n0"])) ** 2 * math.exp(-h2["alpha"] * E.L_MM / 10)
R["V5_linear"] = dict(measured=Tl, predicted=Tp, ok=abs(Tl / Tp - 1) < 1e-6)
e3 = E.T19Env(4); e3.sample = False; zf3 = e3.h["zf_mm"]; w0c = e3.h["w0_um"] * 1e-4
errs = []
for a_mm in (2.0, 6.0, 12.0):
    Sm = e3.signals(zf3, 1e-9, a_mm)[1] / 1e-9; d = E.D_AP_MM / 10; wa = E.LAM_CM * d / (math.pi * w0c)
    errs.append(abs(Sm - (1 - math.exp(-2 * (a_mm / 20) ** 2 / wa ** 2))))
R["V6_far_field_S"] = dict(max_err=max(errs), ok=max(errs) < 1e-3)
R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict))
json.dump(R, open(os.path.join(HERE, "verify_t19.json"), "w"), indent=1, default=float)
for k, v in R.items():
    print(k, v)
