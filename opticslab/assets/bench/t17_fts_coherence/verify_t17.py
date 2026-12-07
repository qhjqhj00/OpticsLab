"""T17 physics verification (reproduce-before-accept). → verify_t17.json
V1 Edlén standard air at 632.99 nm: n − 1 = 2.7653e-4 (Edlén 1966; Birch & Downs 1993 quote 2.7652e-4 for 15 °C std air)
V2 a monochromatic line, aligned point source: recovered wavenumber = σ n(σ)/n(σ_ref) to 1e-8 (reference-clock law)
V3 Jacquinot/misalignment shift: measured/true = ⟨cos θ⟩ = 1 − θ0²/2 − α²/4 (uniform disk), to 5 % of the shift
V4 Lorentzian line: fringe contrast ∝ exp(−π Γ |x| / c)
V5 two-mode beat: contrast revives at OPD x = 1/Δσ
V6 reference-clock Nyquist = 1/λ_ref = 15798 cm⁻¹; stage-clock Nyquist = 25000 cm⁻¹
V7 boxcar resolution: FWHM of an isolated line = 1.2067 / L (sinc), L = scanned OPD
"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import env_t17 as E, fts_tools as F   # noqa: E402

R = {}
n1 = float(E.n_air(1e7 / 632.99) - 1); R["V1_edlen_633"] = dict(n_minus_1=n1, ok=abs(n1 - 2.7653e-4) < 2e-7)


def env_line(sig=None, theta0=0.0, iris=0.5, gam=0.0, two=None):
    e = E.T17Env(1); e.h["theta0_mrad"] = theta0; e.iris = iris
    if two:
        e._components = lambda: (np.array(two), np.array([1.0, 1.0]), gam)
    else:
        e._components = lambda: (np.array([sig or E.SIG_CAL]), np.array([1.0]), gam)
    e.rng = np.random.default_rng(0)
    return e


def noiseless(e, z0, z1):
    keep = E.NOISE_REL; E.NOISE_REL = 0.0
    try:
        return e.scan(z0, z1)
    finally:
        E.NOISE_REL = keep


e = env_line(theta0=0.0, iris=0.5); e.iris = 0.5
e._ray_u = lambda: np.array([0.0])
r = noiseless(e, -12.5, 12.5); s, y, _ = F.spectrum(r["opd_cm"], r["signal"], "happ-genzel", 16)
pk = max(F.find_peaks(s, y, (E.SIG_CAL - 5, E.SIG_CAL + 5), 0.5), key=lambda p: p[1])[0]
expect = E.SIG_CAL * float(E.n_air(E.SIG_CAL)) / E.N_REF
R["V2_reference_clock"] = dict(rel=(pk - expect) / expect, ok=abs(pk - expect) / expect < 1e-8)

th0, iris = 6e-3, 2.0; e = env_line(theta0=6.0, iris=iris)
r = noiseless(e, -0.5, 0.5)       # short scan: the shift is a pure scale here
s, y, _ = F.spectrum(r["opd_cm"], r["signal"], "happ-genzel", 16)
pk = max(F.find_peaks(s, y, (E.SIG_CAL - 50, E.SIG_CAL + 50), 0.5), key=lambda p: p[1])[0]
meas = 1 - pk / expect; a = iris / 2 / E.F_COLL_MM; pred = th0 ** 2 / 2 + a ** 2 / 4
R["V3_jacquinot_shift"] = dict(measured=meas, predicted=pred, ok=abs(meas - pred) < 0.05 * pred)

gam = 300e6; e = env_line(gam=gam); e._ray_u = lambda: np.array([0.0])
x = np.array([0.0, 2.0, 4.0]); out = []
for x0 in x:
    xx = np.linspace(x0, x0 + 2e-4, 2000); I = e.interferogram(xx); out.append((I.max() - I.min()) / 2)
pred = np.exp(-math.pi * gam * x / 100 / E.C_MS)
R["V4_lorentz_decay"] = dict(measured=[o / out[0] for o in out], predicted=list(pred), ok=bool(np.allclose(np.array(out) / out[0], pred, rtol=2e-3)))

s1 = 12800.0; ds = 3.0; e = env_line(two=[s1, s1 + ds]); e._ray_u = lambda: np.array([0.0])
def vis(x0):
    xx = np.linspace(x0, x0 + 3e-4, 3000); I = e.interferogram(xx); return (I.max() - I.min()) / 2
v = [vis(0.0), vis(0.5 / ds), vis(1 / ds)]
R["V5_mode_beat_revival"] = dict(vis=v, ok=v[1] < 0.05 * v[0] and v[2] > 0.95 * v[0])

R["V6_nyquist"] = dict(reference=1 / (E.LAM_REF_VAC_NM * 1e-7), stage=1 / (2 * 2 * E.STAGE_STEP_UM * 1e-4),
                       ok=abs(1 / (E.LAM_REF_VAC_NM * 1e-7) - 15797.9) < 1 and abs(1 / (4 * E.STAGE_STEP_UM * 1e-4) - 25000) < 1e-6)

e = env_line(); e._ray_u = lambda: np.array([0.0]); r = noiseless(e, -2.0, 2.0)
s, y, _ = F.spectrum(r["opd_cm"], r["signal"], "boxcar", 16); L = r["opd_cm"].max() - r["opd_cm"].min()
m = (s > E.SIG_CAL - 3) & (s < E.SIG_CAL + 3); ss, yy = s[m], y[m]; half = yy.max() / 2; i = int(np.argmax(yy))
j0 = i
while yy[j0 - 1] >= half: j0 -= 1
j1 = i
while yy[j1 + 1] >= half: j1 += 1
xl = np.interp(half, [yy[j0 - 1], yy[j0]], [ss[j0 - 1], ss[j0]]); xr = np.interp(half, [yy[j1 + 1], yy[j1]], [ss[j1 + 1], ss[j1]])
fw = xr - xl
R["V7_boxcar_resolution"] = dict(fwhm=fw, predicted=1.2067 / L, ok=abs(fw - 1.2067 / L) < 0.03 * 1.2067 / L)

R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict))
json.dump(R, open(os.path.join(HERE, "verify_t17.json"), "w"), indent=1, default=float)
for k, v in R.items():
    print(k, v)
