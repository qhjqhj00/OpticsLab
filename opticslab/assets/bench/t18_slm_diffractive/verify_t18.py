"""T18 physics verification (reproduce-before-accept) → verify_t18.json
V1 binary phase grating, no crosstalk: |c0|² = cos²(Δφ/2), |c±1|² = (4/π²) sin²(Δφ/2)  (Goodman, Fourier Optics §4)
V2 N-level staircase blaze, no crosstalk: η1 = sinc²(1/N) (Swanson 1989, MIT LL TR-854): 0.9496 for N = 8
V3 Parseval: Σ_m |c_m|² = 1 (phase-only)
V4 half-wave plate at β rotates linear polarisation by 2β: P1 ∝ cos²(ψ0 + 2β)
V5 crosstalk → 0 recovers V2; crosstalk lowers η1 monotonically
V6 response φ(0) = 0, φ(255) = φ_max, monotone for 2000 drawn seeds
"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import env_t18 as E   # noqa: E402

R = {}
h = dict(E.draw_hidden(1)); h["xtalk_px"] = 1e-3
errs = []
for g in (40, 100, 160, 220):
    c = E.orders_of_pattern(h, [0] * 16 + [g] * 16, 3); d = float(E.phase_of_gray(h, g))
    errs += [abs(abs(c[0]) ** 2 - math.cos(d / 2) ** 2), abs(abs(c[1]) ** 2 - 4 / math.pi ** 2 * math.sin(d / 2) ** 2)]
R["V1_binary_grating"] = dict(max_err=max(errs), ok=max(errs) < 1e-3)
# exact staircase phases 2πk/N (bypass gray quantisation)
def stair(N, xt):
    hx = dict(h); hx["xtalk_px"] = xt
    ph = np.repeat(2 * math.pi * np.arange(N) / N, E.SUB); L = N * E.SUB; x = (np.arange(L) - L // 2) / E.SUB
    k = np.exp(-0.5 * (x / xt) ** 2); k /= k.sum()
    phs = np.real(np.fft.ifft(np.fft.fft(ph) * np.fft.fft(np.fft.ifftshift(k)))); c = np.fft.fft(np.exp(1j * phs)) / L
    return float(abs(c[1]) ** 2), float((abs(c) ** 2).sum())
e8, tot = stair(8, 1e-3)
R["V2_staircase_sinc2"] = dict(eta=e8, predicted=float(np.sinc(1 / 8) ** 2), ok=abs(e8 - np.sinc(1 / 8) ** 2) < 2e-3)
R["V3_parseval"] = dict(sum=tot, ok=abs(tot - 1) < 1e-9)
env = E.T18Env(2); env.display_binary(0, 128, 32); p = []
for b in (-20, 0, 20):
    env.rotate_hwp(b); p.append(env.powers()[1])
pred = [math.cos(math.radians(env.h["psi0_deg"] + 2 * b)) ** 2 for b in (-20, 0, 20)]
R["V4_hwp"] = dict(ratio=[x / y for x, y in zip(p, pred)], ok=float(np.ptp(np.array(p) / np.array(pred))) < 1e-9)
es = [stair(8, xt)[0] for xt in (1e-3, 0.2, 0.4, 0.6)]
R["V5_crosstalk"] = dict(eta=es, ok=bool(abs(es[0] - np.sinc(1 / 8) ** 2) < 2e-3 and all(np.diff(es) < 0)))
bad = 0
for s in range(2000):
    hs = E.draw_hidden(s); ph = E.phase_of_gray(hs, np.arange(256))
    bad += not (abs(ph[0]) < 1e-12 and abs(ph[-1] - hs["phi_max"]) < 1e-9 and np.all(np.diff(ph) > 0))
R["V6_response"] = dict(bad=bad, ok=bad == 0)
R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict))
json.dump(R, open(os.path.join(HERE, "verify_t18.json"), "w"), indent=1, default=float)
for k, v in R.items():
    print(k, v)
