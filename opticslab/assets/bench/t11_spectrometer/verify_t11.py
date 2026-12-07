"""T11 physics verification (python verify_t11.py; all checks must pass)."""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import env_t11 as E   # noqa: E402

res = []
def check(name, ok, detail):
    res.append((name, bool(ok), detail)); print(("PASS " if ok else "FAIL ") + name + ": " + detail)

env = E.T11Env(1101)
# V1 reciprocal linear dispersion = numerical derivative of the grating equation at fixed incidence (Czerny–Turner)
K = math.radians(env.h["K_deg"]); lam, m = 700.0, 1
phi = math.asin(m * lam / (2 * E.D_NM * math.cos(K))); alpha, beta = phi - K, phi + K
dx = 1e-3   # mm at the exit focal plane → dβ = dx / f
lam2 = E.D_NM * (math.sin(alpha) + math.sin(beta + dx / E.F_MM)) / m
check("V1 dispersion vs grating equation", abs((lam2 - lam) / dx - env.dispersion(lam, m)) < 1e-4 * env.dispersion(lam, m),
      f"{(lam2 - lam) / dx:.6f} vs {env.dispersion(lam, m):.6f} nm/mm")
# V2 closed-form trapezoid ⊗ Gaussian vs numerical convolution
a, b, sg, fw = 0.05, 0.03, 0.012, 0.04
x = np.linspace(-0.4, 0.4, 160001); dxx = x[1] - x[0]
ra = (np.abs(x) <= a / 2).astype(float); rb = (np.abs(x) <= b / 2).astype(float)
s = math.sqrt(sg ** 2 + (fw / 2.3548) ** 2); g = np.exp(-0.5 * (x / s) ** 2) / (s * math.sqrt(2 * math.pi))
num = np.convolve(np.convolve(ra, rb, "same") * dxx, g, "same") * dxx
xs = x[::40]; num = num[::40]
ana = np.array([E.T11Env._profile(t, a, b, sg, fw) for t in xs])
check("V2 slit ⊗ blur closed form", np.max(np.abs(num - ana)) < 2e-3 * ana.max(), f"max rel err {np.max(np.abs(num - ana)) / ana.max():.1e}")
# V3 NIST lines file (spot values) and air wavelengths
L = {el: dict((round(l, 4), i) for l, i in E.LAMPS[el]) for el in E.LAMPS}
check("V3 NIST lines", 546.0735 in L["Hg"] and 435.8328 in L["Hg"] and 703.2413 in L["Ne"] and 811.5311 in L["Ar"] and E.NIST["air"],
      E.NIST["urls"]["Hg"])
# V4 scalar blaze efficiency peaks at the blaze wavelength in each order
check("V4 blaze", abs(E.blaze_eff(1, 500) - 1) < 1e-12 and abs(E.blaze_eff(2, 250) - 1) < 1e-12 and E.blaze_eff(1, 900) < 1,
      f"η1(900)={E.blaze_eff(1, 900):.3f}")
# V5 line throughput saturates at min(w_in, w_out); a ghost appears at m·λ on the dial and vanishes behind a long-pass
e = E.T11Env(1101); e.lamp = "Hg"; d0 = 546.0735 - (e.centre(546.0735) - 546.0735); e.h["sigma_ab_nm"] = 1e-6
rates = []
for w in ((20, 20), (20, 200), (200, 20)):
    e.w_in, e.w_out = w; dd = np.linspace(d0 - 0.3, d0 + 0.3, 601); rates.append(max(e.rate(t) for t in dd))
check("V5 throughput ∝ min(slit) without blur", abs(rates[1] / rates[0] - 1) < 0.02 and abs(rates[2] / rates[1] - 1) < 1e-9,
      f"{[round(r) for r in rates]}")
e = E.T11Env(1101); e.lamp = "Hg"; e.w_in = e.w_out = 20
dg = 2 * 253.6517; dd = np.linspace(dg - 3, dg + 3, 3001); p1 = max(e.rate(t) for t in dd)
e.filter = "GG395"; p2 = max(e.rate(t) for t in dd)
check("V6 2nd-order ghost and order sorting", p1 > 1e4 and p2 < 100, f"Hg 253.65 nm in 2nd order: {p1:.0f}/s → {p2:.0f}/s with GG395")
# V7 frozen seeds: every sample line is inside the PMT range in the order where it appears on 500–900 nm
p = os.path.join(HERE, "formal_seeds_t11.txt")
seeds = [int(s) for s in open(p).read().split()]
ok = all(any(500 <= m * Ls["lam"] <= 900 for m in (1, 2)) for s in seeds for Ls in E.draw_hidden(s)["sample"])
check("V7 formal seeds: lines visible", ok, f"{len(seeds)} seeds")
print(f"{sum(r[1] for r in res)}/{len(res)} checks pass")
json.dump([dict(name=a, ok=b, detail=c) for a, b, c in res], open(os.path.join(HERE, "verify_t11.json"), "w"), indent=1)
sys.exit(0 if all(r[1] for r in res) else 1)
