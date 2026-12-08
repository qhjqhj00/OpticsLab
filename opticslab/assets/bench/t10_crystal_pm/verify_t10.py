"""T10 physics verification (run: python verify_t10.py; all checks must pass)."""
import json, math, os, sys
import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # np.trapezoid is numpy >= 2.0 only
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import env_t10 as E   # noqa: E402

res = []
def check(name, ok, detail):
    res.append((name, bool(ok), detail)); print(("PASS " if ok else "FAIL ") + name + ": " + detail)

# V1–V3: literature values for BBO type-I (ooe) SHG (Nikogosyan, Nonlinear Optical Crystals, Springer 2005;
# Eimerl et al. 1987): θ_pm(1064) = 22.8°, θ_pm(800) ≈ 29.2°, walk-off(1064) = 3.19°
p1064, p800 = E.pm_angle_deg(1064), E.pm_angle_deg(800)
check("V1 PM angle 1064 nm", abs(p1064 - 22.8) <= 0.15, f"{p1064:.3f}° vs 22.8°")
check("V2 PM angle 800 nm", abs(p800 - 29.2) <= 0.3, f"{p800:.3f}° vs ≈29.2°")
rho = E.walkoff_deg(p1064, 1064)
check("V3 walk-off 1064 nm", abs(abs(rho) - 3.19) <= 0.1, f"{abs(rho):.3f}° vs 3.19°")

# V4: sinc² law vs numerical integration of the undepleted coupled-wave equation dA2/dz = exp(iΔk z)
L = 0.8; dks = np.linspace(-20, 20, 81); z = np.linspace(0, L, 20001)
num = [abs(_trapezoid(np.exp(1j * dk * z), z)) ** 2 for dk in dks]
ana = [L ** 2 * (np.sinc(dk * L / 2 / np.pi)) ** 2 for dk in dks]
err = max(abs(a - b) for a, b in zip(num, ana)) / L ** 2
check("V4 sinc² vs coupled-wave integral", err < 1e-6, f"max rel err {err:.1e}")

# V5: plane-wave limit — averaging over the Gaussian beam's angular spectrum broadens the angular tuning curve < 1 %
h = dict(theta_c_deg=E.pm_angle_deg(800), L_mm=1.0, alpha0_deg=0.0, s=1.0)
a = np.linspace(-0.6, 0.6, 601)
pw = np.array([E.shg_power(800, x, h) for x in a])
div = math.degrees(800e-6 / (math.pi * E.W_MM))            # external 1/e² half-angle divergence (deg)
ks = np.linspace(-2.5, 2.5, 41) * div / 2; wk = np.exp(-2 * (ks / div) ** 2)
avg = np.array([sum(w * E.shg_power(800, x + k, h) for k, w in zip(ks, wk)) / wk.sum() for x in a])
fw = lambda y: float(np.ptp(a[y >= y.max() / 2]))
check("V5 plane-wave limit", abs(fw(avg) / fw(pw) - 1) < 0.01, f"width ratio {fw(avg) / fw(pw):.5f}")

# V6: Fresnel normal incidence
n = E.n_true("o", 800)
check("V6 Fresnel normal incidence", abs(E._fresnel_s(0.0, n) - (1 - ((n - 1) / (n + 1)) ** 2)) < 1e-12, f"n_o={n:.5f}")

# V7: external ↔ internal angle (Snell) round trip through the expert's inverse
import expert_t10 as X
th_int = E.pm_angle_deg(900) ; st = X._stage_for(th_int, 25.0, -1.0, 1.3, 900)
back = 25.0 + (-1.0) * math.degrees(X._psi(st, 1.3, 900))
check("V7 Snell inverse", abs(back - th_int) < 1e-9, f"{back:.9f} vs {th_int:.9f}")

# V8: catalog (Tamošauskas) vs world (Eimerl) model mismatch — documented, bounded
d = {lam: E.pm_angle_deg(lam, E.n_cat) - E.pm_angle_deg(lam) for lam in (720, 800, 900, 980, 1030, 1050)}
check("V8 catalog mismatch bounded", max(abs(v) for v in d.values()) < 0.25,
      ", ".join(f"{k}:{v:+.3f}°" for k, v in d.items()))

# V9: validity for the frozen seeds
p = os.path.join(HERE, "formal_seeds_t10.txt")
seeds = [int(s) for s in open(p).read().split()] if os.path.exists(p) else list(range(1001, 1026))
bad = {s: E.validity(E.draw_hidden(s)) for s in seeds}
check("V9 validity (formal seeds)", not any(bad.values()), f"{len(seeds)} seeds")

print(f"{sum(r[1] for r in res)}/{len(res)} checks pass")
json.dump([dict(name=a, ok=b, detail=c) for a, b, c in res], open(os.path.join(HERE, "verify_t10.json"), "w"), indent=1)
sys.exit(0 if all(r[1] for r in res) else 1)
