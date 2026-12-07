"""Pass-threshold analysis (blocking item 0). Threshold per instance = k × tuned anchor (main protocol drift_small).
Reports, for each k: pass rate of the tuned anchor (must be 100 %), variant (i) untuned (diagnostic only), variant (ii)
prior-nominal (the real pure-calculation baseline, target ≈ 0), naive; and the tuning window (range of dG that passes)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D = {s: json.load(open(os.path.join(HERE, f"dist_{s}.json"))) for s in range(1, 9)}
B = {s: json.load(open(os.path.join(HERE, f"bp_{s}.json"))) for s in range(1, 9)}
def ok(x): return x is not None and x == x
seeds = [s for s in D if ok(D[s].get("tuned"))]
print("seed  tuned  (i)untuned ratio  (ii)prior   naive   valid scan pts")
for s in seeds:
    d = D[s]; nvalid = sum(1 for r in d["scan"] if ok(r[1]))
    print(f"{s:>4} {d['tuned']:6.2f} {d['untuned']:8.2f} {d['untuned'] / d['tuned']:6.2f}  "
          f"{(B[s]['width'] if ok(B[s]['width']) else float('nan')):8.2f}  {d['naive']:7.2f}   {nvalid}/{len(d['scan'])}")
out = {}
for subset_name, subset in (("all 8", seeds), ("without seed 5", [s for s in seeds if s != 5])):
    print(f"\n[{subset_name}]  k : tuned / (i) untuned / (ii) prior / naive pass rate ; min tuning window (mm of dG)")
    for k in (1.1, 1.2, 1.3, 1.5, 2.0, 3.0):
        t = u = p = n = 0; wins = []
        for s in subset:
            d = D[s]; thr = k * d["tuned"]
            t += d["tuned"] <= thr; u += ok(d["untuned"]) and d["untuned"] <= thr
            p += ok(B[s]["width"]) and B[s]["width"] <= thr; n += d["naive"] <= thr
            g = [r[0] for r in d["scan"] if ok(r[1]) and r[1] <= thr]
            wins.append((max(g) - min(g)) if g else 0.0)
        N = len(subset)
        print(f"  {k:3.1f} : {t}/{N}  {u}/{N}  {p}/{N}  {n}/{N} ; window min {min(wins):.1f} median {np.median(wins):.1f}")
        out[f"{subset_name}|{k}"] = dict(tuned=t, untuned=u, prior=p, naive=n, N=N, win_min=min(wins), win_med=float(np.median(wins)))
json.dump(out, open(os.path.join(HERE, "thresholds.json"), "w"), indent=1)
