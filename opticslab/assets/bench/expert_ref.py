"""Reference data for one instance from the TUNED expert layout (dist_<seed>.json tuned_dG): commanded layout (H2 hint),
per-arm energy (energy rule), arm lengths and group-delay spans (W-boundary screening). → expert_ref_<seed>.json,
and expert_energy_<seed>.json / expert_layout_<seed>.json in the formats the harness reads."""
import json, math, os, sys
import numpy as np
import distributions as DI, simchain as S, score as SC

s = int(sys.argv[1])
d = json.load(open(f"dist_{s}.json"))
env = DI.build(s, float(d.get("tuned_dG", 0.0))); DI.finalize(env)
src = env._source()
arms, _ = S.trace_spectrum(env.elements(), src, n=21)
arm_rows = []
for sig, smp, fr in S.merged_arms(arms, src, "X"):
    f = S.field_from_samples(src, smp)
    arm_rows.append(dict(sig=list(sig), frac=fr, fwhm_ps=S.fwhm(S.T, np.abs(f[0]) ** 2) / 1e3, gd_span_ps=f[5] / 1e3))
rows = []
for k, e in env.els.items():
    req = e.get("requested", {})
    rows.append(dict(id=k, item=e["item"], x=round(req.get("x", e["x"]), 1), y=round(req.get("y", e["y"]), 1),
                     normal_deg=round(e.get("requested_normal", math.degrees(e["normal"])), 3),
                     settings={a: b for a, b in e["params"].items() if a in ("tilt_deg", "order")}))
energy = SC.arm_energies(env, "X")
json.dump(dict(seed=s, arm_energy=energy, arms=arm_rows), open(f"expert_ref_{s}.json", "w"), indent=1, default=float)
if "--screen-only" not in sys.argv:         # pilot seeds keep the references their runs were scored with
    json.dump(dict(seed=s, arm_energy=energy, source="expert_ref (tuned)"), open(f"expert_energy_{s}.json", "w"), default=float)
    json.dump(dict(seed=s, port=env.port, optics=rows), open(f"expert_layout_{s}.json", "w"), indent=1, default=float)
print(s, energy, [(round(a["fwhm_ps"], 1), round(a["gd_span_ps"], 1)) for a in arm_rows], flush=True)
