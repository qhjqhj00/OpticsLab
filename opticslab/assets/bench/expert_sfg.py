"""Undrifted SFG peak of the tuned expert layout (reference for the scoring-v4 signal floor) → expert_sfg_<seed>.json.
Also prints the expert width under fwhm and fwhm_envelope (must agree: anchors unchanged by the v4 width fix)."""
import json, sys
import numpy as np
import distributions as DI, simchain as S
s = int(sys.argv[1]); d = json.load(open(f"dist_{s}.json"))
env = DI.build(s, float(d.get("tuned_dG", 0.0))); DI.finalize(env)
src = env._source(); arms, _ = S.trace_spectrum(env.elements(), src, n=21)
fs = [S.field_from_samples(src, smp) for _, smp, _ in S.merged_arms(arms, src, "X")]
cr = [e for e in env.elements() if e.id == "X"][0]
nu, Sp = S.sfg_spectrum(fs[0], fs[1], src, cr)
json.dump(dict(seed=s, sfg_peak=float(Sp.max()), fwhm=S.fwhm(nu, Sp), fwhm_envelope=S.fwhm_envelope(nu, Sp)), open(f"expert_sfg_{s}.json", "w"))
print(s, Sp.max(), S.fwhm(nu, Sp), S.fwhm_envelope(nu, Sp), d.get("tuned"), flush=True)
