import sys, copy, math, json
import numpy as np
sys.path.insert(0, 't4_diag'); import t4, simchain as S, score as SC
seed = int(sys.argv[1]); env = t4.commissioned(seed)
def pw(e):
    try:
        src, fs = t4._fields(e)
        if len(fs) != 2: return (len(fs), None)
        cr = [x for x in e.elements() if x.id == "X"][0]
        nu, Sp = S.sfg_spectrum(fs[0], fs[1], src, cr)
        return (round(Sp.sum(), 12), round(S.fwhm_envelope(nu, Sp), 2), [round(x, 3) for x in SC.arm_energies(e, "X")])
    except Exception as ex:
        return str(ex)[:60]
p0 = pw(env); print("base", p0, "arm ps", [round(S.fwhm(S.T, abs(f[0])**2)/1e3,1) for f in t4._fields(env)[1]])
for d in (1, 2, 3, 5, 8):
    e = copy.deepcopy(env)
    for m in ("U1", "U2"): e.els[m]["y"] += d
    print("delay", d, "mm", pw(e))
for pk in ("PA", "PB"):
    for ang in (0, 90):
        for d in (2, 4, 6, 8):
            e = copy.deepcopy(env); t = np.array([math.cos(e.els[pk]["normal"] + math.radians(ang)), math.sin(e.els[pk]["normal"] + math.radians(ang))])
            e.els[pk]["x"] += d * t[0]; e.els[pk]["y"] += d * t[1]
            print(pk, "dir", ang, d, pw(e))
