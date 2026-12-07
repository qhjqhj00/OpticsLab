"""GPU studies. Usage: python studies.py <study> [--quick]. Results -> results/<study>.json (+ .npz spectra).

cross     v2: crossing angle × beam radius -> whole-beam vs on-axis SFG width (2D x-t)
mis       v2: one-axis misalignment scans of G1/G2/roof (3D x-y-t)
mc        v2: Monte Carlo of all misalignments together (3D)
courtney  Courtney layout as built vs arm B re-angled, crossing × beam radius (2D)
pft       Courtney: rotate each compressor's G2 to tilt the pulse fronts toward each other (2D)
bbo       v2: BBO thickness and phase-matching angle detuning (2D)
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import field as F          # noqa: E402
import sim as M            # noqa: E402
import disp as D           # noqa: E402
from bbo import BBO        # noqa: E402
from rays import Compressor  # noqa: E402

QUICK = "--quick" in sys.argv
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
AX = {"vert": (0, 0, 1.0), "perp": (1.0, 0, 0), "normal": (0, 1.0, 0)}   # rotation axes (world) at a grating
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def grid(three_d=False, nt=2048, dt=6.0):
    if QUICK:
        return F.Grid(nx=256, dx=0.08, ny=16 if three_d else 1, dy=1.2, nt=min(nt, 1024), dt=dt)
    if three_d and nt > 4096:     # Courtney 3D: 256 × 32 × 8192 fits beside the render jobs (512 × 32 OOMed); fine for ≤ 0.5° tilts
        return F.Grid(nx=256, dx=0.08, ny=32, dy=0.6, nt=nt, dt=dt)
    return F.Grid(nx=512, dx=0.04, ny=64 if three_d else 1, dy=0.3, nt=nt, dt=dt)


def v2_arms(g, w_mm=3.0, comp=None):
    zA, zB = M.v2_distances()
    E0 = F.beam(g, M.W0, w_mm, 40.0)
    comp = comp or Compressor(300, 35.0, 46.5)
    A = F.phase(g, M.arm_compressor(g, E0, comp, zA), D.glass("FS", 3.4), M.W0)
    B = M.arm_phase(g, E0, D.glass("SF11", 46.0), zB)
    return A, B


def metrics(g, Cf, nu):
    I = (Cf.abs() ** 2).double()
    S = I.sum(dim=(0, 1)).cpu().numpy()
    Sc = I[g.nx // 2, g.ny // 2].cpu().numpy()
    Ix = I.sum(dim=1).cpu().numpy()
    cen = (Ix * nu).sum(1) / (Ix.sum(1) + 1e-30)
    xs = g.x.cpu().numpy()
    m = Ix.sum(1) > 0.05 * Ix.sum(1).max()
    slope = float(np.polyfit(xs[m], cen[m], 1)[0]) if m.sum() > 3 else float("nan")
    return dict(fwhm=float(M.fwhm(nu, S)), fwhm_axis=float(M.fwhm(nu, Sc)), energy=float(S.sum()), peak=float(S.max()),
                slope_cm_per_mm=slope), S


def run_mix(g, A, B, cross, delays, crystal):
    nu = g.W.cpu().numpy() / (2 * math.pi * M.C_CM_FS)
    A = F.tilt(g, A, M.W0, math.radians(cross / 2))
    B = F.tilt(g, B, M.W0, -math.radians(cross / 2))
    best = None
    for d in delays:
        Cf = crystal.run(A, B * torch.exp(-1j * g.OM * d).to(F.CT) if d else B)
        r, S = metrics(g, Cf, nu)
        r["delay"] = float(d)
        if best is None or r["peak"] > best[0]["peak"]:
            best = (r, S)
    return best[0], best[1], nu


def save(name, res, spectra=None):
    json.dump(dict(study=name, quick=QUICK, gpu=torch.cuda.get_device_name(0), seconds=time.time() - T0, results=res),
              open(os.path.join(OUT, name + ".json"), "w"), indent=1, default=float)
    if spectra:
        np.savez_compressed(os.path.join(OUT, name + ".npz"), **spectra)
    log("saved", name)


def st_cross():
    res, sp = [], {}
    g = grid()
    X = BBO(g, M.W0, 1.0, 10 if QUICK else 40)
    for w in ([1.0, 3.0] if QUICK else [0.5, 1.0, 2.0, 3.0, 4.0]):
        A, B = v2_arms(g, w)
        for cross in ([0.0, 1.0] if QUICK else [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]):
            r, S, nu = run_mix(g, A, B, cross, np.arange(-60, 61, 20.0), X)
            r.update(w=w, cross=cross)
            res.append(r)
            sp[f"w{w}_c{cross}"] = S
            log("cross", w, cross, round(r["fwhm"], 1), round(r["fwhm_axis"], 1))
    sp["nu"] = nu
    save("cross", res, sp)


GEO = "courtney" if "--courtney" in sys.argv else "v2"


def base_comp():
    return Compressor(1500, 51.3, 305.0 - 28.0) if GEO == "courtney" else Compressor(300, 35.0, 46.5)


def arms_for(g, comp):
    if GEO == "courtney":
        return courtney_arms(g, compA=comp)
    return v2_arms(g, 3.0, comp)


def misaligned(which, axis, ang):
    c = base_comp()
    if which == "roof":
        c.roof_tilt(AX[axis], ang)
    else:
        c.tilt(which, AX[axis], ang)
    return c


def st_mis(cross=0.25):
    g = grid(three_d=True, **({"nt": 8192} if GEO == "courtney" else {}))
    X = BBO(g, M.W0, 1.0, 10 if QUICK else 40)
    res = []
    angs = [0.0, 0.5e-3] if QUICK else ([0.0, 0.2e-3, 1e-3, 2e-3] if GEO == "courtney" else [0.0, 0.05e-3, 0.1e-3, 0.2e-3, 0.5e-3, 1e-3, 2e-3])
    combos = [("G2", "vert"), ("G2", "perp"), ("G2", "normal"), ("G1", "normal"), ("roof", "vert"), ("roof", "perp")]
    for which, axis in combos[:2] if QUICK else combos:
        for a in angs:
            comp = misaligned(which, axis, a)
            w = M.W0 + g.W.cpu().numpy()
            x0, y0, ax, ay, phi, ok = comp.transfer(w)
            i0 = np.argmin(np.abs(g.W.cpu().numpy()))
            dw = 0.0347                  # half the 40 fs FWHM bandwidth (rad/fs)
            j1, j2 = np.argmin(np.abs(g.W.cpu().numpy() + dw)), np.argmin(np.abs(g.W.cpu().numpy() - dw))
            A, B = arms_for(g, comp)
            r, S, nu = run_mix(g, A, B, cross, DELAYS[GEO], X)
            r.update(which=which, axis=axis, ang_mrad=a * 1e3,
                     out_dx_mm=float(x0[j2] - x0[j1]), out_dy_mm=float(y0[j2] - y0[j1]),
                     ang_disp_x_urad=float((ax[j2] - ax[j1]) * 1e6), ang_disp_y_urad=float((ay[j2] - ay[j1]) * 1e6),
                     pointing_x_mrad=float(ax[i0] * 1e3), pointing_y_mrad=float(ay[i0] * 1e3))
            res.append(r)
            log("mis", which, axis, a, round(r["fwhm"], 1), round(r["energy"], 4), round(r["ang_disp_x_urad"], 1), round(r["ang_disp_y_urad"], 1))
    save("mis_" + GEO, res)


def st_mc(n=None, sig_g=0.2e-3, sig_roof=0.5e-3, cross=0.25):
    """2D (x, t): the one-axis 3D scans (st_mis) show out-of-plane errors cancel in the double pass to µm / µrad,
    so the Monte Carlo keeps only the in-plane consequences, with many more samples."""
    g = grid(three_d=False, **({"nt": 8192} if GEO == "courtney" else {}))
    X = BBO(g, M.W0, 1.0, 10 if QUICK else 40)
    rng = np.random.default_rng(11)
    n = n or (4 if QUICK else 1000)
    res = []
    for i in range(n):
        c = base_comp()
        dv = {}
        for which in ("G1", "G2"):
            for axis in ("vert", "perp", "normal"):
                a = rng.normal(0, sig_g)
                dv[f"{which}_{axis}"] = a
                c.tilt(which, AX[axis], a)
        for axis in ("vert", "perp"):
            a = rng.normal(0, sig_roof)
            dv[f"roof_{axis}"] = a
            c.roof_tilt(AX[axis], a)
        A, B = arms_for(g, c)
        r, S, nu = run_mix(g, A, B, cross, DELAYS[GEO], X)
        r.update(dv)
        res.append(r)
        if i % 20 == 0:
            log("mc", i, round(r["fwhm"], 1), round(r["energy"], 4))
            save("mc_" + GEO, res)
    save("mc_" + GEO, res)


DELAYS = {"v2": np.arange(-40, 41, 20.0), "courtney": np.arange(-300, 301, 100.0)}


def courtney_arms(g, delta=28.0, alphaB=None, LB=None, w_mm=3.0, z=4000.0, rotA=0.0, rotB=0.0, compA=None):
    a0, L = 51.3, 305.0      # α as in deep/courtney.py (the fix was solved for this value)
    E0 = F.beam(g, M.W0, w_mm, 40.0)
    E0 = F.phase(g, E0, lambda w: -D.treacy(1500, a0, L)(w), M.W0)       # stretched amplifier output
    cA = compA or Compressor(1500, a0, L - delta)
    cB = Compressor(1500, alphaB or a0, LB or (L + delta))
    if rotA:
        cA.tilt("G2", AX["vert"], rotA)
    if rotB:
        cB.tilt("G2", AX["vert"], rotB)
    return M.arm_compressor(g, E0, cA, z), M.arm_compressor(g, E0, cB, z)


def st_courtney():
    g = grid(nt=8192, dt=6.0)
    X = BBO(g, M.W0, 1.0, 10 if QUICK else 40)
    fix = json.load(open(os.path.join(HERE, "courtney_fix.json")))
    res, sp = [], {}
    for case, kw in (("built", {}), ("fix", dict(alphaB=fix["alpha_B"], LB=fix["L_B"]))):
        for w in ([3.0] if QUICK else [1.0, 2.0, 3.0]):
            A, B = courtney_arms(g, w_mm=w, **kw)
            for cross in ([0.0, 1.0] if QUICK else [0.0, 0.25, 1.0]):
                r, S, nu = run_mix(g, A, B, cross, np.arange(-400, 401, 100.0), X)
                r.update(case=case, w=w, cross=cross)
                res.append(r)
                sp[f"{case}_w{w}_c{cross}"] = S
                log("courtney", case, w, cross, round(r["fwhm"], 2), round(r["fwhm_axis"], 2), round(r["peak"], 3))
    sp["nu"] = nu
    save("courtney", res, sp)


def st_pft(cross=1.0):
    g = grid(nt=8192, dt=6.0)
    X = BBO(g, M.W0, 1.0, 10 if QUICK else 40)
    fix = json.load(open(os.path.join(HERE, "courtney_fix.json")))
    res = []
    rots = [0.0, 2e-3] if QUICK else [-8e-3, -5e-3, -3e-3, -2e-3, -1e-3, 0.0, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3]
    for case, kw in (("built", {}), ("fix", dict(alphaB=fix["alpha_B"], LB=fix["L_B"]))):
        for r_ in rots:
            A, B = courtney_arms(g, rotA=r_, rotB=-r_, **kw)
            r, S, nu = run_mix(g, A, B, cross, np.arange(-400, 401, 100.0), X)
            r.update(case=case, rot_mrad=r_ * 1e3, cross=cross)
            res.append(r)
            log("pft", case, r_, round(r["fwhm"], 2), round(r["fwhm_axis"], 2), round(r["slope_cm_per_mm"], 3))
    save("pft", res)


def st_fixtol(cross=0.25):
    """Courtney fix: how precisely must arm B's separation and incidence be set (re-tuning nothing else)."""
    g = grid(nt=8192, dt=6.0)
    X = BBO(g, M.W0, 1.0, 10 if QUICK else 40)
    fix = json.load(open(os.path.join(HERE, "courtney_fix.json")))
    res = []
    for dL in ([0.0, 0.2] if QUICK else [-1.0, -0.5, -0.2, -0.1, 0.0, 0.1, 0.2, 0.5, 1.0]):
        A, B = courtney_arms(g, alphaB=fix["alpha_B"], LB=fix["L_B"] + dL)
        r, S, nu = run_mix(g, A, B, cross, np.arange(-300, 301, 50.0), X)
        r.update(param="L_B", d=dL)
        res.append(r)
        log("fixtol L", dL, round(r["fwhm"], 2), round(r["peak"], 4))
    for da in ([0.05] if QUICK else [-0.2, -0.1, -0.05, 0.05, 0.1, 0.2]):
        # re-tune L_B for GDD (what you would do on the spectrometer), keep the wrong angle
        aB = fix["alpha_B"] + da
        w0 = M.W0
        a0 = 51.3
        gA = D.taylor(D.treacy(1500, a0, 1.0), w0)["GDD"]
        LB = (gA * 28.0 + gA * 305.0) / D.taylor(D.treacy(1500, aB, 1.0), w0)["GDD"]
        A, B = courtney_arms(g, alphaB=aB, LB=LB)
        r, S, nu = run_mix(g, A, B, cross, np.arange(-300, 301, 50.0), X)
        r.update(param="alpha_B", d=da, L_B=LB)
        res.append(r)
        log("fixtol a", da, round(LB, 2), round(r["fwhm"], 2), round(r["peak"], 4))
    save("fixtol", res)


def st_bbo(cross=0.25):
    g = grid()
    A, B = v2_arms(g, 3.0)
    res = []
    th0 = BBO(g, M.W0, 1.0, 4).th
    for L in ([1.0] if QUICK else [0.3, 1.0, 2.0, 4.0]):
        for dth in ([0.0, 1e-3] if QUICK else [-4e-3, -2e-3, -1e-3, 0.0, 1e-3, 2e-3, 4e-3]):
            X = BBO(g, M.W0, L, max(10, int(40 * L)), theta_c=th0 + dth)
            r, S, nu = run_mix(g, A, B, cross, np.arange(-40, 41, 20.0), X)
            r.update(L=L, dtheta_mrad=dth * 1e3)
            res.append(r)
            log("bbo", L, dth, round(r["fwhm"], 1), round(r["energy"], 4))
    save("bbo", res)


if __name__ == "__main__":
    {"fixtol": st_fixtol, "cross": st_cross, "mis": st_mis, "mc": st_mc, "courtney": st_courtney, "pft": st_pft, "bbo": st_bbo}[sys.argv[1]]()
