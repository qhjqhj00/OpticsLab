"""Validation: aligned v2 in (x, t); compare to the 1D model (deep/arms.py style, exact phases)."""
import math, sys, os, time, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim as M, field as F
from rays import Compressor
import disp as D
dev = "cuda"
zA, zB = M.v2_distances()
print("free space A, B (mm):", round(zA), round(zB))
g = F.Grid(nx=512, dx=0.04, nt=2048, dt=6.0, dev=dev)
E0 = F.beam(g, M.W0, 3.0, 40.0)
comp = Compressor(300, 35.0, 46.5)
t = time.time()
A = M.arm_compressor(g, E0, comp, zA)
glassB = D.chain(D.glass("SF11", 46.0))
glassA = D.glass("FS", 3.0 / math.cos(math.radians(28)))
A = F.phase(g, A, glassA, M.W0)
B = M.arm_phase(g, E0, glassB, zB)
print("spatial chirp A (mm)", M.spatial_chirp(g, A))
for L, nz in ((0.05, 4), (1.0, 40)):
    r = M.mix(g, A, B, cross_deg=1.0, delays=np.arange(-60, 61, 20.0), bbo_kw=dict(L_mm=L, nz=nz))
    print(f"BBO {L} mm: FWHM {r['fwhm_cm']:.2f} cm-1, delay {r['delay']}, energy/L² {r['energy']/L**2:.3e}  ({time.time()-t:.1f}s)")
# 1D reference with the same exact phases
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ideas"))
import chirpmix as cm
gg = cm.Grid(T=12288.0, N=2048)
def fld(phi):
    w = M.W0 + gg.w
    ph = phi(w); tt = D.taylor(phi, M.W0)
    ph = ph - phi(M.W0) - tt["GD"] * gg.w
    return gg.ift(gg.ft(cm.tl_pulse(gg, 40.0)) * np.exp(-1j * ph))
eA = fld(D.chain(D.treacy(300, 35.0, 46.5), glassA)); eB = fld(glassB)
best = None
for d in np.arange(-60, 61, 20.0):
    S = np.abs(gg.ft(eA * gg.ift(gg.ft(eB) * np.exp(-1j * d * gg.w)))) ** 2
    if best is None or S.max() > best[1].max(): best = (d, S)
print("1D reference FWHM", cm.fwhm(gg.nu, best[1] / best[1].max()), "delay", best[0])
