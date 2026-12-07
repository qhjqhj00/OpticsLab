import math, sys, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim as M, field as F
from rays import Compressor
from bbo import BBO
import disp as D
zA, zB = M.v2_distances()
g = F.Grid(nx=512, dx=0.04, nt=2048, dt=6.0)
E0 = F.beam(g, M.W0, 3.0, 40.0)
A = F.phase(g, M.arm_compressor(g, E0, Compressor(300, 35.0, 46.5), zA), D.glass("FS", 3.4), M.W0)
B = M.arm_phase(g, E0, D.glass("SF11", 46.0), zB)
nu = g.W.cpu().numpy() / (2 * math.pi * M.C_CM_FS)
for cross in (0.0, 0.25, 1.0):
    At = F.tilt(g, A, M.W0, math.radians(cross / 2)); Bt = F.tilt(g, B, M.W0, -math.radians(cross / 2))
    Cf = BBO(g, M.W0, L_mm=0.05, nz=4).run(At, Bt * torch.exp(-1j * g.OM * -20.0).to(F.CT))
    S = (Cf.abs() ** 2).sum(dim=(0, 1)).double().cpu().numpy()
    Sc = (Cf[g.nx // 2, 0].abs() ** 2).double().cpu().numpy()
    I = (Cf.abs() ** 2)[:, 0, :].double().cpu().numpy()
    cen = (I * nu).sum(1) / (I.sum(1) + 1e-30)
    xs = g.x.cpu().numpy(); m = np.abs(xs) < 2
    print(f"cross {cross}°: integrated FWHM {M.fwhm(nu, S):.1f}, on-axis {M.fwhm(nu, Sc):.1f} cm-1, centre slope {np.polyfit(xs[m], cen[m], 1)[0]:.1f} cm-1/mm")
