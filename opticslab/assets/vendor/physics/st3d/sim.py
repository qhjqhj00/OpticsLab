"""End-to-end spatio-temporal SFG: arm A (Treacy compressor, exact 3D ray transfer, misalignable) and arm B (glass
or a second compressor) propagate to the BBO, cross at `cross_deg`, mix in BBO. Returns the spectrometer spectrum
(spatially integrated) and the SFG energy. cases: 'v2' (proposed_v2, 40 fs TL input), 'courtney' (stretched input,
two compressors at L ∓ δ), 'courtney_fix' (arm B compressor re-angled)."""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "layout")]
import disp as D          # noqa: E402
import field as F         # noqa: E402
from bbo import BBO       # noqa: E402
from rays import Compressor  # noqa: E402

W0 = D.w_of(800.0)
C_CM_FS = 2.99792458e-5


def v2_distances():
    """Free-space lengths from the proposed_v2 layout: compressor exit -> BBO (A), glass -> BBO (B), in mm.
    Cached in dist.json so the render box does not need the layout code."""
    import json
    p = os.path.join(HERE, "dist.json")
    if os.path.exists(p):
        d = json.load(open(p))["v2"]
        return d["zA"], d["zB"]
    import engine as E
    import specs as S
    L, sp = E.solve(S.SPECS["proposed_v2"])
    RA, RB = L.routes["A"], L.routes["B"]
    ia = max(i for i, x in enumerate(RA["ids"]) if x == "AG1")
    ka = RA["ids"].index("BBO")
    ib, kb = RB["ids"].index("GLS"), RB["ids"].index("BBO")
    from layout import plen
    return plen(RA["pts"][ia:ka + 1]), plen(RB["pts"][ib:kb + 1])


def arm_compressor(g, E, comp, z_free):
    w = W0 + g.W.cpu().numpy()
    x0, y0, ax, ay, phi, ok = comp.transfer(w)
    E = F.transfer(g, E, W0, x0, y0, ax, ay, phi, ok)
    return F.freespace(g, E, W0, z_free)


def arm_phase(g, E, phi_fn, z_free):
    return F.freespace(g, F.phase(g, E, phi_fn, W0), W0, z_free)


def spectrum(g, Cf):
    S = (Cf.abs() ** 2).sum(dim=(0, 1)).double()
    return S.cpu().numpy()


def fwhm(x, y):
    i = int(np.argmax(y)); h = y[i] / 2
    a = i
    while a > 0 and y[a] >= h:
        a -= 1
    b = i
    while b < len(y) - 1 and y[b] >= h:
        b += 1
    xa = x[a] + (h - y[a]) / (y[a + 1] - y[a]) * (x[a + 1] - x[a])
    xb = x[b - 1] + (h - y[b - 1]) / (y[b] - y[b - 1]) * (x[b] - x[b - 1])
    return xb - xa


def mix(g, A, B, cross_deg=1.0, delays=(0.0,), bbo_kw=None, crystal=None):
    """Cross the arms symmetrically, scan the delay of B, return the best (by SFG peak) result."""
    A = F.tilt(g, A, W0, math.radians(cross_deg / 2))
    B = F.tilt(g, B, W0, -math.radians(cross_deg / 2))
    X = crystal or BBO(g, W0, **(bbo_kw or {}))
    nu = (g.W.cpu().numpy()) / (2 * math.pi * C_CM_FS)
    best = None
    for d in delays:
        Bd = B * torch.exp(-1j * g.OM * d).to(F.CT) if d else B
        Cf = X.run(A, Bd)
        S = spectrum(g, Cf)
        r = dict(delay=d, peak=float(S.max()), energy=float(S.sum()), fwhm_cm=float(fwhm(nu, S)), S=S, nu=nu)
        if best is None or r["peak"] > best["peak"]:
            best = r
    return best


def spatial_chirp(g, E):
    """Centroid shift (mm) between the −FWHM/2 and +FWHM/2 frequencies and the total energy."""
    I = (E.abs() ** 2).sum(dim=1)
    tot = I.sum(0)
    xc = ((I * g.x[:, None]).sum(0) / (tot + 1e-30)).cpu().numpy()
    W = g.W.cpu().numpy()
    dw = 4 * math.log(2) / 40.0 / 2
    return float(np.interp(dw, W, xc) - np.interp(-dw, W, xc))
