"""Exact per-wavelength ray trace through a (possibly misaligned) double-pass Treacy compressor in 3D.

Because plane gratings and plane mirrors are shift-invariant across the beam, the compressor acts on each frequency
as a ray transfer: output position offset (x0, y0), direction tilt (ax, ay) and phase Φ(ω) of the central ray. The
field then follows E_out(x, y, ω) = E_in(x − x0, y − y0, ω)·exp(ik(ax(x − x0) + ay(y − y0)))·exp(−iΦ(ω))
(st3d/field.py). Anamorphic magnification of a near-parallel pair is ignored (≈ 1).

Frame (mm): G1 at the origin, surface normal +y, grooves along +z (vertical). The input travels in the x-y plane
with incidence α. Diffraction: s_t' = s_t + m(λ/d)·(n × g), m = −1 (reproduces disp.treacy). Conventions of
disp.py: spectrum × exp(−iΦ), Φ = ωP/c + grating terms, Ω offsets in rad/fs.
"""
import math

import numpy as np

C_MM_FS = 2.99792458e-4


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rot(axis, ang):
    """Rotation matrix about unit axis by ang (rad)."""
    a = unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


class Plane:
    def __init__(self, P, n, g=None, lines=None):
        self.P, self.n = np.asarray(P, float), unit(n)
        self.g = None if g is None else unit(np.asarray(g, float) - np.dot(g, self.n) * self.n)
        self.d = None if lines is None else 1e6 / lines   # nm

    def perturb(self, R, about=None):
        c = self.P if about is None else np.asarray(about, float)
        self.P = c + R @ (self.P - c)
        self.n = R @ self.n
        if self.g is not None:
            self.g = R @ self.g


def hit(p, s, pl):
    t = np.dot(pl.P - p, pl.n) / np.dot(s, pl.n)
    return p + t * s, t


def diffract(s, pl, lam_nm, m=-1):
    st = s - np.dot(s, pl.n) * pl.n
    st2 = st + m * lam_nm / pl.d * np.cross(pl.n, pl.g)
    q = 1 - np.dot(st2, st2)
    if q <= 0:
        return None
    return st2 + math.sqrt(q) * pl.n          # reflected: back to the side the normal points to


def reflect(s, pl):
    return s - 2 * np.dot(s, pl.n) * pl.n


class Compressor:
    """Double-pass Treacy compressor with roof mirror dropping the return pass by `drop` mm."""

    def __init__(self, lines, alpha_deg, G, drop=15.0, roof_gap=90.0, lam0=800.0):
        a = math.radians(alpha_deg)
        self.lines, self.alpha, self.G, self.lam0 = lines, alpha_deg, G, lam0
        self.s_in = np.array([math.sin(a), -math.cos(a), 0.0])            # travelling toward G1 (normal +y)
        self.p_in = -400.0 * self.s_in                                     # start 400 mm before G1, z = 0
        self.G1 = Plane([0, 0, 0], [0, 1, 0], [0, 0, 1], lines)
        th = math.asin(math.sin(a) - lam0 * lines / 1e6)
        x2 = G * math.tan(th)
        self.G2 = Plane([x2, G, 0], [0, -1, 0], [0, 0, 1], lines)
        u_out = np.array([math.sin(a), -math.cos(a), 0.0])                 # after G2 the beam is parallel to the input
        c = np.array([x2, G, 0]) + roof_gap * u_out
        # roof: two mirrors at ±45° about the beam axis, edge horizontal (⊥ u_out and z); drops the beam by `drop`
        self.R1 = Plane(c + np.array([0, 0, 0.0]), unit(-u_out - np.array([0, 0, 1.0])))
        self.R2 = Plane(c + np.array([0, 0, -drop]), unit(-u_out + np.array([0, 0, 1.0])))
        self.drop = drop
        # nominal exit: antiparallel to input, at z = −drop; reference plane 400 mm after G1
        self.s_out0 = -self.s_in
        self.ref = Plane(np.array([0, 0, -drop]) + 400.0 * self.s_out0, self.s_out0)
        ex = unit(np.cross(self.s_out0, [0, 0, 1.0]))                      # horizontal transverse axis at the output
        self.ex, self.ey = ex, np.array([0, 0, 1.0])
        self.gsign = -1.0           # checked against disp.treacy (GDD, TOD to 1e-7)

    def trace(self, lam_nm):
        """Returns (x0, y0, ax, ay, P_mm, grating_phase_rad) on the output reference plane, or None."""
        p, s = self.p_in.copy(), self.s_in.copy()
        P, gph = 0.0, 0.0
        seq = [(self.G1, "g"), (self.G2, "g"), (self.R1, "m"), (self.R2, "m"), (self.G2, "g"), (self.G1, "g"), (self.ref, "end")]
        for pl, kind in seq:
            q, t = hit(p, s, pl)
            if t <= 0:
                return None
            P += t
            p = q
            if kind == "g":
                s = diffract(s, pl, lam_nm)
                if s is None:
                    return None
                gph += 2 * math.pi * np.dot(p - pl.P, np.cross(pl.n, pl.g)) * 1e6 / pl.d
            elif kind == "m":
                s = reflect(s, pl)
        r = p - self.ref.P
        return (float(r @ self.ex), float(r @ self.ey), float(s @ self.ex), float(s @ self.ey), P, gph)

    def transfer(self, w):
        """Arrays over absolute ω (rad/fs): x0, y0 (mm), ax, ay (direction cosines), Φ (rad), valid mask."""
        out = np.full((6, len(w)), np.nan)
        for i, wi in enumerate(w):
            r = self.trace(2 * math.pi * 299.792458 / wi)
            if r is not None:
                out[:, i] = r
        x0, y0, ax, ay, P, gph = out
        phi = w * P / C_MM_FS + self.gsign * gph
        return x0, y0, ax, ay, phi, np.isfinite(phi)

    # misalignments: angles in rad
    def tilt(self, which, axis, ang):
        pl = {"G1": self.G1, "G2": self.G2, "R1": self.R1, "R2": self.R2}[which]
        pl.perturb(rot(axis, ang))

    def roof_tilt(self, axis, ang):
        R = rot(axis, ang)
        c = 0.5 * (self.R1.P + self.R2.P)
        self.R1.perturb(R, c)
        self.R2.perturb(R, c)
