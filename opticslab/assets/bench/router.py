"""Free 2D table ray router for Lab v3 (step 2 of plan/lab_v3_plan.md).

Elements are placed freely on the table (x, y in mm; a normal direction; an aperture half-width; a height level set).
Rays are launched from a source and propagate non-sequentially: the nearest element hit (within its aperture and on
the ray's height level) acts on the ray. Each wavelength is traced separately, so dispersive elements fan the beam out
and the exact spectral phase comes from the ray path:
    φ(ω) = Σ (ω/c)·n_i·ℓ_i  +  Σ_gratings 2π·m·N·s_hit        (s_hit = hit position along the grating)
(the standard ray-trace phase; vendor st3d/rays.py uses the same construction and agrees with Treacy to 1e-7).
Interactions:
  mirror     reflection;  pickoff = mirror that exists only on level 1 (D-shaped pickoff below/above the beam)
  grating    reflective, groove density N (l/mm), order m: d_t' = d_t + m·λ·N; no propagating order -> power lost
  roof       roof / retro mirror: reverses the ray, toggles its height level (0 <-> 1), lateral offset 0 in plane;
             its vertical drop (param 'drop', default 15 mm) is added to the path (it shifts the group delay)
  window     thin transmissive part (filter, waveplate): no deflection, no phase, clips with its aperture
  bs         beamsplitter: transmitted (power·T) and reflected (power·R) branches
  glass      plane-parallel block (material, thickness t along its normal): vector Snell in and out, n(λ) inside
  crystal    thin pass-through marker (for mixing); optional material/thickness for its dispersion (o-ray)
  dump       absorbs;  detector  records arrivals (power, phase, position, direction, level)
Clipping: a Gaussian beam of 1/e² radius w hitting at offset s from the element centre keeps the fraction
  ½[erf(√2 (a − s)/w) + erf(√2 (a + s)/w)] of its power (no error is raised). Leaving the table -> lost.
Planar approximation: beams that slope between heights over long distances are traced in the plane; the extra
vertical path is ignored (0.083 mm over 1.35 m in the 'proposed' B arm — see bench/regress_layout.py).
Validity (W boundary): collimated beams only (z_R ≫ table for w ≥ 0.5 mm at 0.4-1.6 µm); plane elements; ≤ 200
interactions per ray; materials must be in bench/materials or vendor disp. Outside -> RouterOutOfRange.
"""
import math, os, sys
from dataclasses import dataclass, field
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "vendor", "physics", "layout")]
import materials as M   # noqa: E402
import layout as LY     # noqa: E402  (vendor: PARTS geometry, Box, obb_overlap)

C_MM_FS = 2.99792458e-4
TABLE = dict(x=(-1200.0, 1200.0), y=(-900.0, 900.0))
MAX_HITS = 200
LEVEL_Z = {0: LY.Z, 1: LY.Z - LY.DZ}     # beam heights (mm above the table) of the two levels


class RouterOutOfRange(Exception):
    """The configuration is outside what W can simulate (returned to the agent as 'cannot simulate: <reason>')."""


def n_mat(name, lam_um):
    if name == "air" or name is None:
        return 1.0
    import disp as VD
    if name in ("SF11", "FS", "N-BK7", "N-SF10", "N-SF66", "CaF2", "BBO"):
        return float(VD.n_glass(name, lam_um)) if name != "N-SF10" else float(M.n("N-SF10", lam_um))
    return float(M.n(name, lam_um))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


@dataclass
class Element:
    id: str
    kind: str
    at: tuple
    normal: tuple                      # unit normal (for gratings / mirrors: the side the light comes from)
    half_width: float = 12.7
    levels: tuple = (0, 1)
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        self.p = np.asarray(self.at, float)
        self.n = unit(self.normal)
        self.u = np.array([-self.n[1], self.n[0]])       # in-plane tangent (grating groove-vector direction)


@dataclass
class Ray:
    o: np.ndarray
    d: np.ndarray
    lam_um: float
    power: float = 1.0
    level: int = 0
    phase: float = 0.0                  # rad
    length: float = 0.0                 # geometric mm
    hits: list = field(default_factory=list)
    pts: list = field(default_factory=list)   # in-plane vertices of the ray path (start, every hit, end)
    trail: list = field(default_factory=list) # (element id, hit point, direction after the interaction)
    lv: list = field(default_factory=list)    # height level of each pts segment (lv[k]: pts[k] -> pts[k+1])


_BODY_CACHE = {}


def bodies(e):
    """3D boxes (optic, mount, adjusters, post, holder, base) of an element from the vendor PARTS table, if it has a
    'part' param. Optic centre height: the level height if it serves one level, mid-height if it serves both."""
    part = e.params.get("part")
    if not part or part not in LY.PARTS or "optic" not in LY.PARTS[part]:
        return []
    key = (e.id, part, tuple(e.p), tuple(e.n), e.levels)
    if key not in _BODY_CACHE:
        z = LEVEL_Z[e.levels[0]] if len(e.levels) == 1 else LY.Z - LY.DZ / 2
        L = LY.Layout("tmp")
        L.optic(e.id, part, [e.p[0], e.p[1], z], [e.n[0], e.n[1], 0.0])
        _BODY_CACHE[key] = L.comps[0]["boxes"]
    return _BODY_CACHE[key]


_BOUND = {}


def _bound_radius(e):
    """Largest in-plane distance from the element position to any corner of its bodies (mm)."""
    key = (e.id, tuple(e.p), tuple(e.n))
    if key not in _BOUND:
        bs = bodies(e)
        _BOUND[key] = max((float(np.linalg.norm(bx.corners()[:, :2] - e.p, axis=1).max()) for bx in bs), default=0.0)
    return _BOUND[key]


def collisions(elements, eps=0.2):
    """Pairs of elements whose bodies overlap (a placement that cannot be built)."""
    out = []
    for i, a in enumerate(elements):
        ba = bodies(a)
        for b in elements[i + 1:]:
            if any(LY.obb_overlap(x, y, eps) for x in ba for y in bodies(b)):
                out.append((a.id, b.id))
    return out


def _blocking(seg_a, seg_b, z, skip, elements, w):
    """Power fraction kept by a beam segment at height z passing other elements' bodies (opaque): 0 if the axis
    enters a body, else Π over ELEMENTS (each counted once, at the distance of its nearest box) of ½[1 + erf(√2·d/w)]
    for elements closer than 3w (one-sided edge)."""
    L = float(np.linalg.norm(seg_b - seg_a))
    if L < 1e-6:
        return 1.0, None
    n = max(3, int(L / 2.0))
    t = np.linspace(0.0, 1.0, n + 2)[1:-1]
    pts = np.column_stack([seg_a[0] + (seg_b[0] - seg_a[0]) * t, seg_a[1] + (seg_b[1] - seg_a[1]) * t, np.full(n, z)])
    keep, who = 1.0, None
    a2, b2 = np.asarray(seg_a[:2], float), np.asarray(seg_b[:2], float)
    ab = b2 - a2
    for e in elements:
        if e.id in skip:
            continue
        bs = bodies(e)
        if not bs:
            continue
        # cheap prefilter: distance from the element centre to the segment vs its bounding radius (+3w)
        t_ = float(np.clip(np.dot(e.p - a2, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
        if np.linalg.norm(e.p - (a2 + t_ * ab)) > _bound_radius(e) + 3 * w:
            continue
        d = min(float(bx.dist(pts).min()) for bx in bs)      # one edge per element: its nearest box
        if d == 0.0:
            return 0.0, e.id
        if d < 3 * w:
            keep *= 0.5 * (1 + math.erf(math.sqrt(2) * d / w))
            who = who or e.id
    return keep, who


def _faces(e):
    """Glass/crystal: two parallel faces at p ± (t/2) n; everything else: one face through p."""
    t = e.params.get("thickness", 0.0) if e.kind in ("glass", "crystal") else 0.0
    if t == 0:
        return [(e.p, 0)]
    return [(e.p - 0.5 * t * e.n, -1), (e.p + 0.5 * t * e.n, +1)]


def _hit(ray, e, eps=1e-6):
    best = None
    for q, tag in _faces(e):
        dn = float(np.dot(ray.d, e.n))
        if abs(dn) < 1e-12:
            continue
        s = float(np.dot(q - ray.o, e.n)) / dn
        if s <= eps:
            continue
        h = ray.o + s * ray.d
        off = float(np.dot(h - e.p, e.u))
        if abs(off) > e.half_width + 3 * ray_w(ray):
            continue
        if best is None or s < best[0]:
            best = (s, h, off, tag)
    return best


_BEAM_W = {"w": 1.0}


def ray_w(ray):
    return _BEAM_W["w"]


def clip_fraction(off, a, w):
    return 0.5 * (math.erf(math.sqrt(2) * (a - off) / w) + math.erf(math.sqrt(2) * (a + off) / w))


def _snell(d, n_hat, n1, n2):
    """Vector Snell for unit d crossing a surface with unit normal n_hat (either orientation)."""
    if np.dot(d, n_hat) > 0:
        n_hat = -n_hat
    cos_i = -float(np.dot(d, n_hat))
    r = n1 / n2
    k = 1 - r * r * (1 - cos_i * cos_i)
    if k < 0:
        raise RouterOutOfRange("total internal reflection inside a block (not modelled)")
    return unit(r * d + (r * cos_i - math.sqrt(k)) * n_hat)


def trace(elements, origin, direction, lam_um, w_mm=1.0, power=1.0, level=0, medium="air", taps=(), tap_log=None):
    """Trace one wavelength from origin along direction. Returns the list of terminal rays (detector arrivals and
    losses), each with accumulated phase (rad), geometric length, power and the element-hit history."""
    _BEAM_W["w"] = w_mm
    w = 2 * math.pi * C_MM_FS * 1e3 / lam_um        # rad/fs
    k0 = w / C_MM_FS                                 # rad/mm in vacuum
    out = []
    stack = [Ray(np.asarray(origin, float), unit(direction), lam_um, power, level)]
    while stack:
        r = stack.pop()
        if not r.pts:
            r.pts.append(r.o.copy())
        for _ in range(MAX_HITS):
            cand = None
            for e in elements:
                if r.level not in e.levels:
                    continue
                h = _hit(r, e)
                if h and (cand is None or h[0] < cand[1][0]):
                    cand = (e, h)
            if cand is None:
                # leaves the table
                r.pts.append(r.o + 3000.0 * r.d)
                r.lv.append(r.level)
                r.hits.append(("lost", "left the table"))
                out.append(r); break
            e, (s, hpt, off, tag) = cand
            prev_id = r.hits[-1][0] if r.hits and isinstance(r.hits[-1][0], str) else None
            keep, who = _blocking(r.o, hpt, LEVEL_Z[r.level], {e.id, prev_id}, elements, w_mm)
            if keep < 1.0:
                r.power *= keep
                if keep == 0.0:
                    r.hits.append(("lost", f"blocked by the body of {who}")); out.append(r); break
                r.hits.append(("edge", who, round(keep, 4)))
            # free propagation in air to the hit point
            r.phase += k0 * n_mat("air", lam_um) * s
            r.length += s
            r.o = hpt
            r.pts.append(hpt.copy())
            r.lv.append(r.level)
            if not (TABLE["x"][0] <= hpt[0] <= TABLE["x"][1] and TABLE["y"][0] <= hpt[1] <= TABLE["y"][1]):
                r.hits.append(("lost", "left the table")); out.append(r); break
            frac = clip_fraction(off, e.half_width, w_mm)
            r.power *= frac
            r.hits.append((e.id, round(off, 3), round(frac, 4)))
            k = e.kind
            if k in ("mirror", "pickoff"):
                r.d = unit(r.d - 2 * np.dot(r.d, e.n) * e.n)
            elif k == "roof":
                r.d = -r.d
                r.level = 1 - r.level
                drop = e.params.get("drop", 15.0)          # vertical travel inside the roof (not in the plane)
                r.length += drop
                r.phase += k0 * drop
            elif k == "grating":
                m, N = e.params.get("order", -1), e.params["lines_mm"]
                dt = float(np.dot(r.d, e.u)) + m * (lam_um * 1e-3) * N
                if abs(dt) >= 1:
                    alt = float(np.dot(r.d, e.u)) - m * (lam_um * 1e-3) * N
                    hint = f" (order {-m} would propagate)" if abs(alt) < 1 else " (no first order propagates at this angle)"
                    r.hits.append(("lost", f"no propagating order {m} at {e.id}{hint}")); r.power = 0.0
                    out.append(r); break
                side = 1.0 if np.dot(r.d, e.n) < 0 else -1.0       # reflect back to the incident side
                r.d = unit(dt * e.u + side * math.sqrt(1 - dt * dt) * e.n)
                # grating phase φ_g(s) = 2π·m·N·s (it is what turns d_t into d_t + m·λ·N); added with the same
                # sign convention as the optical-path delay k·ℓ (checked against the Treacy closed form in tests)
                r.phase += 2 * math.pi * m * N * float(np.dot(hpt - e.p, e.u))
            elif k == "bs":
                T = e.params.get("T", 0.5)
                refl = Ray(hpt.copy(), unit(r.d - 2 * np.dot(r.d, e.n) * e.n), lam_um, r.power * (1 - T), r.level,
                           r.phase, r.length, list(r.hits), list(r.pts), list(r.trail), list(r.lv))
                refl.trail.append((e.id, hpt.copy(), refl.d.copy()))
                stack.append(refl)
                r.power *= T
            elif k in ("glass", "crystal"):
                mat = e.params.get("material")
                t = e.params.get("thickness", 0.0)
                if t > 0 and mat:
                    n2 = n_mat(mat, lam_um)
                    d_in = _snell(r.d, e.n, 1.0, n2)
                    # distance inside to the other face
                    other = e.p + 0.5 * t * e.n if tag == -1 else e.p - 0.5 * t * e.n
                    s_in = float(np.dot(other - hpt, e.n)) / float(np.dot(d_in, e.n))
                    r.phase += k0 * n2 * s_in
                    r.length += s_in
                    r.o = hpt + s_in * d_in
                    r.d = _snell(d_in, e.n, n2, 1.0)
                if k == "crystal" and e.params.get("merge"):
                    r.hits.append(("merge", e.id))
                    out.append(r); break
            elif k == "window":
                pass                                          # thin transmissive part (filter, waveplate): clips only
            elif k == "dump":
                r.power = 0.0; out.append(r); break
            elif k == "detector":
                out.append(r); break
            else:
                raise RouterOutOfRange(f"unknown element kind {k}")
            r.trail.append((e.id, hpt.copy(), r.d.copy()))
            if r.power < 1e-6:
                r.hits.append(("lost", "clipped")); out.append(r); break
            if e.id in taps and tap_log is not None:
                tap_log.setdefault(e.id, []).append(Ray(r.o.copy(), r.d.copy(), lam_um, r.power, r.level, r.phase,
                                                        r.length, list(r.hits)))
            # tiny step off the surface (counted in the path so lengths and phases stay exact)
            r.o = r.o + 1e-6 * r.d
            r.length += 1e-6
            r.phase += k0 * 1e-6
        else:
            raise RouterOutOfRange(f"more than {MAX_HITS} interactions (e.g. a resonator) — not modelled")
    return out
