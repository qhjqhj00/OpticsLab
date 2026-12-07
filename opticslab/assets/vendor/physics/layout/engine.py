"""Declarative layout engine: a setup is a function spec(v) -> dict, where v holds the free variables.

spec(v) returns
  name, title, intro                       page text
  elements: {id: dict(part, at=[x, y(, z)], kind="mirror"|"thru"|"block", n=None, label, step, on, z0)}
  routes:   {name: dict(arm, kind="ir"|"sfg", step, nodes=[...], extra_ends=[...])}
            nodes are element ids, raw points ([x, y, z]), or macros dict(macro="treacy", ...)
  balance:  dict(var, routes=(r1, r2), init, label)   solved so both routes have the same length
  merge:    element id where the arms cross (for the crossing-angle note)

Mirror normals come from the beam directions at the element's first appearance with a neighbour on both sides.
A treacy macro adds its gratings, roof mirror and spectral fan itself; its central ray joins the route polyline
(for path lengths and the animation) but is drawn by the fan instead of as a plain beam.
"""
import hashlib
import json
import math

import numpy as np

import layout as LY
from layout import DZ, LAMS, Z, unit, plen


def treacy(L, prefix, g1, u, G, lines_mm, alpha_deg, part1, part2, step, arm, side=1, lam0=800e-9):
    """Double-pass Treacy compressor fed along horizontal direction u at g1 (z = Z); side=+1 puts G2 to the left
    of the beam. Returns the central-ray points from g1 back to g1 on the lower pass."""
    u = unit([u[0], u[1], 0])
    ey = np.array([-u[1], u[0], 0]) * side
    to_w = lambda lx, ly, z=Z: np.array([g1[0], g1[1], 0]) + u * lx + ey * ly + np.array([0, 0, z])
    d = 1e-3 / lines_mm
    a = math.radians(alpha_deg)
    n1 = np.array([-math.cos(a), math.sin(a)])
    t1 = np.array([math.sin(a), math.cos(a)])
    hits = {}
    lams = [lam0 + (l - 800e-9) * lam0 / 800e-9 for l in LAMS]   # ±30 nm around 800 nm, scaled to the centre wavelength
    for lam in lams:
        ot = math.sin(a) - lam / d
        out = ot * t1 + math.sqrt(1 - ot * ot) * n1
        hits[lam] = (G / out.dot(n1)) * out
    c2 = hits[lams[4]]
    xr = max(0.0, c2[0]) + 90.0
    yr = float(np.mean([p[1] for p in hits.values()]))
    nw = lambda v2: unit(u * v2[0] + ey * v2[1])
    zm = Z - DZ / 2
    L.optic(prefix + "G1", part1, to_w(0, 0, zm), nw(n1), label=f"{prefix} 臂光栅 1（{lines_mm} l/mm）", step=step, arm=arm)
    L.optic(prefix + "G2", part2, to_w(*c2, zm), nw(-n1), label=f"{prefix} 臂光栅 2", step=step, arm=arm)
    L.optic(prefix + "RF", "ROOF", to_w(xr, yr, zm), -u, label=f"{prefix} 臂屋脊镜", step=step, arm=arm)
    for lam, p2 in hits.items():
        col = 800e-9 + (lam - lam0) * 800e-9 / lam0    # colour key on the 770-830 nm false-colour scale
        for z in (Z, Z - DZ):
            L.beam([to_w(0, 0, z), to_w(*p2, z), to_w(xr, p2[1], z)], kind="fan", arm=arm, step=step, lam=col,
                   ends=[prefix + "G1", prefix + "G2", prefix + "RF"])
        L.beam([to_w(xr, p2[1], Z), to_w(xr, p2[1], Z - DZ)], kind="fan", arm=arm, step=step, lam=col, ends=[prefix + "RF"])
    beta = math.degrees(math.asin(abs(math.sin(a) - lam0 / d)))
    spread = np.linalg.norm(hits[lams[0]] - hits[lams[-1]])
    L.notes.append(f"{prefix} 臂压缩器：{lines_mm} l/mm，入射 {alpha_deg:.0f}°，衍射 {beta:.1f}°（{lam0 * 1e9:.0f} nm），垂直间距 {G:.0f} mm，"
                   f"{lams[0] * 1e9:.0f}–{lams[-1] * 1e9:.0f} nm 在 G2 上展开 {spread:.1f} mm")
    zl = Z - DZ
    return [to_w(0, 0), to_w(*c2), to_w(xr, c2[1]), to_w(xr, c2[1], zl), to_w(*c2, zl), to_w(0, 0, zl)], prefix + "G1"


def fourf(L, prefix, g1, u, f, lines_mm, alpha_deg, step, arm, side=1, lam0=800e-9, z=Z):
    """Unfolded 4f pulse shaper fed along u at g1: grating, lens, SLM in the Fourier plane, lens, grating. Near Littrow
    the diffracted axis d0 points back beside the input; the output leaves the second grating parallel to u.
    Returns the central-ray points g1 -> lens -> SLM -> lens -> g2 and the id of the last grating."""
    u = unit([u[0], u[1], 0])
    ey = np.array([-u[1], u[0], 0]) * side
    d = 1e-3 / lines_mm
    a = math.radians(alpha_deg)
    n1l, t1l = np.array([-math.cos(a), math.sin(a)]), np.array([math.sin(a), math.cos(a)])
    w = lambda v2: unit(u * v2[0] + ey * v2[1])
    lams = [lam0 + (l - 800e-9) * lam0 / 800e-9 for l in LAMS]
    dirs = {}
    for lam in lams:
        ot = math.sin(a) - lam / d
        dirs[lam] = w(ot * t1l + math.sqrt(1 - ot * ot) * n1l)
    d0 = dirs[lams[4]]
    g1 = np.array([g1[0], g1[1], z], float)
    n1 = w(n1l)
    n2 = n1 - 2 * (n1 @ d0) * d0          # mirror image of G1 across the Fourier plane
    pts = [g1 + k * f * d0 for k in range(5)]   # G1, lens 1, SLM, lens 2, G2
    L.optic(prefix + "G1", "G50", pts[0], n1, label=f"{prefix} 4f 光栅 1（{lines_mm} l/mm）", step=step, arm=arm)
    L.optic(prefix + "L1", "L2", pts[1], -d0, label=f"{prefix} 4f 透镜 1（f = {f:.0f} mm）", step=step, arm=arm)
    L.optic(prefix + "SLM", "SLM", pts[2], -d0, label=f"{prefix} SLM（傅里叶面）", step=step, arm=arm)
    L.optic(prefix + "L2", "L2", pts[3], -d0, label=f"{prefix} 4f 透镜 2", step=step, arm=arm)
    L.optic(prefix + "G2", "G50", pts[4], n2, label=f"{prefix} 4f 光栅 2", step=step, arm=arm)
    ends = [prefix + k for k in ("G1", "L1", "SLM", "L2", "G2")]
    spread = []
    for lam, dl in dirs.items():
        p1 = g1 + dl * (f / (dl @ d0))
        p2, p3 = p1 + f * d0, p1 + 2 * f * d0
        spread.append(p2)
        col = 800e-9 + (lam - lam0) * 800e-9 / lam0
        L.beam([g1, p1, p2, p3, pts[4]], kind="fan", arm=arm, step=step, lam=col, ends=ends)
    L.notes.append(f"{prefix} 4f 整形器：{lines_mm} l/mm，入射 {alpha_deg:.0f}°，f = {f:.0f} mm，{lams[0] * 1e9:.0f}–{lams[-1] * 1e9:.0f} nm "
                   f"在 SLM 上铺开 {np.linalg.norm(spread[0] - spread[-1]):.1f} mm")
    return pts, prefix + "G2"


def _pos(e):
    p = list(e["at"])
    return np.array(p + [Z] if len(p) == 2 else p, float)


def assemble(sp):
    """Turn one evaluated spec into a solved LY.Layout (no free-variable search here)."""
    L = LY.Layout(sp["name"])
    els = sp["elements"]
    routes = {}
    # 1. expand each route into polyline points + per-point element ids; macros add their own components
    for rname, r in sp["routes"].items():
        pts, ids, hidden = [], [], set()
        prev_dir = None
        for node in r["nodes"]:
            if isinstance(node, str):
                pts.append(_pos(els[node]))
                ids.append(node)
            elif isinstance(node, dict) and node.get("macro") == "fourf":
                g1 = np.array(list(node["at"]) + [pts[-1][2]], float)
                cen, gid = fourf(L, node["prefix"], g1, g1 - pts[-1], node["f"], node["lines"], node["alpha"],
                                 node.get("step", r.get("step", 0)), r["arm"], node.get("side", 1), node.get("lam0", 800e-9),
                                 z=float(pts[-1][2]))
                start = len(pts)
                names = ["G1", "L1", "SLM", "L2", "G2"]
                for k, p in enumerate(cen):
                    pts.append(p)
                    ids.append(node["prefix"] + names[k])
                hidden |= set(range(start, start + len(cen) - 1))
            elif isinstance(node, dict) and node.get("macro") == "treacy":
                g1 = np.array(list(node["at"]) + [Z], float)
                u = g1 - pts[-1]
                cen, gid = treacy(L, node["prefix"], g1, u, node["G"], node["lines"], node["alpha"], node["part1"],
                                  node["part2"], node.get("step", r.get("step", 0)), r["arm"], node.get("side", 1),
                                  node.get("lam0", 800e-9))
                start = len(pts)
                for k, p in enumerate(cen):
                    pts.append(p)
                    ids.append(gid if k in (0, len(cen) - 1) else f"{node['prefix']}RF" if k in (2, 3) else f"{node['prefix']}G2")
                hidden |= set(range(start, start + len(cen) - 1))   # segments inside the compressor
            else:
                pts.append(np.array(node, float))
                ids.append(None)
        routes[rname] = dict(pts=pts, ids=ids, hidden=hidden, r=r)
    # 2. mirror normals from the first appearance with both neighbours
    normal = {}
    for rname, R in routes.items():
        for i, eid in enumerate(R["ids"]):
            if eid in els and els[eid].get("kind", "mirror") == "mirror" and eid not in normal and 0 < i < len(R["pts"]) - 1 \
                    and els[eid].get("n") is None:
                d_in, d_out = R["pts"][i] - R["pts"][i - 1], R["pts"][i + 1] - R["pts"][i]
                if np.linalg.norm(d_in) > 1e-9 and np.linalg.norm(d_out) > 1e-9:
                    normal[eid] = unit(unit(d_out) - unit(d_in))
    # 3. components
    for eid, e in els.items():
        kind = e.get("kind", "mirror")
        lab = e.get("label")
        if kind == "block":
            L.block(eid, e["part"], e["at"][:2], label=lab, step=e.get("step", 0))
            continue
        n = e.get("n")
        if n is None and kind == "mirror":
            n = normal.get(eid)
            if n is None:
                raise ValueError(f"{sp['name']}: no beam direction for mirror {eid}")
        if n is None:   # transmissive part: faces the incoming beam
            for R in routes.values():
                if eid in R["ids"]:
                    i = R["ids"].index(eid)
                    n = -unit(R["pts"][i] - R["pts"][i - 1]) if i > 0 else -unit(R["pts"][i + 1] - R["pts"][i])
                    break
        L.optic(eid, e["part"], _pos(e), n, label=lab, step=e.get("step", 0), arm=e.get("arm", ""),
                on=e.get("on"), z0=e.get("z0", 0.0))
    # 4. beams (one per visible segment, so the clipping check knows both ends); a segment is built at the later
    #    of its two end elements' steps
    step_of = {c["id"]: c["step"] for c in L.comps}
    for rname, R in routes.items():
        r = R["r"]
        pts, ids = R["pts"], R["ids"]
        for i in range(len(pts) - 1):
            if i in R["hidden"]:
                continue
            ends = [x for x in (ids[i], ids[i + 1]) if x] + list(r.get("extra_ends", ()))
            st = max([step_of[x] for x in (ids[i], ids[i + 1]) if x in step_of] or [r.get("step", 0)])
            L.beam([pts[i], pts[i + 1]], kind=r.get("kind", "ir"), arm=r["arm"], step=st, ends=ends)
    L.paths = {k: [np.asarray(p, float) for p in R["pts"]] for k, R in routes.items() if R["r"].get("animate", True)}
    L.routes = routes
    # 5. crossing angle at the merge element
    if sp.get("merge"):
        dirs = [unit(R["pts"][R["ids"].index(sp["merge"])] - R["pts"][R["ids"].index(sp["merge"]) - 1])
                for R in routes.values() if sp["merge"] in R["ids"][1:]]
        if len(dirs) >= 2:
            ang = math.degrees(math.acos(np.clip(dirs[0] @ dirs[1], -1, 1)))
            L.notes.append(f"{sp['merge']} 处两束光的交叉角 {ang:.2f}°" + (f"（{sp['merge_note']}）" if sp.get("merge_note") else ""))
    for n in sp.get("notes", []):
        L.notes.append(n)
    L.equal = sp.get("equal", [])
    return L


def route_len(L, rname, stop=None):
    """Length of a route (or the sum of a list of routes), cut at element `stop` where it appears."""
    if isinstance(rname, (list, tuple)):
        return sum(route_len(L, r, stop) for r in rname)
    R = L.routes[rname]
    k = R["ids"].index(stop) + 1 if stop in R["ids"] else len(R["pts"])
    return plen(R["pts"][:k])


def solve(spec_fn, v=None):
    """Evaluate spec_fn, solving the balance variable (secant) so both routes reach the merge with equal length."""
    v = dict(spec_fn.defaults, **(v or {}))
    sp = spec_fn(v)
    bal = sp.get("balance")
    if not bal:
        L = assemble(sp)
        L.path = {}
        return L, sp
    var, (ra, rb), stop = bal["var"], bal["routes"], bal.get("stop")

    off = bal.get("offset", 0.0)   # wanted geometric A − B (mm), e.g. the material group delay of B minus that of A

    def diff(x):
        vv = dict(v, **{var: x})
        Lx = assemble(spec_fn(vv))
        return route_len(Lx, ra, stop) - route_len(Lx, rb, stop) - off, Lx
    x0 = bal["init"]
    d0, _ = diff(x0)
    d1, _ = diff(x0 + 10.0)
    slope = (d1 - d0) / 10.0
    x = x0 - d0 / slope
    d, L = diff(x)
    x -= d / slope
    d, L = diff(x)
    v[var] = x
    sp = spec_fn(v)
    name = lambda r: r if isinstance(r, str) else "+".join(r)
    L.path = dict(A=route_len(L, ra, stop), B=route_len(L, rb, stop), free=bal["label"], value=float(x),
                  diff_nominal=float(d0), init=float(x0), routes=[name(ra), name(rb)], var=var)
    if off:
        L.path["offset"] = float(off)     # only when used, so older layouts keep their hash
    return L, sp


def layout_hash(L):
    j = json.dumps(LY.to_json(L), sort_keys=True, default=float)
    return hashlib.sha1(j.encode()).hexdigest()[:8]
