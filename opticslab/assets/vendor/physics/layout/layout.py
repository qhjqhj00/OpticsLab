"""Optical-table layout solver + checks for the chirped-SFG setups (brain/physics/layout).

One spec -> one solved geometry (mm, table top z = 0) that everything else reads: the to-scale build plan, the
bill of materials, the check report, the build steps and the Blender render.

Parts are a generic metric library (25 mm M6 grid); dimensions are typical of standard optomechanics, not any
vendor's part. Each placed assembly is a list of oriented boxes (optic, mount, adjusters, post, holder, base),
used both for drawing and for the collision / clipping checks.
"""
import math

import numpy as np

# ---------------------------------------------------------------- parts (mm) ------------------------------------
# optic (w, h, t): w along the optic's horizontal axis, h vertical; ca: clear-aperture half sizes (w, h);
# plate: mount body (w, h, d); adj: adjuster depth behind the plate; base: clamp base (length, width);
# zoff: vertical offsets of (optic, mount) - used for the D-cut pickoff
PARTS = {
    "M1":   dict(name="1英寸反射镜 + 调整架", optic=(25.4, 25.4, 6.0), ca=(11.4, 11.4), plate=(38, 38, 13), adj=16, base=(50, 25)),
    "M05":  dict(name="半英寸反射镜 + 调整架", optic=(12.7, 12.7, 6.0), ca=(5.7, 5.7), plate=(25, 25, 10), adj=12, base=(40, 20)),
    "MD":   dict(name="半英寸取样镜（镜架下置）", optic=(12.7, 12.7, 6.0), ca=(5.7, 5.7), plate=(25, 25, 10), adj=12,
                 base=(40, 20), zoff=(0.0, -6.5)),
    "BS1":  dict(name="1英寸分束片 + 调整架", optic=(25.4, 25.4, 3.0), ca=(11.4, 11.4), plate=(38, 38, 13), adj=16, base=(50, 25)),
    "DM1":  dict(name="1英寸双色镜 + 调整架", optic=(25.4, 25.4, 3.0), ca=(11.4, 11.4), plate=(38, 38, 13), adj=16, base=(50, 25)),
    "F1":   dict(name="1英寸滤光片（固定镜座）", optic=(25.4, 25.4, 3.0), ca=(11.4, 11.4), plate=(36, 36, 8), adj=0, base=(50, 25)),
    "G50":  dict(name="反射光栅 50×50 mm + 转台", optic=(50, 50, 10), ca=(24, 24), plate=(62, 62, 16), adj=0, base=(75, 75)),
    "G100": dict(name="反射光栅 100×50 mm + 转台", optic=(100, 50, 12), ca=(48, 24), plate=(112, 62, 16), adj=0, base=(110, 75)),
    "G30":  dict(name="反射光栅 30×30 mm + 转台", optic=(30, 30, 8), ca=(14, 14), plate=(42, 42, 14), adj=0, base=(60, 60)),
    "ROOF": dict(name="屋脊反射镜（下折 15 mm）", optic=(60, 30, 4), ca=(29, 14), plate=(66, 40, 12), adj=0, base=(60, 40)),
    "BBO":  dict(name="BBO 晶体 10×10×1 mm + 转动座", optic=(10, 10, 1.0), ca=(4.5, 4.5), plate=(25.4, 25.4, 8), adj=0, base=(40, 40)),
    "GLS":  dict(name="SF11 玻璃块 12×12×46 mm + 夹持座", optic=(12, 12, 46.0), ca=(5.5, 5.5), plate=(30, 12, 50), adj=0, base=(60, 30)),
    "L1":   dict(name="1英寸透镜（固定镜座）", optic=(25.4, 25.4, 4.0), ca=(11.4, 11.4), plate=(36, 36, 8), adj=0, base=(50, 25)),
    "L2":   dict(name="2英寸透镜（固定镜座）", optic=(50.8, 50.8, 6.0), ca=(23, 23), plate=(62, 62, 10), adj=0, base=(60, 40)),
    "OAP":  dict(name="2英寸离轴抛物面镜", optic=(50.8, 50.8, 20.0), ca=(23, 23), plate=(60, 60, 18), adj=0, base=(60, 50)),
    "WP":   dict(name="1英寸波片（旋转镜座）", optic=(25.4, 25.4, 2.0), ca=(11.4, 11.4), plate=(45, 45, 12), adj=0, base=(50, 25)),
    "WOL":  dict(name="沃拉斯顿棱镜（旋转镜座）", optic=(10, 10, 14.0), ca=(4.5, 4.5), plate=(40, 40, 16), adj=0, base=(50, 25)),
    "WDG":  dict(name="玻璃楔 25 mm（可平移）", optic=(25.4, 25.4, 5.0), ca=(11.4, 11.4), plate=(36, 36, 8), adj=0, base=(50, 25)),
    "XT":   dict(name="非线性晶体（转动座）", optic=(10, 10, 0.5), ca=(4.5, 4.5), plate=(25.4, 25.4, 8), adj=0, base=(40, 40), focus=True),
    "ZNTE": dict(name="ZnTe 电光晶体", optic=(10, 10, 1.0), ca=(4.5, 4.5), plate=(25.4, 25.4, 8), adj=0, base=(40, 40), focus=True),
    "PPLN": dict(name="PPLN 晶体（温控炉）", optic=(10, 20, 20.0), ca=(4.5, 9.5), plate=(40, 40, 30), adj=0, base=(60, 40)),
    "CVBG": dict(name="啁啾体布拉格光栅 CVBG", optic=(12, 12, 50.0), ca=(5.5, 5.5), plate=(30, 30, 10), adj=12, base=(60, 30)),
    "AOPDF": dict(name="声光可编程色散滤波器 AOPDF", optic=(12, 12, 100.0), ca=(5.5, 5.5), plate=(40, 30, 110), adj=0, base=(120, 50)),
    "HCF":  dict(name="充气空芯光纤（1 m，含气室）", optic=(10, 10, 1000.0), ca=(4.5, 4.5), plate=(40, 40, 1010), adj=0, base=(1000, 40),
                 focus=True, center_post=True),
    "PRISM": dict(name="SF11 棱镜（平移台调插入量）", optic=(25, 25, 25.0), ca=(11, 11), plate=(35, 30, 30), adj=0, base=(50, 40)),
    "DCM":  dict(name="高 TOD 啁啾镜（长条 120 mm）", optic=(120, 25, 6.0), ca=(59, 11.4), plate=(126, 32, 10), adj=0, base=(80, 30)),
    "PY":   dict(name="热释电探测器", body=(40, 40, 120)),
    "AOM":  dict(name="声光调制器 AOM", optic=(10, 10, 40.0), ca=(4.5, 4.5), plate=(40, 30, 45), adj=0, base=(60, 40), focus=True),
    "STR":  dict(name="光栅展宽器（示意方块）", body=(400, 200, 140)),
    "XC":   dict(name="互相关测量（三次谐波）", body=(200, 150, 120)),
    "SAMP": dict(name="样品（气-水界面槽）", body=(80, 80, 60)),
    "MPC":  dict(name="（建议）SPM 光谱预压缩（体材料多通池）", body=(300, 120, 140)),
    "FROG": dict(name="瞬态光栅 FROG", body=(220, 150, 120)),
    "SLM":  dict(name="透射式液晶 SLM（640 像素，16 mm）", optic=(16, 12, 3.0), ca=(8, 6), plate=(60, 50, 20), adj=0, base=(60, 40),
                 focus=True),
    "PD":   dict(name="光电二极管", body=(30, 30, 110)),
    "BPD":  dict(name="平衡探测器", body=(80, 60, 120)),
    "OPA":  dict(name="光学参量放大器 OPA", body=(450, 250, 150)),
    "OPO":  dict(name="光学参量振荡器 OPO", body=(500, 300, 160)),
    "MIC":  dict(name="倒置显微镜（扫描头）", body=(320, 320, 420)),
    "SHG":  dict(name="倍频模块（BBO）", body=(120, 80, 120)),
    "STG":  dict(name="线性平移台（行程 25 mm）", body=(100, 110, 25), travel=25.0),
    "DUMP": dict(name="光束收集器", body=(30, 50, 110)),
    "SPEC": dict(name="光谱仪（入口狭缝）", body=(220, 160, 120)),
    "LAS":  dict(name="激光输出端（示意）", body=(380, 170, 120)),
}
POST_R, HOLDER_R, HOLDER_H, BASE_T = 6.35, 12.5, 50.0, 8.0
TABLE = dict(w=2400.0, d=1500.0, pitch=25.0)
BEAM_W = 3.0          # assumed 1/e² beam radius, mm (≈6 mm diameter amplifier beam)
CLEAR = 1.5           # pass if apertures / obstacles stay ≥ 1.5 w from the beam axis (≥ 99 % power)
WARN = 2.5            # below 2.5 w: passes, but flagged as tight
Z = 100.0             # beam height above the table
DZ = 15.0             # roof mirror drop between the two compressor passes
LAMS = [770e-9 + 7.5e-9 * i for i in range(9)]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def frame(n):
    """Rotation whose local z is n and local x horizontal."""
    n = unit(n)
    x = np.cross(n, [0, 0, 1.0])
    x = unit(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    return np.stack([x, np.cross(n, x), n], axis=1)


class Box:
    def __init__(self, c, half, R=np.eye(3), role=""):
        self.c, self.h, self.R, self.role = np.asarray(c, float), np.asarray(half, float), np.asarray(R, float), role

    def corners(self):
        s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        return self.c + (s * self.h) @ self.R.T

    def dist(self, p):
        """Distance from point(s) p to the box surface (0 inside)."""
        q = (np.atleast_2d(p) - self.c) @ self.R
        return np.linalg.norm(np.maximum(np.abs(q) - self.h, 0), axis=1)


def obb_overlap(a, b, eps=0.2):
    """Separating-axis test for two oriented boxes (shrunk by eps mm so touching faces do not count)."""
    axes = [a.R[:, i] for i in range(3)] + [b.R[:, i] for i in range(3)]
    axes += [np.cross(a.R[:, i], b.R[:, j]) for i in range(3) for j in range(3)]
    t = b.c - a.c
    for ax in axes:
        nrm = np.linalg.norm(ax)
        if nrm < 1e-9:
            continue
        ax = ax / nrm
        if abs(t @ ax) > np.sum((a.h - eps) * np.abs(a.R.T @ ax)) + np.sum((b.h - eps) * np.abs(b.R.T @ ax)):
            return False
    return True


class Layout:
    def __init__(self, setup):
        self.setup = setup
        self.comps, self.beams, self.notes, self.design = [], [], [], []

    def optic(self, cid, part, P, n, label=None, step=0, arm="", on=None, z0=0.0):
        p = PARTS[part]
        P, n = np.asarray(P, float), unit(n)
        R = frame(n)
        w, h, t = p["optic"]
        pw, ph, pd = p["plate"]
        boxes = [Box(P - n * t / 2, (w / 2, h / 2, t / 2), R, "optic"),
                 Box(P - n * (t + pd / 2), (pw / 2, ph / 2, pd / 2), R, "mount")]
        for b, dz in zip(boxes, p.get("zoff", ())):
            b.c = b.c + np.array([0, 0, dz])
        if p.get("center_post"):   # the holder runs along the part instead of sitting behind it
            boxes[1] = Box(P - n * t / 2, (pw / 2, ph / 2, pd / 2), R, "mount")
        if p["adj"]:
            dz = p.get("zoff", (0, 0))[1]   # adjusters ride with the mount
            boxes.append(Box(P - n * (t + pd + p["adj"] / 2) + np.array([0, 0, dz]), (pw * 0.4, ph * 0.4, p["adj"] / 2), R,
                             "adjusters"))
        nxy = unit([n[0], n[1], 0]) if np.hypot(n[0], n[1]) > 1e-6 else np.array([1.0, 0, 0])
        foot = P - nxy * (t / 2 if p.get("center_post") else t + pd / 2)   # long transmissive parts are held mid-length
        top = min(b.corners()[:, 2].min() for b in boxes[:2])
        boxes += self._post(foot[:2], top, p["base"], nxy, z0)
        self.comps.append(dict(id=cid, part=part, label=label or p["name"], P=P, n=n, boxes=boxes, foot=foot[:2],
                               ca=p["ca"], R=R, step=step, arm=arm, on=on))
        return P

    def block(self, cid, part, c, label=None, step=0, arm=""):
        bw, bd, bh = PARTS[part]["body"]
        c = np.asarray(c, float)
        self.comps.append(dict(id=cid, part=part, label=label or PARTS[part]["name"], P=np.array([c[0], c[1], Z]), n=None,
                               boxes=[Box([c[0], c[1], bh / 2], (bw / 2, bd / 2, bh / 2), np.eye(3), "body")],
                               foot=c[:2], ca=None, R=np.eye(3), step=step, arm=arm, on=None))

    def _post(self, xy, top, base, nxy, z0=0.0):
        """Post + holder + clamping base standing on z0 (table top, or a stage carriage)."""
        x, y = xy
        hh = min(HOLDER_H, (top - z0) * 0.5)
        h = max(top - z0 - hh, 5.0)
        Rb = np.stack([nxy, np.cross([0, 0, 1.0], nxy), [0, 0, 1.0]], axis=1)
        return [Box([x, y, z0 + hh + h / 2], (POST_R, POST_R, h / 2), np.eye(3), "post"),
                Box([x, y, z0 + hh / 2], (HOLDER_R, HOLDER_R, hh / 2), np.eye(3), "holder"),
                Box([x, y, z0 + BASE_T / 2], (base[0] / 2, base[1] / 2, BASE_T / 2), Rb, "base")]

    def mirror(self, cid, part, P, d_in, d_out, **kw):
        return self.optic(cid, part, P, unit(unit(d_out) - unit(d_in)), **kw)

    def beam(self, pts, kind="ir", arm="", step=0, lam=None, ends=()):
        self.beams.append(dict(pts=[np.asarray(p, float) for p in pts], kind=kind, arm=arm, step=step, lam=lam,
                               ends=list(ends)))

    def comp(self, cid):
        return next(c for c in self.comps if c["id"] == cid)


def treacy(L, prefix, g1, G, lines_mm, alpha_deg, part1, part2, step, arm):
    """Double-pass Treacy compressor fed along +x at g1 (z = Z). Gratings centred between the two passes.
    Returns the central-ray path length inside the compressor (both passes)."""
    d = 1e-3 / lines_mm
    a = math.radians(alpha_deg)
    n1 = np.array([-math.cos(a), math.sin(a), 0])
    t1 = np.array([math.sin(a), math.cos(a), 0])
    hits = {}
    for lam in LAMS:
        ot = math.sin(a) - lam / d
        out = ot * t1 + math.sqrt(1 - ot * ot) * n1
        hits[lam] = g1 + (G / out.dot(n1)) * out
    c2 = hits[LAMS[4]]
    mid = np.array([0, 0, -DZ / 2])
    L.optic(prefix + "G1", part1, g1 + mid, n1, label=f"{prefix} 臂光栅 1（{lines_mm} l/mm）", step=step, arm=arm)
    L.optic(prefix + "G2", part2, c2 + mid, -n1, label=f"{prefix} 臂光栅 2", step=step, arm=arm)
    xr = max(g1[0], c2[0]) + 90.0
    yr = float(np.mean([p[1] for p in hits.values()]))
    L.optic(prefix + "RF", "ROOF", [xr, yr, Z - DZ / 2], [-1, 0, 0], label=f"{prefix} 臂屋脊镜", step=step, arm=arm)
    for lam, p2 in hits.items():
        for z in (Z, Z - DZ):
            L.beam([[g1[0], g1[1], z], [p2[0], p2[1], z], [xr, p2[1], z]], kind="fan", arm=arm, step=step, lam=lam,
                   ends=[prefix + "G1", prefix + "G2", prefix + "RF"])
        L.beam([[xr, p2[1], Z], [xr, p2[1], Z - DZ]], kind="fan", arm=arm, step=step, lam=lam, ends=[prefix + "RF"])
    beta = math.degrees(math.asin(abs(math.sin(a) - 800e-9 / d)))
    spread = np.linalg.norm(hits[LAMS[0]] - hits[LAMS[-1]])
    L.notes.append(f"{prefix} 臂压缩器：{lines_mm} l/mm，入射 {alpha_deg:.0f}°，衍射 {beta:.1f}°（800 nm），垂直间距 {G:.0f} mm，"
                   f"770–830 nm 在 G2 上展开 {spread:.1f} mm")
    inner = 2 * (np.linalg.norm(c2[:2] - g1[:2]) + (xr - c2[0])) + DZ
    zl = Z - DZ
    central = [g1, c2, [xr, c2[1], Z], [xr, c2[1], zl], [c2[0], c2[1], zl], [g1[0], g1[1], zl]]
    return inner, [np.asarray(p, float) for p in central]


def plen(pts):
    return float(sum(np.linalg.norm(np.subtract(pts[i + 1], pts[i])) for i in range(len(pts) - 1)))


def build(setup, pick="MD", g2_part=None, solve=True, ALPHA=45.0):
    """Solve the layout. pick / g2_part let the report show a naive first draft (half-inch pickoff, 50 mm G2)."""
    L = Layout(setup)
    zl = Z - DZ
    X = np.array([850.0, 0, zl])                    # BBO
    FA, FB = np.array([-600.0, 18, zl]), np.array([-500.0, -17, zl])
    L.block("LAS", "LAS", [-980, 560], label="放大器输出（未压缩）" if setup == "paper" else "傅里叶极限 40 fs 输出", step=1)
    src, BS = np.array([-780.0, 560, Z]), np.array([-720.0, 560, Z])
    L.mirror("BS", "BS1", BS, [1, 0, 0], [0, -1, 0], label="分束片", step=1)
    L.beam([src, BS], arm="in", step=1, ends=["BS"])
    # ---- arm A: compressor (paper) / grating pair (proposed), pickoff, delay line, FA ----
    if setup == "paper":
        g1 = np.array([450.0, 560, Z])
        innerA, cenA = treacy(L, "A", g1, 333.0, 1500, ALPHA, "G50", g2_part or "G100", 2, "A")
        PA = np.array([-150.0, 560, zl])
    else:
        g1 = np.array([100.0, 560, Z])
        innerA, cenA = treacy(L, "A", g1, 60.0, 300, 35.0, "G30", g2_part or "G30", 2, "A")
        PA = np.array([-300.0, 560, zl])
    L.beam([BS, g1], arm="A", step=2, ends=["BS", "AG1"])
    L.beam([[g1[0], g1[1], zl], PA], arm="A", step=3, ends=["AG1", "PA"])
    yA, yR, x_nom = 300.0, 220.0, 450.0
    pre_A = np.linalg.norm(g1 - BS) + innerA + np.linalg.norm(g1[:2] - PA[:2])
    arm_a = lambda xs: [PA, [PA[0], yA, zl], [xs, yA, zl], [xs, yR, zl], [FA[0], yR, zl], FA]
    LA = lambda xs: pre_A + plen(arm_a(xs)) + np.linalg.norm(X - FA)
    # ---- arm B ----
    MB1 = np.array([-720.0, -550, Z])
    if setup == "paper":
        g1b = np.array([450.0, -550, Z])
        innerB, cenB = treacy(L, "B", g1b, 277.0, 1500, ALPHA, "G50", g2_part or "G100", 4, "B")
        PB = np.array([-420.0, -550, zl])
        B = [PB, [-420, -250, zl], [FB[0], -250, zl], FB]
        LB = lambda u: np.linalg.norm(MB1 - BS) + np.linalg.norm(g1b - MB1) + innerB + np.linalg.norm(g1b[:2] - PB[:2]) + plen(B) + np.linalg.norm(X - FB)
        u = None
    else:
        # U-fold in arm B whose turning point u is solved so that both arms match with the stage at mid travel
        def route_b(u):
            return [MB1, [u, -550, Z], [u, -450, Z], [FB[0], -450, Z], [FB[0], FB[1], Z]]
        LB = lambda u: np.linalg.norm(MB1 - BS) + plen(route_b(u)) + np.linalg.norm(X - np.array([FB[0], FB[1], Z]))
    # ---- solve the free length ----
    if setup == "paper":
        x_stage = x_nom + (LB(None) - LA(x_nom)) / 2 if solve else x_nom
        L.path = dict(A=float(LA(x_stage)), B=float(LB(None)), free="延迟平移台位置 x", value=float(x_stage),
                      diff_nominal=float(LA(x_nom) - LB(None)))
    else:
        x_stage = x_nom
        u0 = 0.0
        u = u0 + (LA(x_stage) - LB(u0)) / 2 if solve else u0
        L.path = dict(A=float(LA(x_stage)), B=float(LB(u)), free="B 臂 U 形折返位置 x", value=float(u),
                      diff_nominal=float(LA(x_stage) - LB(u0)))
    A = arm_a(x_stage)
    # arm A optics
    L.mirror("PA", pick, PA, [-1, 0, 0], np.subtract(A[1], PA), label="A 臂取样镜", step=3, arm="A")
    L.block("STG", "STG", [x_stage + 20, (yA + yR) / 2], label="延迟平移台", step=3)
    for k, nm in enumerate(("MA1", "RA1", "RA2", "MA2"), start=1):
        on = "STG" if nm in ("RA1", "RA2") else None
        L.mirror(nm, "M1", A[k], np.subtract(A[k], A[k - 1]), np.subtract(A[k + 1], A[k]), step=3, arm="A",
                 label={"RA1": "延迟线镜 1", "RA2": "延迟线镜 2"}.get(nm, f"A 臂反射镜 {nm}"), on=on, z0=25.0 if on else 0.0)
    L.beam(A, arm="A", step=3, ends=["PA", "MA1", "RA1", "RA2", "MA2", "FA"])
    # arm B optics
    L.mirror("MB1", "M1", MB1, [0, -1, 0], [1, 0, 0], step=4, arm="B", label="B 臂反射镜 MB1")
    L.beam([BS, MB1], arm="B", step=4, ends=["BS", "MB1"])
    if setup == "paper":
        L.beam([MB1, g1b], arm="B", step=4, ends=["MB1", "BG1"])
        L.beam([[g1b[0], g1b[1], zl], PB], arm="B", step=4, ends=["BG1", "PB"])
        L.mirror("PB", pick, PB, [-1, 0, 0], np.subtract(B[1], PB), label="B 臂取样镜", step=4, arm="B")
        L.mirror("MB2", "M1", B[1], np.subtract(B[1], B[0]), np.subtract(B[2], B[1]), step=4, arm="B", label="B 臂反射镜 MB2")
        L.mirror("MB3", "M1", B[2], np.subtract(B[2], B[1]), np.subtract(B[3], B[2]), step=4, arm="B", label="B 臂反射镜 MB3")
        L.optic("SP", "F1", [FB[0], -140, zl], [0.17, -1, 0], label="短通滤光片", step=4, arm="B")
        L.beam(B, arm="B", step=4, ends=["PB", "MB2", "MB3", "SP", "FB"])
        pB = B
    else:
        Bp = route_b(u)
        L.optic("GLS", "GLS", [-620 + 23, -550, Z], [1, 0, 0], label="SF11 玻璃块", step=4, arm="B")
        for k, nm in enumerate(("UB1", "UB2", "MB2"), start=1):
            L.mirror(nm, "M1", Bp[k], np.subtract(Bp[k], Bp[k - 1]), np.subtract(Bp[k + 1], Bp[k]), step=4, arm="B",
                     label={"UB1": "B 臂折返镜 1", "UB2": "B 臂折返镜 2"}.get(nm, "B 臂反射镜 MB2"))
        L.beam(Bp, arm="B", step=4, ends=["MB1", "GLS", "UB1", "UB2", "MB2", "FB"])
        pB = Bp
    # final steering + BBO
    for nm, P_, prev, arm in (("FA", A[-1], A[-2], "A"), ("FB", pB[-1], pB[-2], "B")):
        P_ = np.asarray(P_, float)
        L.mirror(nm, "M05", P_, P_ - np.asarray(prev, float), X - P_, step=5, arm=arm, label=f"{arm} 臂转向镜（半英寸）")
        L.beam([P_, X], arm=arm, step=5, ends=[nm, "BBO"])
        L.beam([X, X + unit(X - P_) * 280], arm=arm, step=6, ends=["BBO", "DM", "DUMP"])
    ang = math.degrees(math.atan2(FA[1] - X[1], X[0] - FA[0]) + math.atan2(X[1] - FB[1], X[0] - FB[0]))
    L.notes.append(f"BBO 处两束基频光的交叉角 {ang:.2f}°（paper：1°）")
    L.optic("BBO", "BBO", X, [-1, 0, 0], label="BBO 晶体", step=5)
    D = np.array([1000.0, 0, zl])
    L.mirror("DM", "DM1", D, [1, 0, 0], [0, -1, 0], label="双色镜", step=6)
    L.block("DUMP", "DUMP", [1160, 0], label="光束收集器", step=6)
    S = np.array([1000.0, -330, zl])
    L.block("SPEC", "SPEC", [1000, -420], label="光谱仪", step=6)
    L.beam([X, D, S], kind="sfg", step=6, ends=["BBO", "DM", "SPEC"])
    L.X = X
    # central-ray paths (laser exit -> BBO) for the animation; both arms have the same length by construction
    head = [src, BS]
    if setup == "paper":
        pa = head + cenA + [PA] + [np.asarray(p, float) for p in A[1:]] + [X]
        pb = head + [MB1] + cenB + [PB] + [np.asarray(p, float) for p in B[1:]] + [X]
    else:
        pa = head + cenA + [PA] + [np.asarray(p, float) for p in A[1:]] + [X]
        pb = head + [np.asarray(p, float) for p in route_b(u)] + [X]
    L.paths = dict(A=[np.asarray(p, float) for p in pa], B=[np.asarray(p, float) for p in pb], SFG=[X, D, S])
    return L


# ---------------------------------------------------------------- checks ----------------------------------------
def holes_near(xy):
    """(row, col, offset) of the nearest M6 hole; rows count from the front edge (y = -d/2), cols from the left."""
    p = TABLE["pitch"]
    ix = round((xy[0] + TABLE["w"] / 2 - p / 2) / p)
    iy = round((xy[1] + TABLE["d"] / 2 - p / 2) / p)
    hx, hy = -TABLE["w"] / 2 + p / 2 + ix * p, -TABLE["d"] / 2 + p / 2 + iy * p
    return int(iy) + 1, int(ix) + 1, (float(xy[0] - hx), float(xy[1] - hy))


def check(L):
    res = []
    w = BEAM_W

    def add(kind, status, what, detail):
        res.append(dict(kind=kind, status=status, what=what, detail=detail))
    # 1. beam footprint inside the clear aperture of every optic it reflects from / passes through
    for c in L.comps:
        if c["ca"] is None:
            continue
        n = c["R"][:, 2]
        pts = [p for b in L.beams if c["id"] in b["ends"] for p in b["pts"]
               if abs((p - c["P"]) @ n) < 8 and np.linalg.norm(p - c["P"]) < 80]
        if c["part"] == "GLS" or (c["part"] in ("AOPDF", "HCF")):
            pts = [c["P"]]
        if PARTS[c["part"]].get("focus"):   # the beam is focused here; the fixed-w aperture rule does not apply
            add("通光孔径", "pass", c["label"], "聚焦位置，按会聚光束另行设计（检查跳过）")
            continue
        if not pts:
            continue
        q = np.array([(p - c["P"]) @ c["R"] for p in pts])
        need = np.abs(q[:, 0]).max() + CLEAR * w, np.abs(q[:, 1]).max() + CLEAR * w
        cax, cay = c["ca"]
        margin = min(cax - need[0], cay - need[1])
        add("通光孔径", "pass" if margin >= 0 else "fail", c["label"],
            f"光斑占用 ±{need[0]:.1f} × ±{need[1]:.1f} mm（含 {CLEAR}w），通光 ±{cax:.1f} × ±{cay:.1f} mm，余量 {margin:+.1f} mm")
    # 2. beams passing other components
    worst = {}
    for b in L.beams:
        for i in range(len(b["pts"]) - 1):
            p, q = b["pts"][i], b["pts"][i + 1]
            s = p + (q - p) * np.linspace(0.01, 0.99, max(3, int(np.linalg.norm(q - p) / 2.0)))[:, None]
            for c in L.comps:
                if c["id"] in b["ends"]:
                    continue
                d = min(bx.dist(s).min() for bx in c["boxes"])
                key = (c["id"], b["arm"], b["kind"])
                if d < WARN * w and d < worst.get(key, 1e9):
                    worst[key] = d
    for (cid, arm, kind), d in sorted(worst.items(), key=lambda kv: kv[1]):
        who = {"A": "A 臂", "B": "B 臂", "in": "入射", "P": "探测"}.get(arm) or {"sfg": "和频", "thz": "太赫兹"}.get(kind, "输出")
        who += "（光谱展开段）" if kind == "fan" else ""
        add("光束遮挡", "fail" if d < CLEAR * w else "warn", L.comp(cid)["label"],
            f"{who}光束轴线离它只有 {d:.1f} mm（要求 ≥ {CLEAR * w:.1f}，宽松 ≥ {WARN * w:.1f}）")
    # 3. mechanical collisions
    n_hit = 0
    for i, a in enumerate(L.comps):
        for b in L.comps[i + 1:]:
            if a.get("on") == b["id"] or b.get("on") == a["id"]:
                continue
            hit = {f"{x.role}/{y.role}" for x in a["boxes"] for y in b["boxes"] if obb_overlap(x, y)}
            if hit:
                n_hit += 1
                add("机械干涉", "fail", f"{a['label']} ↔ {b['label']}", "重叠部件：" + "、".join(sorted(hit)))
    if not n_hit:
        add("机械干涉", "pass", f"全部 {len(L.comps)} 个元件", "两两之间没有重叠")
    # 4. on the table
    off = [c["label"] for c in L.comps
           if np.any(np.abs(np.concatenate([bx.corners()[:, :2] for bx in c["boxes"]])) > [TABLE["w"] / 2, TABLE["d"] / 2])]
    add("台面范围", "fail" if off else "pass", "、".join(off) or "全部元件", "超出台面边缘" if off else "都在台面内")
    # 5. arm lengths
    p = L.path
    if p:
        ra, rb = p.get("routes", ("A", "B"))
        msg = (f"{ra} 路 {p['A']:.1f} mm，{rb} 路 {p['B']:.1f} mm。"
               f"「{p['free']}」取初值{'' if 'init' not in p else f' {p[chr(105)+chr(110)+chr(105)+chr(116)]:.1f} mm'}时两路相差 {p['diff_nominal']:+.1f} mm，求解后取 {p['value']:.1f} mm")
        if any(c["part"] == "STG" for c in L.comps) and p.get("var") == "xs":
            tr = PARTS["STG"]["travel"]
            msg += f"（平移台行程 ±{tr / 2:.1f} mm，补不了 {abs(p['diff_nominal']) / 2:.0f} mm 的差，所以要挪底座）"
        add("光程平衡", "pass", "两臂光程", msg)
    # 6. interferometer arms that must match (the copies' delay is set by a stage, not by the layout)
    for ra, rb, tol, what in getattr(L, "equal", []):
        la, lb = plen(L.routes[ra]["pts"]), plen(L.routes[rb]["pts"])
        add("臂长一致", "pass" if abs(la - lb) <= tol else "fail", what,
            f"{ra} {la:.1f} mm，{rb} {lb:.1f} mm，相差 {la - lb:+.1f} mm（允许 ±{tol:.1f} mm）")
    order = {"fail": 0, "warn": 1, "pass": 2}
    return sorted(res, key=lambda r: (order[r["status"]], r["kind"]))


def bom(L):
    rows = {}
    for c in L.comps:
        rows.setdefault(c["part"], []).append(c["id"])
    return [dict(part=k, name=PARTS[k]["name"], qty=len(v), ids=v) for k, v in rows.items()]


def placements(L):
    out = []
    for c in L.comps:
        r, col, off = holes_near(c["foot"])
        yaw = None if c["n"] is None else (math.degrees(math.atan2(c["n"][1], c["n"][0])) % 360)
        out.append(dict(id=c["id"], label=c["label"], part=c["part"], step=c["step"], x=float(c["foot"][0]),
                        y=float(c["foot"][1]), row=r, col=col, dx=off[0], dy=off[1], z=float(c["P"][2]), yaw=yaw,
                        on=c.get("on")))
    return sorted(out, key=lambda o: (o["step"], o["id"]))


def to_json(L):
    return dict(setup=L.setup, table=TABLE, beam_w=BEAM_W, z=Z,
                comps=[dict(id=c["id"], part=c["part"], label=c["label"], P=c["P"].tolist(),
                            n=None if c["n"] is None else c["n"].tolist(), step=c["step"], arm=c["arm"],
                            boxes=[dict(c=b.c.tolist(), h=b.h.tolist(), R=b.R.tolist(), role=b.role) for b in c["boxes"]])
                       for c in L.comps],
                beams=[dict(pts=[p.tolist() for p in b["pts"]], kind=b["kind"], arm=b["arm"], step=b["step"], lam=b["lam"])
                       for b in L.beams],
                path=L.path, notes=L.notes,
                paths={k: [p.tolist() for p in v] for k, v in L.paths.items()},
                path_len={k: plen(v) for k, v in L.paths.items()})
