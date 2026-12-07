"""Dispersion checks for a solved layout: what each arm does to the pulse, from the parts actually drawn.

Opt-in per spec with sp["disp"] = dict(arms=("A", "B"), tau0=40, lam0=800, input=None|phi, glass={id: (material, mm)}).
Each route's nodes are walked: treacy macros -> grating pair (lines, α, G); transmissive parts -> material
(PART_GLASS, or the spec's override); the route length -> air. Checks added to LY.check's list:
  群延迟  : material group delay the geometric balance does not see, vs the delay stage travel
  色散配对: GDD of the two arms must cancel; predicted SFG peak vs a perfectly paired arm
  TOD 同号: the pairing rule φ_A(Ω) = −φ_B(−Ω) wants TOD equal in sign and size; the gain from fixing it
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ideas"))
import disp as D        # noqa: E402
import engine as E      # noqa: E402
from layout import PARTS  # noqa: E402

# material and length (mm) of transmissive parts; BS1 is crossed at 45° (path ≈ t / cos 28° inside FS)
PART_GLASS = {"GLS": ("SF11", None), "WDG": ("SF11", None), "BS1": ("FS", 3.0 / math.cos(math.radians(28))),
              "F1": ("FS", 3.0), "L1": ("N-BK7", None), "L2": ("N-BK7", None), "BBO": ("BBO", 0.5), "WP": ("FS", 2.0)}


def _transmits(pts, i):
    if i == 0 or i >= len(pts) - 1:
        return True
    a, b = np.asarray(pts[i]) - np.asarray(pts[i - 1]), np.asarray(pts[i + 1]) - np.asarray(pts[i])
    return np.linalg.norm(np.cross(a, b)) < 1e-6 * np.linalg.norm(a) * np.linalg.norm(b)


def arm_terms(L, sp, arm):
    """[(label, phi, material, length_mm)] for one route, stopping at the merge element."""
    cfg = sp["disp"]
    els = sp["elements"]
    R = L.routes[arm]
    terms = []
    if cfg.get("input") is not None:
        terms.append(("输入（共用）", cfg["input"], None, 0.0))
    seen = set()
    for node in R["r"]["nodes"]:
        if isinstance(node, dict) and node.get("macro") == "treacy":
            terms.append((f"{node['prefix']} 光栅对 {node['lines']} l/mm, {node['alpha']:.1f}°, G {node['G']:.1f} mm",
                          D.treacy(node["lines"], node["alpha"], node["G"]), None, 0.0))
        elif isinstance(node, str) and node in els and node not in seen:
            seen.add(node)
            e = els[node]
            mat = cfg.get("glass", {}).get(node) or PART_GLASS.get(e["part"])
            if not mat:
                continue
            if e["part"] == "BS1":
                i = R["ids"].index(node)
                if not _transmits(R["pts"], i):
                    continue
            m, t = mat
            t = PARTS[e["part"]]["optic"][2] if t is None else t
            terms.append((f"{e.get('label', node)}（{m} {t:.1f} mm）", D.glass(m, t), m, t))
        if node == sp.get("merge"):
            break
    air = E.route_len(L, arm, sp.get("merge"))
    terms.append((f"空气 {air:.0f} mm", D.glass("air", air), "air", air))
    return terms


def arm_phase(terms):
    return D.chain(*[t[1] for t in terms])


def excess_delay_mm(terms, w0):
    """Material group delay beyond the geometric length, as an equivalent air path (mm)."""
    x = 0.0
    for _, phi, m, t in terms:
        if m:
            ng = D.taylor(D.glass(m, 1.0), w0)["GD"] * D.C_MM_FS
            x += (ng - 1) * t
    return x


def _sfg_peak(phA, phB, w0, tau0, gdd=10000.0):
    import chirpmix as cm
    T = max(24000.0, 8 * 4 * math.log(2) * abs(gdd) / tau0)
    g = cm.Grid(T=T, N=int(2 ** math.ceil(math.log2(T / 1.5))))
    E0 = g.ft(cm.tl_pulse(g, tau0))

    def field(phi):
        w = w0 + g.w
        with np.errstate(invalid="ignore"):
            ph = phi(np.where(w > 0.5, w, 0.5))
        t = D.taylor(phi, w0)
        ph = ph - phi(w0) - t["GD"] * g.w
        ok = np.isfinite(ph) & (np.abs(g.w) < 0.6)
        return g.ift(E0 * ok * np.exp(-1j * np.where(ok, ph, 0.0)))
    eA = field(phA)
    EB = g.ft(field(phB))
    best = None
    for d in np.arange(-300, 301, 20.0):
        S = np.abs(g.ft(eA * g.ift(EB * np.exp(-1j * d * g.w)))) ** 2
        if best is None or S.max() > best[1].max():
            best = (d, S)
    return float(best[1].max()), float(cm.fwhm(g.nu, best[1] / best[1].max()))


def check(L, sp):
    cfg = sp.get("disp")
    if not cfg:
        return [], None
    w0 = D.w_of(cfg.get("lam0", 800.0))
    tau0 = cfg.get("tau0", 40.0)
    a, b = cfg.get("arms", ("A", "B"))
    TA, TB = arm_terms(L, sp, a), arm_terms(L, sp, b)
    pA, pB = arm_phase(TA), arm_phase(TB)
    tA, tB = D.taylor(pA, w0), D.taylor(pB, w0)
    res = []
    add = lambda kind, st, what, det: res.append(dict(kind=kind, status=st, what=what, detail=det))
    # 1. group delay the geometric balance does not see
    xa, xb = excess_delay_mm(TA, w0), excess_delay_mm(TB, w0)
    la, lb = E.route_len(L, a, sp.get("merge")), E.route_len(L, b, sp.get("merge"))
    dx = (xb + lb) - (xa + la)      # optical (group) path B − A
    stage = [c for c in L.comps if c["part"] == "STG"]
    half = PARTS["STG"]["travel"] / 2
    move = dx / 2     # a double-pass delay line moves half the path difference
    st = "pass" if abs(move) <= 0.3 * half else "warn" if abs(move) <= half else "fail"
    add("群延迟", st, "两臂时间重合",
        f"材料多出的群延迟：{a} 臂 {xa:.1f} mm、{b} 臂 {xb:.1f} mm（等效空气光程）；几何光程 {a} {la:.1f} / {b} {lb:.1f} mm。"
        f"群光程差 {dx:+.1f} mm，延迟台要{'后' if move > 0 else '前'}移 {abs(move):.1f} mm 才能重合"
        + (f"（行程 ±{half:.1f} mm{'，不够' if st == 'fail' else ''}）" if stage else ""))
    # 2. GDD pairing and predicted SFG
    mean = (abs(tA["GDD"]) + abs(tB["GDD"])) / 2
    pk, fw = _sfg_peak(pA, pB, w0, tau0, mean)
    sgn = 1 if tA["GDD"] < 0 else -1
    pk0, fw0 = _sfg_peak(D.poly(-sgn * mean, 0, w0=w0), D.poly(sgn * mean, 0, w0=w0), w0, tau0, mean)
    pkg, _ = _sfg_peak(D.poly(tA["GDD"], 0, w0=w0), D.poly(tB["GDD"], 0, w0=w0), w0, tau0, mean)
    rel, relg = pk / pk0, pkg / pk0       # full phase / GDD only, against a perfectly paired GDD-only arm
    add("色散配对", "pass" if relg >= 0.95 else "warn" if relg >= 0.85 else "fail", f"{a} / {b} 臂 GDD",
        f"{a} 臂 GDD {tA['GDD']:+.0f} fs²、TOD {tA['TOD']:+.0f} fs³；{b} 臂 GDD {tB['GDD']:+.0f} fs²、TOD {tB['TOD']:+.0f} fs³；"
        f"GDD 失配 {100 * (tA['GDD'] + tB['GDD']) / mean:+.1f}%（只看 GDD，峰值 {100 * relg:.0f}%）。按全阶相位预测和频谱宽 {fw:.1f} cm⁻¹、峰值为理想配对的 {100 * rel:.0f}%"
        f"（理想配对 ±{mean:.0f} fs²、无 TOD：{fw0:.1f} cm⁻¹）")
    # 3. TOD sign rule
    same = tA["TOD"] * tB["TOD"] > 0
    big = max(abs(tA["TOD"]), abs(tB["TOD"]))
    if same:
        add("TOD 同号", "pass", "配对规则 φ_A(Ω) = −φ_B(−Ω)", f"两臂 TOD 同号（{tA['TOD']:+.0f} / {tB['TOD']:+.0f} fs³），奇数阶天然配对")
    else:
        pk2, fw2 = _sfg_peak(pA, D.chain(pB, D.poly(0, tA["TOD"] - tB["TOD"], w0=w0)), w0, tau0, mean)
        gain = pk2 / pk
        add("TOD 同号", "pass" if gain < 1.05 else "warn", "配对规则 φ_A(Ω) = −φ_B(−Ω)",
            f"两臂 TOD 反号（{tA['TOD']:+.0f} / {tB['TOD']:+.0f} fs³）。把 {b} 臂 TOD 改成和 {a} 臂相同，"
            f"谱宽 {fw:.1f} → {fw2:.1f} cm⁻¹、峰值 ×{gain:.2f}" + ("（这里 TOD 小，影响可忽略）" if gain < 1.05 else ""))
    info = dict(A=dict(terms=[t[0] for t in TA], **tA), B=dict(terms=[t[0] for t in TB], **tB), excess_mm=dict(A=xa, B=xb),
                sfg_fwhm=fw, sfg_peak_rel=rel, ideal_fwhm=fw0)
    return res, info
