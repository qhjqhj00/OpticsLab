"""Setup specs for the layout engine. Each spec(v) returns the elements and routes for free variables v;
spec.defaults holds the variables' starting values, spec.meta the page text. Coordinates in mm, table centre 0."""
import numpy as np

from layout import DZ, Z, unit

zl = Z - DZ
SPECS = {}


def register(name, title, intro, **defaults):
    def deco(fn):
        fn.defaults, fn.meta, fn.key = defaults, dict(title=title, intro=intro), name
        SPECS[name] = fn
        return fn
    return deco


def _detect(X, FA, FB, extra=None):
    """BBO -> dichroic -> spectrometer, the fundamentals on to a dump (shared by the SHBC setups)."""
    D, S = [1000.0, 0, zl], [1000.0, -330, zl]
    el = {
        "BBO": dict(part="BBO", at=X, kind="thru", n=[-1, 0, 0], label="BBO 晶体", step=5),
        "DM": dict(part="DM1", at=D, label="双色镜", step=6),
        "DUMP": dict(part="DUMP", at=[1160, 0], kind="block", label="光束收集器", step=6),
        "SPEC": dict(part="SPEC", at=[1000, -420], kind="block", label="光谱仪", step=6),
    }
    X_ = np.array(X, float)
    routes = {
        "SFG": dict(arm="", kind="sfg", step=6, nodes=["BBO", "DM", S], extra_ends=["SPEC"]),
        "A_out": dict(arm="A", step=6, nodes=["BBO", list(X_ + unit(X_ - np.array(FA, float)) * 280)], extra_ends=["DM", "DUMP"], animate=False),
        "B_out": dict(arm="B", step=6, nodes=["BBO", list(X_ + unit(X_ - np.array(FB, float)) * 280)], extra_ends=["DM", "DUMP"], animate=False),
    }
    return el, routes


def _arm_a_delay(xs, PA, FA, step=3):
    """Pickoff -> delay line on a stage at x = xs -> final steering mirror FA."""
    return {
        "PA": dict(part="MD", at=PA, label="A 臂取样镜", step=step, arm="A"),
        "MA1": dict(part="M1", at=[PA[0], 300, zl], label="A 臂反射镜 MA1", step=step, arm="A"),
        "STG": dict(part="STG", at=[xs + 20, 260], kind="block", label="延迟平移台", step=step),
        "RA1": dict(part="M1", at=[xs, 300, zl], label="延迟线镜 1", step=step, arm="A", on="STG", z0=25.0),
        "RA2": dict(part="M1", at=[xs, 220, zl], label="延迟线镜 2", step=step, arm="A", on="STG", z0=25.0),
        "MA2": dict(part="M1", at=[FA[0], 220, zl], label="A 臂反射镜 MA2", step=step, arm="A"),
        "FA": dict(part="M05", at=FA, label="A 臂转向镜（半英寸）", step=5, arm="A"),
    }


@register("paper", "Paper 光路（Courtney 2019 Fig. 1a）",
          "两个 1500 l/mm 双程压缩器（垂直间距 333 / 277 mm），A 臂带延迟线，B 臂带短通滤光片。光栅入射角和元件尺寸是假设值，paper 没有给出。",
          xs=450.0, alpha=45.0, g2="G100", pick="MD")
def paper(v):
    X, FA, FB = [850.0, 0, zl], [-600.0, 18, zl], [-500.0, -17, zl]
    src = [-780.0, 560, Z]
    el = {
        "LAS": dict(part="LAS", at=[-980, 560], kind="block", label="放大器输出（未压缩）", step=1),
        "BS": dict(part="BS1", at=[-720, 560], n=list(unit([-1, -1, 0])), label="分束片", step=1),
        "MB1": dict(part="M1", at=[-720, -550], label="B 臂反射镜 MB1", step=4, arm="B"),
        "PB": dict(part=v["pick"], at=[-420, -550, zl], label="B 臂取样镜", step=4, arm="B"),
        "MB2": dict(part="M1", at=[-420, -250, zl], label="B 臂反射镜 MB2", step=4, arm="B"),
        "MB3": dict(part="M1", at=[FB[0], -250, zl], label="B 臂反射镜 MB3", step=4, arm="B"),
        "SP": dict(part="F1", at=[FB[0], -140, zl], kind="thru", n=[0.17, -1, 0], label="短通滤光片", step=4, arm="B"),
        "FB": dict(part="M05", at=FB, label="B 臂转向镜（半英寸）", step=5, arm="B"),
    }
    el.update(_arm_a_delay(v["xs"], [-150.0, 560, zl], FA))
    el["PA"]["part"] = v["pick"]
    det_el, det_routes = _detect(X, FA, FB)
    el.update(det_el)
    comp = lambda pre, at, G, step: dict(macro="treacy", prefix=pre, at=at, G=G, lines=1500, alpha=v["alpha"], part1="G50",
                                         part2=v["g2"], step=step)
    routes = {
        "A": dict(arm="A", step=2, nodes=[src, "BS", comp("A", [450.0, 560], 333.0, 2), "PA", "MA1", "RA1", "RA2", "MA2", "FA", "BBO"]),
        "B": dict(arm="B", step=4, nodes=[src, "BS", "MB1", comp("B", [450.0, -550], 277.0, 4), "PB", "MB2", "MB3", "SP", "FB", "BBO"]),
    }
    routes.update(det_routes)
    return dict(name="paper", elements=el, routes=routes, merge="BBO", merge_note="paper：1°",
                anim=dict(A=dict(chirp_after="PA", sign=-1), B=dict(chirp_after="PB", sign=1), SFG=dict(color="sfg", speed=0.5)),
                focus="BBO", sub="800 nm 以深红色示意；光栅间光谱展开为伪彩色（长波深红 → 短波橙）",
                balance=dict(var="xs", routes=("A", "B"), stop="BBO", init=450.0, label="延迟平移台位置 x"),
                disp=dict(arms=("A", "B"), tau0=40.0, lam0=800.0, input=_stretched(v["alpha"])))


@register("paper_fix", "Courtney 光路 · TOD 同号改法（只改一个压缩器）",
          "共用展宽器和 A 臂压缩器（L+δ）不动；B 臂（L−δ）压缩器改入射角和间距，两个方程（GDD 反号、TOD 同号）正好定出这两个数。"
          "施工包沿用 paper 光路的 45° 假设：B 臂由 45°、277 mm 改为 36.6°、212.8 mm（若原文实际是反推的 51.3°，对应 40.8°、217.3 mm）。"
          "B 臂间距需要在光谱仪上细调（±0.5 mm 内）。",
          xs=450.0, alpha=45.0, g2="G100", pick="MD", alphaB=36.5786, GB=212.835)
def paper_fix(v):
    sp = paper(v)
    sp["name"] = "paper_fix"
    for nd in sp["routes"]["B"]["nodes"]:
        if isinstance(nd, dict) and nd.get("macro") == "treacy":
            nd["alpha"], nd["G"] = v["alphaB"], v["GB"]
    sp["disp"] = dict(arms=("A", "B"), tau0=40.0, lam0=800.0, input=_stretched(v["alpha"]))
    sp["notes"] = [f"B 臂压缩器 {v['alphaB']:.1f}°、G = {v['GB']:.1f} mm；A 臂 {v['alpha']:.1f}°、G = 333 mm"]
    return sp


def _stretched(alpha, L=305.0):
    """Amplifier output modelled as exactly undoing a 1500 l/mm compressor at L (the paper: L ≈ 305 mm gives TL)."""
    import disp as D
    t = D.treacy(1500, alpha, L)
    return lambda w: -t(w)


@register("proposed", "TOD 同号方案（main.m）",
          "A 臂 300 l/mm 光栅对（GDD<0，TOD>0），B 臂 SF11 玻璃块（GDD>0，TOD>0），不用滤光片。这是示意方案，器件参数待定。",
          u=0.0, xs=450.0)
def proposed(v):
    X, FA, FB = [850.0, 0, zl], [-600.0, 18, zl], [-500.0, -17, Z]
    src = [-780.0, 560, Z]
    u = v["u"]
    el = {
        "LAS": dict(part="LAS", at=[-980, 560], kind="block", label="傅里叶极限 40 fs 输出", step=1),
        "BS": dict(part="BS1", at=[-720, 560], n=list(unit([-1, -1, 0])), label="分束片", step=1),
        "MB1": dict(part="M1", at=[-720, -550], label="B 臂反射镜 MB1", step=4, arm="B"),
        "GLS": dict(part="GLS", at=[-597, -550], kind="thru", n=[1, 0, 0], label="SF11 玻璃块", step=4, arm="B"),
        "UB1": dict(part="M1", at=[u, -550], label="B 臂折返镜 1", step=4, arm="B"),
        "UB2": dict(part="M1", at=[u, -450], label="B 臂折返镜 2", step=4, arm="B"),
        "MB2": dict(part="M1", at=[FB[0], -450], label="B 臂反射镜 MB2", step=4, arm="B"),
        "FB": dict(part="M05", at=FB, label="B 臂转向镜（半英寸）", step=5, arm="B"),
    }
    el.update(_arm_a_delay(v["xs"], [-300.0, 560, zl], FA))
    det_el, det_routes = _detect(X, FA, FB)
    el.update(det_el)
    routes = {
        "A": dict(arm="A", step=2, nodes=[src, "BS", dict(macro="treacy", prefix="A", at=[100.0, 560], G=60.0, lines=300, alpha=35.0,
                                                          part1="G30", part2="G30", step=2),
                                          "PA", "MA1", "RA1", "RA2", "MA2", "FA", "BBO"]),
        "B": dict(arm="B", step=4, nodes=[src, "BS", "MB1", "GLS", "UB1", "UB2", "MB2", "FB", "BBO"]),
    }
    routes.update(det_routes)
    return dict(name="proposed", elements=el, routes=routes, merge="BBO", merge_note="paper：1°",
                anim=dict(A=dict(chirp_after="PA", sign=-1), B=dict(chirp_after="GLS", sign=1), SFG=dict(color="sfg", speed=0.5)),
                focus="BBO", sub="800 nm 以深红色示意；A 臂光栅对间的光谱展开为伪彩色",
                balance=dict(var="u", routes=("A", "B"), stop="BBO", init=0.0, label="B 臂 U 形折返位置 x"),
                disp=dict(arms=("A", "B"), tau0=40.0, lam0=800.0))


def _v2_numbers(alpha=35.0, lines=300, L_sf11=46.0):
    """Arm A grating separation solved for GDD balance with the drawn B arm, and the material group-delay offset
    for the path balance (both from disp.py)."""
    import math
    import disp as D
    w0 = D.w_of(800.0)
    bs = 3.0 / math.cos(math.radians(28))
    gB = D.taylor(D.glass("SF11", L_sf11), w0)["GDD"]
    gA_fixed = D.taylor(D.glass("FS", bs), w0)["GDD"]
    common = D.taylor(D.chain(D.glass("BBO", 0.5), D.glass("air", 5400.0)), w0)["GDD"]   # in both arms
    G = (-gB - gA_fixed - 2 * common) / D.taylor(D.treacy(lines, alpha, 1.0), w0)["GDD"]
    ng = lambda m: D.taylor(D.glass(m, 1.0), w0)["GD"] * D.C_MM_FS - 1
    return G, ng("SF11") * L_sf11 - ng("FS") * bs


@register("proposed_v2", "TOD 同号方案 v2（色散检查后修正）",
          "和 proposed 同样的器件：A 臂 300 l/mm 光栅对，B 臂 46 mm SF11。两处改动来自色散检查："
          "① A 臂光栅垂直间距由 60 mm 改为按 GDD 配平求出的值；② 两臂光程配平计入 SF11 和分束片的群延迟，"
          "A 臂几何光程比 B 臂长出这段，延迟台回到行程中央。",
          u=0.0, xs=450.0)
def proposed_v2(v):
    sp = proposed(v)
    sp["name"] = "proposed_v2"
    G, off = _v2_numbers()
    nodes = sp["routes"]["A"]["nodes"]
    for nd in nodes:
        if isinstance(nd, dict) and nd.get("macro") == "treacy":
            nd["G"] = G
    sp["balance"]["offset"] = off
    sp["disp"] = dict(arms=("A", "B"), tau0=40.0, lam0=800.0)
    sp["notes"] = [f"A 臂光栅垂直间距 {G:.1f} mm（GDD 与 B 臂配平）；A 臂几何光程比 B 臂长 {off:.1f} mm（材料群延迟）"]
    return sp


@register("proposed_tunable", "可调谐 TOD 同号方案（想法 1：玻璃楔补 GDD）",
          "在 TOD 同号方案的 B 臂加一对可平移的 SF11 玻璃楔：用延迟调谐和频中心频率 s 时，同步平移玻璃楔，提供 ΔGDD = −TOD·s，"
          "保持严格配对（见 ideas 页想法 1）。楔角和平移台是假设值。",
          u=0.0, xs=450.0)
def proposed_tunable(v):
    sp = proposed(v)
    sp["name"] = "proposed_tunable"
    el = sp["elements"]
    el["STGW"] = dict(part="STG", at=[-500, -550], kind="block", label="玻璃楔平移台", step=4)
    el["WD1"] = dict(part="WDG", at=[-535, -550], kind="thru", n=list(unit([1, 0.08, 0])), label="SF11 玻璃楔 1", step=4, arm="B",
                     on="STGW", z0=25.0)
    el["WD2"] = dict(part="WDG", at=[-465, -550], kind="thru", n=list(unit([1, -0.08, 0])), label="SF11 玻璃楔 2（反向）", step=4, arm="B",
                     on="STGW", z0=25.0)
    nodes = sp["routes"]["B"]["nodes"]
    nodes[nodes.index("GLS") + 1:nodes.index("GLS") + 1] = ["WD1", "WD2"]
    sp["notes"] = ["按 main.m 参数（GDD 8600 fs²、TOD 97000 fs³），调谐 ±60 cm⁻¹ 需要 ΔGDD ≈ ±1.1×10³ fs²，约 ±5.9 mm SF11 的厚度变化"]
    return sp


@register("bna_thz", "BNA 窄带太赫兹（arXiv 2510.22284）",
          "Ti:Sa 放大器的压缩器失谐给出 1–4 ps 啁啾，迈克耳孙干涉仪产生两份延迟拷贝，聚焦到 BNA 晶体做脉冲间差频；"
          "离轴抛物面镜对把太赫兹送到 ZnTe，用延迟的探测光做电光取样。灰色标注的 SF11 补偿块是我们按想法 2 的建议加上的，原文没有。"
          "元件位置、焦距和光斑都是假设值。",
          yd=200.0, xp=300.0)
def bna_thz(v):
    yd, xp = v["yd"], v["xp"]
    src = [-780.0, 560, Z]
    yT, yE = 480.0, 150.0          # THz-generation line and EOS line
    el = {
        "LAS": dict(part="LAS", at=[-980, 560], kind="block", label="Ti:Sa 放大器（压缩器失谐，啁啾 1–4 ps）", step=1),
        "BS0": dict(part="BS1", at=[-700, 560], n=list(unit([-1, -1, 0])), label="探测光分束片（~5%）", step=1),
        "BS1": dict(part="BS1", at=[-500, 560], n=list(unit([-1, -1, 0])), label="迈克耳孙分束片", step=2),
        "GLS": dict(part="GLS", at=[-330, 560], kind="thru", n=[1, 0, 0], label="（建议）SF11 补偿块", step=2),
        "E1": dict(part="M1", at=[-200, 560], label="迈克耳孙端镜 1", step=2),
        "STGM": dict(part="STG", at=[-500, 240], kind="block", label="迈克耳孙延迟台", step=2),
        "E2": dict(part="M1", at=[-500, 260], label="迈克耳孙端镜 2（在平移台上）", step=2, on="STGM", z0=25.0),
        "MU": dict(part="M1", at=[-500, 680], label="输出反射镜", step=3),
        "FD1": dict(part="M1", at=[0, 680], label="泵浦固定延迟 1", step=3),
        "FD2": dict(part="M1", at=[0, yd], label="泵浦固定延迟 2", step=3),
        "FD3": dict(part="M1", at=[100, yd], label="泵浦固定延迟 3", step=3),
        "FD4": dict(part="M1", at=[100, yT], label="泵浦固定延迟 4", step=3),
        "L1": dict(part="L1", at=[250, yT], kind="thru", label="聚焦透镜", step=3),
        "BNA": dict(part="XT", at=[550, yT], kind="thru", label="BNA 晶体", step=3),
        "TF": dict(part="F1", at=[610, yT], kind="thru", label="太赫兹滤波片（挡 800 nm）", step=3),
        "OAP1": dict(part="OAP", at=[710, yT], label="离轴抛物面镜 1", step=4),
        "OAP2": dict(part="OAP", at=[710, yE], label="离轴抛物面镜 2", step=4),
        "PEL": dict(part="BS1", at=[810, yE], n=list(unit([1, -1, 0])), label="ITO 合束镜", step=5),
        "ZNTE": dict(part="ZNTE", at=[910, yE], kind="thru", label="ZnTe 电光晶体", step=5),
        "QWP": dict(part="WP", at=[980, yE], kind="thru", label="λ/4 波片", step=5),
        "WOL": dict(part="WOL", at=[1040, yE], kind="thru", label="沃拉斯顿棱镜", step=5),
        "BPD": dict(part="BPD", at=[1130, yE], kind="block", label="平衡探测器", step=5),
        "P1": dict(part="M1", at=[-700, -300], label="探测光反射镜 P1", step=6),
        "STGP": dict(part="STG", at=[xp + 20, -260], kind="block", label="探测光延迟台（电光取样扫描）", step=6),
        "RP1": dict(part="M1", at=[xp, -300], label="探测延迟镜 1", step=6, on="STGP", z0=25.0),
        "RP2": dict(part="M1", at=[xp, -220], label="探测延迟镜 2", step=6, on="STGP", z0=25.0),
        "P3": dict(part="M1", at=[-100, -220], label="探测光反射镜 P3", step=6),
        "P4": dict(part="M1", at=[-100, -50], label="探测光反射镜 P4", step=6),
        "P5": dict(part="M1", at=[810, -50], label="探测光反射镜 P5", step=6),
    }
    pump = lambda end: [src, "BS0", "BS1"] + end + ["BS1", "MU", "FD1", "FD2", "FD3", "FD4", "L1", "BNA"]
    routes = {
        "pump1": dict(arm="A", step=2, nodes=pump(["GLS", "E1", "GLS"])),
        "pump2": dict(arm="B", step=2, nodes=pump(["E2"])),
        "thz": dict(arm="", kind="thz", step=4, nodes=["BNA", "TF", "OAP1", "OAP2", "PEL", "ZNTE"]),
        "probe": dict(arm="P", step=6, nodes=[src, "BS0", "P1", "RP1", "RP2", "P3", "P4", "P5", "PEL", "ZNTE", "QWP", "WOL",
                                              [1090, yE, Z]], extra_ends=["BPD"]),
    }
    return dict(name="bna_thz", elements=el, routes=routes,
                anim=dict(pump1=dict(chirp_after=None, sign=1, len=0.2), pump2=dict(chirp_after=None, sign=1, len=0.2),
                          thz=dict(color="thz", len=0.2), probe=dict(len=0.04)),
                focus="BNA", sub="800 nm 以深红色示意，太赫兹以青色示意；两份泵浦都带正啁啾（压缩器失谐）",
                key=["LAS", "BS1", "STGM", "FD2", "BNA", "OAP1", "ZNTE", "BPD", "STGP"],
                balance=dict(var="yd", routes=(("pump1", "thz"), "probe"), stop="ZNTE", init=200.0, label="泵浦固定延迟（U 形折返）深度 y"),
                equal=[("pump1", "pump2", 12.5, "迈克耳孙两臂（拷贝间延迟 τ 只有 0.2–0.7 ps，靠延迟台 ±12.5 mm 行程调）")],
                notes=["迈克耳孙两臂的长度差决定拷贝间延迟 τ（约 0.2–0.7 ps，即 30–100 μm），由平移台微调，图中按等臂画",
                       "太赫兹光束（青色）是示意；光程平衡把 泵浦→BNA→ZnTe 和 探测光→ZnTe 配到相等，探测延迟台留在行程中点做扫描",
                       "原文的探测光是否另行压缩没有说明；啁啾的探测光会降低电光取样的时间分辨率，这里按同源分出画"])


@register("jolly_mz", "Jolly 干涉啁啾脉冲太赫兹（arXiv 1802.02508）",
          "未压缩的 Ti:Sa 中间级输出（GDD 2.3 ps²，TOD −0.0044 ps³）分成两份：A 臂插入 SF11 棱镜对加 GDD，B 臂在高 TOD 啁啾镜对之间反射 4 次，"
          "两臂在第二个分束片处合束，两个输出端口各泵浦一块 PPLN 产生 361 GHz 的窄带太赫兹（原文用的就是两个端口同时泵浦）。"
          "台面尺寸、光束直径（原文 13 mm）和元件位置都按本件库简化，原文的光路更大。",
          xa=430.0)
def jolly_mz(v):
    xa = v["xa"]
    src = [-780.0, 560, Z]
    el = {
        "LAS": dict(part="LAS", at=[-980, 560], kind="block", label="Ti:Sa 中间级输出（未压缩，2.3 ps²）", step=1),
        "BS1": dict(part="BS1", at=[-700, 560], n=list(unit([-1, -1, 0])), label="马赫-曾德尔分束片 1", step=1),
        "PR1": dict(part="PRISM", at=[-450, 560], kind="thru", label="SF11 棱镜 1", step=2, arm="A"),
        "PR2": dict(part="PRISM", at=[-330, 560], kind="thru", label="SF11 棱镜 2", step=2, arm="A"),
        "MA1": dict(part="M1", at=[xa, 560], label="A 臂折返镜 1（求解位置；可加平移台做延迟扫描）", step=2, arm="A"),
        "MA2": dict(part="M1", at=[xa, 200], label="A 臂折返镜 2", step=2, arm="A"),
        "MA3": dict(part="M1", at=[200, 200], label="A 臂反射镜 3", step=2, arm="A"),
        "MB": dict(part="M1", at=[-700, -220], label="B 臂反射镜", step=3, arm="B"),
        "DCMA": dict(part="DCM", at=[-520, -280], n=[0, -1, 0], label="高 TOD 啁啾镜 A", step=3, arm="B"),
        "DCMB": dict(part="DCM", at=[-560, -320], n=[0, 1, 0], label="高 TOD 啁啾镜 B", step=3, arm="B"),
        "M2a": dict(part="M1", at=[-400, -360], label="B 臂反射镜 2a", step=3, arm="B"),
        "M2b": dict(part="M1", at=[-100, -360], label="B 臂反射镜 2b", step=3, arm="B"),
        "M2c": dict(part="M1", at=[-100, -120], label="B 臂反射镜 2c", step=3, arm="B"),
        "BS2": dict(part="BS1", at=[200, -120], n=list(unit([1, 1, 0])), label="马赫-曾德尔分束片 2（合束）", step=4),
        "PPLN1": dict(part="PPLN", at=[450, -120], kind="thru", label="PPLN 1（361 GHz）", step=4),
        "TF1": dict(part="F1", at=[560, -120], kind="thru", label="太赫兹滤波片 1", step=4),
        "PY1": dict(part="PY", at=[680, -120], kind="block", label="热释电探测器 1", step=4),
        "PPLN2": dict(part="PPLN", at=[200, -450], kind="thru", label="PPLN 2（361 GHz）", step=4),
        "TF2": dict(part="F1", at=[200, -560], kind="thru", label="太赫兹滤波片 2", step=4),
        "PY2": dict(part="PY", at=[200, -680], kind="block", label="热释电探测器 2", step=4),
    }
    zig = [[-600, -320, Z], [-560, -280, Z], [-520, -320, Z], [-480, -280, Z]]   # 45° bounces between the DCMs
    routes = {
        "A": dict(arm="A", step=2, nodes=[src, "BS1", "PR1", "PR2", "MA1", "MA2", "MA3", "BS2"]),
        "B": dict(arm="B", step=3, nodes=[src, "BS1", "MB"] + zig + ["M2a", "M2b", "M2c", "BS2"],
                  extra_ends=["DCMA", "DCMB"]),
        "out1": dict(arm="", step=4, nodes=["BS2", "PPLN1"]),
        "out2": dict(arm="", step=4, nodes=["BS2", "PPLN2"]),
        "thz1": dict(arm="", kind="thz", step=4, nodes=["PPLN1", "TF1", [650, -120, Z]], extra_ends=["PY1"]),
        "thz2": dict(arm="", kind="thz", step=4, nodes=["PPLN2", "TF2", [200, -650, Z]], extra_ends=["PY2"]),
    }
    return dict(name="jolly_mz", elements=el, routes=routes,
                balance=dict(var="xa", routes=("A", "B"), stop="BS2", init=430.0, label="A 臂折返镜位置 x"),
                anim=dict(A=dict(chirp_after=None, sign=1, len=0.3), B=dict(chirp_after=None, sign=1, len=0.3),
                          out1=dict(chirp_after=None, sign=1, len=0.3), out2=dict(chirp_after=None, sign=1, len=0.3),
                          thz1=dict(color="thz", len=0.25), thz2=dict(color="thz", len=0.25)),
                focus="BS2", sub="800 nm 以深红色示意，太赫兹以青色示意；两份拷贝都带 Offner 展宽器的正啁啾",
                key=["LAS", "BS1", "PR1", "DCMA", "MA1", "BS2", "PPLN1", "PPLN2", "PY1"],
                notes=["原文最优：SF11 约 47–52 mm，一面 +20000 fs³ 的高 TOD 镜；这里画 4 次反射示意可调范围"])


@register("srs_focusing", "光谱聚焦受激拉曼显微（arXiv 1905.11953）",
          "OPO 泵浦光（≈798 nm）经 AOPDF 加负啁啾并做快速延迟扫描；1040 nm 的 Stokes 光经 20 MHz AOM 调制、再经光栅对加负啁啾；"
          "两束在双色镜合束后进入倒置显微镜，透射泵浦光由光电二极管加锁相检测（在显微镜内，未画）。两束都工作在比其他光路低 15 mm 的高度上。"
          "光栅参数、焦距和元件位置都是假设值。",
          yf=200.0)
def srs_focusing(v):
    yf = v["yf"]
    srcP, srcS = [-685.0, 450, zl], [-780.0, -500, Z]
    el = {
        "OPO": dict(part="OPO", at=[-945, 450], kind="block", label="OPO 泵浦（≈798 nm，可调）", step=1),
        "AOPDF": dict(part="AOPDF", at=[-450, 450, zl], kind="thru", label="AOPDF（负啁啾 + 延迟扫描）", step=1, arm="A"),
        "MP1": dict(part="M1", at=[700, 450, zl], label="泵浦反射镜 1", step=2, arm="A"),
        "MP2": dict(part="M1", at=[700, yf, zl], label="泵浦固定延迟 1", step=2, arm="A"),
        "MP3": dict(part="M1", at=[500, yf, zl], label="泵浦固定延迟 2", step=2, arm="A"),
        "MP4": dict(part="M1", at=[500, 400, zl], label="泵浦反射镜 4", step=2, arm="A"),
        "MP5": dict(part="M1", at=[300, 400, zl], label="泵浦反射镜 5", step=2, arm="A"),
        "YB": dict(part="LAS", at=[-980, -500], kind="block", label="Yb 激光（1040 nm，Stokes）", step=3),
        "AOM": dict(part="AOM", at=[-650, -500], kind="thru", label="AOM（20 MHz 调制）", step=3, arm="B"),
        "MS1": dict(part="M1", at=[-520, -500], label="Stokes 反射镜 1", step=3, arm="B"),
        "MS2": dict(part="M1", at=[-520, -300], label="Stokes 反射镜 2", step=3, arm="B"),
        "PS": dict(part="MD", at=[-380, -300, zl], label="Stokes 取样镜", step=4, arm="B"),
        "MS3": dict(part="M1", at=[-380, 0, zl], label="Stokes 反射镜 3", step=4, arm="B"),
        "DMC": dict(part="DM1", at=[300, 0, zl], n=list(unit([-1, -1, 0])), label="合束双色镜（反射 1040，透射 800）", step=5),
        "MIC": dict(part="MIC", at=[300, -430], kind="block", label="倒置显微镜（扫描、物镜、检测）", step=5),
    }
    grat = dict(macro="treacy", prefix="S", at=[-100.0, -300], G=80.0, lines=1000, alpha=45.0, part1="G50", part2="G50", step=4,
                lam0=1040e-9)
    routes = {
        "A": dict(arm="A", step=1, nodes=[srcP, "AOPDF", "MP1", "MP2", "MP3", "MP4", "MP5", "DMC"]),
        "B": dict(arm="B", step=3, nodes=[srcS, "AOM", "MS1", "MS2", grat, "PS", "MS3", "DMC"]),
        "SRS": dict(arm="", step=5, nodes=["DMC", [300, -250, zl]], extra_ends=["MIC"]),
    }
    return dict(name="srs_focusing", elements=el, routes=routes,
                balance=dict(var="yf", routes=("A", "B"), stop="DMC", init=160.0, label="泵浦固定延迟深度 y"),
                anim=dict(A=dict(chirp_after="AOPDF", sign=-1, len_in=0.04, len=0.12), B=dict(chirp_after="PS", sign=-1, len_in=0.04, len=0.12),
                          SRS=dict(len=0.12, speed=0.5)),
                focus="DMC", sub="泵浦 798 nm、Stokes 1040 nm 都以深红色示意；光栅间的光谱展开为伪彩色",
                key=["OPO", "AOPDF", "MP2", "YB", "AOM", "SG1", "DMC", "MIC"],
                notes=["论文：两束都啁啾到约 1 ps（−59,000 fs²），分辨率 22 cm⁻¹；我们的模拟（ideas 页想法 3）显示 TOD 在这个啁啾量下影响很小"])


@register("dcns", "色散控制非线性合成 DCNS（arXiv 2410.19926）",
          "Yb:KGW 激光（1024 nm，250 fs）分成两份：A 路经光栅压缩器，B 路经展宽器（原文没有给出内部结构，这里画成示意方块），"
          "然后分别打到同一块 CVBG 的两个端面，以约 3° 的小角度反射，得到 ±2.561 ps² / ∓0.28 ps³；两束在 BBO 中非共线和频，"
          "经 0.5 nm 带通后得到约 20 ps 的平顶窄带脉冲。B 臂整体放在比其他光路低 15 mm 的高度上，以便和经过压缩器的 A 臂在 BBO 相遇。"
          "光栅参数、交叉角和元件位置都是假设值。",
          xb=550.0)
def dcns(v):
    xb = v["xb"]
    src = [-780.0, 560, Z]
    X = [800.0, -300, zl]
    el = {
        "LAS": dict(part="LAS", at=[-980, 560], kind="block", label="Yb:KGW 激光（1024 nm，250 fs）", step=1),
        "BS": dict(part="BS1", at=[-700, 560], n=list(unit([-1, -1, 0])), label="分束片", step=1),
        "PA": dict(part="MD", at=[-300, 560, zl], label="压缩器取样镜", step=2, arm="A"),
        "MA1": dict(part="M1", at=[-300, 45, zl], label="A 路反射镜 1", step=2, arm="A"),
        "CVBG": dict(part="CVBG", at=[200, 0, zl], n=[-1, 0, 0], label="CVBG（两端各反射一路）", step=3),
        "MA2": dict(part="M1", at=[-300, -45, zl], label="A 路反射镜 2", step=3, arm="A"),
        "MA3": dict(part="M1", at=[-300, -270, zl], label="A 路反射镜 3", step=3, arm="A"),
        "FA": dict(part="M05", at=[200, -270, zl], label="A 路转向镜", step=5, arm="A"),
        "MB1": dict(part="M1", at=[-700, -600, zl], label="B 路反射镜 1", step=4, arm="B"),
        "STR": dict(part="STR", at=[-200, -600], kind="block", label="展宽器（示意）", step=4),
        "MB2": dict(part="M1", at=[xb + 100, -600, zl], label="B 路反射镜 2", step=4, arm="B"),
        "MB2b": dict(part="M1", at=[xb + 100, 200, zl], label="B 路反射镜 2b", step=4, arm="B"),
        "MB2c": dict(part="M1", at=[xb, 200, zl], label="B 路反射镜 2c", step=4, arm="B"),
        "MB3": dict(part="M1", at=[xb, 45, zl], label="B 路反射镜 3", step=4, arm="B"),
        "MB4": dict(part="M1", at=[xb, -45, zl], label="B 路反射镜 4", step=4, arm="B"),
        "MB5": dict(part="M1", at=[xb, -330, zl], label="B 路反射镜 5", step=4, arm="B"),
        "FB": dict(part="M05", at=[200, -330, zl], label="B 路转向镜", step=5, arm="B"),
        "BBO": dict(part="BBO", at=X, kind="thru", n=[-1, 0, 0], label="BBO（非共线和频）", step=5),
        "BPF": dict(part="F1", at=[900, -300, zl], kind="thru", label="0.5 nm 带通滤光片", step=6),
        "XC": dict(part="XC", at=[1060, -300], kind="block", label="互相关测量（三次谐波）", step=6),
    }
    comp = dict(macro="treacy", prefix="C", at=[300.0, 560], G=150.0, lines=1200, alpha=45.0, part1="G50", part2="G50", step=2,
                side=-1, lam0=1024e-9)
    routes = {
        "A": dict(arm="A", step=2, nodes=[src, "BS", comp, "PA", "MA1", "CVBG", "MA2", "MA3", "FA", "BBO"]),
        "B": dict(arm="B", step=4, nodes=[src, "BS", "MB1", "MB2", "MB2b", "MB2c", "MB3", [250, 0, zl], "MB4", "MB5", "FB", "BBO"],
                  extra_ends=["STR", "CVBG"]),
        "SFG": dict(arm="", kind="green", step=6, nodes=["BBO", "BPF", [950, -300, zl]], extra_ends=["XC"]),
    }
    return dict(name="dcns", elements=el, routes=routes, merge="BBO",
                balance=dict(var="xb", routes=("A", "B"), stop="BBO", init=550.0, label="B 路折返位置 x"),
                anim=dict(A=dict(chirp_after="PA", sign=-1, len_in=0.04, len=0.15), B=dict(chirp_after="STR", sign=1, len_in=0.04, len=0.15),
                          SFG=dict(color="green", len=0.2, speed=0.5)),
                focus="BBO", sub="1024 nm 以深红色示意，和频 512 nm 以绿色示意；压缩器光栅间的光谱展开为伪彩色",
                key=["LAS", "BS", "CG1", "CVBG", "STR", "BBO", "BPF", "XC"],
                notes=["原文：±2.561 ps²、∓0.28 ps³（TOD 反号，得到平顶）；我们的模拟（ideas 页想法 5）显示 TOD 同号时相位平坦、不需要带通滤波"])


@register("vsfg", "近红外检测 VSFG 光谱仪（arXiv 2405.05729）",
          "Yb:KGW 激光（1028 nm）经部分反射镜分两支：上转换支路经超窄带通滤光片（0.5 nm）得到皮秒窄带光，经延迟线到样品；"
          "被滤光片反射掉的宽带光回收去驱动 SCG + OPA（论文的要点），另一支直接泵浦 OPA，输出的中红外光由 Ge 透镜聚焦到样品。"
          "灰色方块是我们按想法 4 建议在滤光片前加的 SPM 预压缩，原文没有。实际光束以掠入射照到水面，这里只画俯视平面里的走向；"
          "OPA 内部光程未知，延迟线位置需要按实际 OPA 标定。",
          xs=400.0)
def vsfg(v):
    xs = v["xs"]
    src = [-780.0, 560, Z]
    nbf = np.array([0.0, 200, Z])
    nn = unit([-1, 0.2, 0])
    d_rej = np.array([1.0, 0, 0]) - 2 * (np.array([1.0, 0, 0]) @ nn) * nn       # reflection off the tilted filter
    rm1 = nbf + d_rej * 150
    el = {
        "LAS": dict(part="LAS", at=[-980, 560], kind="block", label="Yb:KGW 激光（1028 nm，60 µJ，100 kHz）", step=1),
        "PR": dict(part="BS1", at=[-700, 560], n=list(unit([-1, -1, 0])), label="部分反射镜", step=1),
        "UM1": dict(part="M1", at=[-700, 200], label="上转换支路反射镜 1", step=2, arm="A"),
        "MPC": dict(part="MPC", at=[-400, 200], kind="block", label="（建议）SPM 光谱预压缩（想法 4）", step=2),
        "NBF": dict(part="F1", at=list(nbf), n=list(nn), label="超窄带通滤光片（0.5 nm，倾斜约 11°）", step=2),
        "STG": dict(part="STG", at=[xs + 20, 170], kind="block", label="上转换光延迟台", step=2),
        "UR1": dict(part="M1", at=[xs, 200], label="延迟镜 1", step=2, arm="A", on="STG", z0=25.0),
        "UR2": dict(part="M1", at=[xs, 140], label="延迟镜 2", step=2, arm="A", on="STG", z0=25.0),
        "UM3": dict(part="M1", at=[200, 140], label="上转换支路反射镜 3", step=2, arm="A"),
        "UM4": dict(part="M1", at=[200, -300], label="上转换支路反射镜 4", step=2, arm="A"),
        "RM1": dict(part="M1", at=list(rm1), label="回收光反射镜 1", step=3),
        "RM2": dict(part="M1", at=[rm1[0], 480], label="回收光反射镜 2", step=3),
        "OPA": dict(part="OPA", at=[600, 560], kind="block", label="SCG + OPA1 + OPA2（LGS）", step=3),
        "OM2": dict(part="M1", at=[950, 500], label="中红外反射镜 1", step=4),
        "OM3": dict(part="M1", at=[950, -150], label="中红外反射镜 2", step=4),
        "GE": dict(part="L1", at=[825, -225], kind="thru", label="Ge 透镜", step=4),
        "SAMPLE": dict(part="SAMP", at=[700, -300], kind="block", label="样品（气-水界面）", step=5),
        "L2": dict(part="L1", at=[880, -315], kind="thru", label="信号收集透镜", step=5),
        "SPEC": dict(part="SPEC", at=[1060, -360], kind="block", label="光谱仪 + CCD", step=5),
    }
    routes = {
        "NIR": dict(arm="A", step=2, nodes=[src, "PR", "UM1", "NBF", "UR1", "UR2", "UM3", "UM4", "SAMPLE"], extra_ends=["MPC"]),
        "PUMP": dict(arm="B", step=3, nodes=[src, "PR", "OPA"]),
        "REJ": dict(arm="", step=3, nodes=["NBF", "RM1", "RM2", "OPA"]),
        "MIR": dict(arm="", kind="thz", step=4, nodes=["OPA", [825, 500, Z], "OM2", "OM3", "GE", "SAMPLE"], extra_ends=["OPA"]),
        "SIG": dict(arm="", kind="sfg", step=5, nodes=["SAMPLE", "L2", [950, -320, Z]], extra_ends=["SPEC"]),
    }
    return dict(name="vsfg", elements=el, routes=routes,
                balance=dict(var="xs", routes=("NIR", ("PUMP", "MIR")), stop="SAMPLE", init=400.0, label="上转换光延迟台位置 x"),
                anim=dict(NIR=dict(chirp_after="NBF", sign=0, len_in=0.04, len=0.25), PUMP=dict(len=0.04), REJ=dict(len=0.04),
                          MIR=dict(color="thz", len=0.06), SIG=dict(color="sfg", len=0.2, speed=0.5)),
                focus="SAMPLE", sub="1028 nm 以深红色示意，中红外以青色示意，VSFG 信号以紫色示意；滤光片后的脉冲变长（窄带、皮秒）",
                key=["LAS", "PR", "MPC", "NBF", "STG", "RM1", "OPA", "GE", "SAMPLE", "SPEC"],
                notes=["论文：0.86 µJ / 20 µJ 通过滤光片（4.3%）；我们的模拟（ideas 页想法 4）显示 B ≈ 5 rad 的 SPM 预压缩可把通过率提高到约 3.3 倍"])


@register("cfwm", "啁啾四波混频产生紫外（arXiv 2503.22025）",
          "Yb 激光（1030 nm）分两支：泵浦倍频到 515 nm 后经延迟线，信号经光栅压缩器加负啁啾，两束在双色镜合束后聚焦进 1 m 充气空芯光纤，"
          "四波混频 ω_i = 2ω_p − ω_s 产生 343 nm 的紫外闲频光，用双色镜分出来送 TG-FROG。信号支路经过压缩器后比泵浦低 15 mm，"
          "由 MB2 把高度抬回来。光纤长度按原文量级，其他尺寸和元件位置都是假设值。",
          xs=200.0)
def cfwm(v):
    xs = v["xs"]
    src = [-780.0, 560, Z]
    el = {
        "LAS": dict(part="LAS", at=[-980, 560], kind="block", label="Yb 激光（1030 nm，PHAROS 级）", step=1),
        "BS": dict(part="BS1", at=[-700, 560], n=list(unit([-1, -1, 0])), label="分束片", step=1),
        "SHG": dict(part="SHG", at=[-450, 560], kind="block", label="倍频模块（BBO → 515 nm）", step=2),
        "STG": dict(part="STG", at=[xs + 20, 520], kind="block", label="泵浦延迟台", step=2),
        "RA1": dict(part="M1", at=[xs, 560], label="泵浦延迟镜 1", step=2, arm="A", on="STG", z0=25.0),
        "RA2": dict(part="M1", at=[xs, 480], label="泵浦延迟镜 2", step=2, arm="A", on="STG", z0=25.0),
        "MA": dict(part="M1", at=[-250, 480], label="泵浦反射镜", step=2, arm="A"),
        "MB1": dict(part="M1", at=[-700, -400], label="信号反射镜 1", step=3, arm="B"),
        "PB": dict(part="MD", at=[-450, -400, zl], label="信号取样镜", step=3, arm="B"),
        "MB2": dict(part="M1", at=[-450, 0], label="信号反射镜 2（抬回光束高度）", step=3, arm="B"),
        "DMC": dict(part="DM1", at=[-250, 0], n=list(unit([1, 1, 0])), label="合束双色镜（反射 515，透射 1030）", step=4),
        "L1": dict(part="L1", at=[-150, 0], kind="thru", label="耦合透镜", step=4),
        "HCF": dict(part="HCF", at=[-80, 0], kind="thru", label="充气空芯光纤（1 m，Ar）", step=4),
        "OM1": dict(part="M1", at=[1080, 0], label="输出反射镜", step=5),
        "DMU": dict(part="DM1", at=[1080, -300], n=list(unit([-1, 1, 0])), label="紫外双色镜（反射 343 nm）", step=5),
        "FROG": dict(part="FROG", at=[820, -300], kind="block", label="TG-FROG", step=5),
        "DUMP": dict(part="DUMP", at=[1080, -470], kind="block", label="光束收集器（残余泵浦和信号）", step=5),
    }
    comp = dict(macro="treacy", prefix="S", at=[-100.0, -400], G=100.0, lines=1000, alpha=45.0, part1="G50", part2="G50", step=3,
                lam0=1030e-9)
    routes = {
        "A1": dict(arm="A", step=2, nodes=[src, "BS", "SHG"]),
        "A2": dict(arm="A", kind="green", step=2, nodes=["SHG", "RA1", "RA2", "MA", "DMC"]),
        "B": dict(arm="B", step=3, nodes=[src, "BS", "MB1", comp, "PB", "MB2", "DMC"]),
        "MIX": dict(arm="", step=4, nodes=["DMC", "L1", "HCF", [920, 0, Z], "OM1", "DMU"], extra_ends=["HCF"]),
        "UV": dict(arm="", kind="sfg", step=5, nodes=["DMU", [930, -300, Z]], extra_ends=["FROG"]),
        "RES": dict(arm="", step=5, nodes=["DMU", [1080, -440, Z]], extra_ends=["DUMP"], animate=False),
    }
    return dict(name="cfwm", elements=el, routes=routes,
                balance=dict(var="xs", routes=(("A1", "A2"), "B"), stop="DMC", init=200.0, label="泵浦延迟台位置 x"),
                anim=dict(A1=dict(len=0.04), A2=dict(color="green", chirp_after="SHG", sign=1, len_in=0.04, len=0.12),
                          B=dict(chirp_after="PB", sign=-1, len_in=0.04, len=0.12), MIX=dict(len=0.12),
                          UV=dict(color="sfg", len=0.12, speed=0.6)),
                focus="DMC", sub="1030 nm 以深红色示意，515 nm 泵浦为绿色，343 nm 紫外闲频为紫色",
                key=["LAS", "BS", "SHG", "STG", "SG1", "DMC", "HCF", "DMU", "FROG"],
                notes=["原文工作点：信号 −8×10⁴ fs²，泵浦 +6×10⁴ fs²；按 ideas 页想法 6 的 TOD 转移规律，光栅给信号带来的 TOD 会原样转移到紫外，"
                       "给泵浦加约 −4.9×10⁴ fs³ 可以抵消"])


@register("paper_slm", "想法 7：paper 光路 + SLM 4f 整形器（可调谐、无需滤波）",
          "在 Courtney 2019 的光路里，把 L−δ 臂的短通滤光片换成一个透射式 4f 脉冲整形器：SLM 给出 2·TOD_res·Ω³/6（把这一臂的 TOD 翻成同号）"
          "加上 −TOD·s·Ω²/2（随调谐量 s 改写，见 ideas 页想法 1、7）。和频不再需要 4f 光栅滤波。"
          "整形器在接近 Littrow 的条件下工作，整体细长地躺在入射光旁边。焦距、光栅和 SLM 尺寸都是假设值。",
          xs=450.0, alpha=45.0, g2="G100", pick="MD")
def paper_slm(v):
    sp = paper(v)
    sp["name"] = "paper_slm"
    el, routes = sp["elements"], sp["routes"]
    zl_ = Z - DZ
    for k in ("MB3", "SP"):
        el.pop(k)
    el["MB2"]["at"] = [-420, -250, zl_]
    el["MB4"] = dict(part="M1", at=[-100, -79, zl_], label="B 臂反射镜 MB4", step=4, arm="B")
    el["FB"]["at"] = [-100, -25, zl_]   # FA's beam passes 12 mm above y = 0 here; -15 clipped FB's mount
    shaper = dict(macro="fourf", prefix="S", at=[330.0, -250], f=160.0, lines=1500, alpha=45.0, side=1, step=4)
    nodes = routes["B"]["nodes"]
    i = nodes.index("MB2")
    routes["B"]["nodes"] = nodes[:i + 1] + [shaper, "MB4", "FB", "BBO"]
    _, det_routes = _detect([850.0, 0, zl_], [-600.0, 18, zl_], el["FB"]["at"])
    routes["B_out"] = det_routes["B_out"]
    sp["key"] = ["LAS", "BS", "AG1", "BG1", "STG", "SSLM", "SG1", "BBO", "DM", "SPEC"]
    sp["anim"]["B"] = dict(chirp_after="PB", sign=1)
    return sp


@register("paper_slm2", "想法 7（第 2 版）：SLM 整形器放在 B 臂压缩器之前",
          "和 paper_slm 相同的方案，但 4f 整形器挪到 B 臂压缩器的上游：光谱相位是线性叠加的，放在压缩器前后效果相同，"
          "而这里的脉冲还展宽在 100 ps 以上，SLM 上的峰值功率能低约一个数量级（柱面聚焦约 30 MW/cm²，见 idea7.html §7.2）。"
          "焦距、光栅和 SLM 尺寸都是假设值。",
          xs=450.0, alpha=45.0, g2="G100", pick="MD")
def paper_slm2(v):
    sp = paper(v)
    sp["name"] = "paper_slm2"
    el, routes = sp["elements"], sp["routes"]
    zl_ = Z - DZ
    for k in ("MB2", "MB3", "SP"):
        el.pop(k)
    el["MB1"]["at"] = [-720, -200]
    el["MB2"] = dict(part="M1", at=[60, -371], label="B 臂反射镜 MB2", step=4, arm="B")   # past the shaper's second lens
    el["MB3"] = dict(part="M1", at=[60, -550], label="B 臂反射镜 MB3", step=4, arm="B")
    el["PB"]["at"] = [100, -550, zl_]
    el["FB"]["at"] = [100, -28, zl_]   # A's beam passes ~9 mm above y = 0 here
    shaper = dict(macro="fourf", prefix="S", at=[330.0, -200], f=160.0, lines=1500, alpha=45.0, side=-1, step=4)
    # compressor 200 mm right of the paper layout, so its G2 stays clear of the PB -> FB leg
    comp = dict(macro="treacy", prefix="B", at=[650.0, -550], G=277.0, lines=1500, alpha=v["alpha"], part1="G50", part2=v["g2"], step=4)
    src = routes["B"]["nodes"][0]
    routes["B"]["nodes"] = [src, "BS", "MB1", shaper, "MB2", "MB3", comp, "PB", "FB", "BBO"]
    _, det_routes = _detect([850.0, 0, zl_], [-600.0, 18, zl_], el["FB"]["at"])
    routes["B_out"] = det_routes["B_out"]
    sp["key"] = ["LAS", "BS", "AG1", "BG1", "STG", "SSLM", "SG1", "BBO", "DM", "SPEC"]
    return sp
