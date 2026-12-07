"""Build the 'construction pack' for each setup from the solved layout: to-scale plan, build steps, BOM,
placement table, check report, the layout JSON (for Blender) and the web page physics/web/layout.html."""
import html
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(__file__))
import dispcheck as DC  # noqa: E402
import engine as E  # noqa: E402
import layout as LY  # noqa: E402
import specs as S  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
OUT = os.path.join(os.path.dirname(__file__), "..", "web", "layout")
ROLE_STYLE = {"base": ("#8d8a84", 0.55, 1), "holder": ("#3b3d42", 1, 2), "post": ("#a9adb3", 1, 3), "body": ("#d9d6cf", 1, 2),
              "mount": ("#26282c", 1, 4), "adjusters": ("#4c4f55", 1, 4), "optic": ("#cfd6de", 1, 5)}
OPTIC_COLOR = {"G50": "#d9b45a", "G100": "#d9b45a", "G30": "#d9b45a", "BBO": "#f3e7b0", "GLS": "#bcd7e6", "F1": "#b8cbe8",
               "DM1": "#b8cbe8", "BS1": "#e3e8ee"}


def fan_color(lam):
    s = (830e-9 - lam) / 60e-9
    return (0.85, 0.05 + 0.5 * s, 0.05)


def hull(pts):
    try:
        return pts[ConvexHull(pts).vertices]
    except Exception:
        return pts


def draw(ax, L, flags=None, upto=None, highlight=None, labels=True):
    T = LY.TABLE
    ax.add_patch(Rectangle((-T["w"] / 2, -T["d"] / 2), T["w"], T["d"], fc="#ecebe6", ec="#9c9a94", lw=1, zorder=0))
    p = T["pitch"]
    xs = np.arange(-T["w"] / 2 + p / 2, T["w"] / 2, p)
    ys = np.arange(-T["d"] / 2 + p / 2, T["d"] / 2, p)
    X, Y = np.meshgrid(xs, ys)
    ax.scatter(X.ravel(), Y.ravel(), s=0.6, c="#b4b1a9", zorder=0.5, linewidths=0)
    for c in L.comps:
        if upto is not None and c["step"] > upto:
            continue
        ghost = highlight is not None and c["step"] != highlight
        for b in sorted(c["boxes"], key=lambda b: ROLE_STYLE[b.role][2]):
            col, a, z = ROLE_STYLE[b.role]
            if b.role == "optic":
                col = OPTIC_COLOR.get(c["part"], col)
            poly = hull(b.corners()[:, :2])
            ax.add_patch(Polygon(poly, closed=True, fc="#d4d2cc" if ghost else col, ec="#bdbab3" if ghost else "#111",
                                 lw=0.3, alpha=0.6 if ghost else a, zorder=2 + z * 0.1))
        if labels and not ghost:
            ax.annotate(c["id"], c["foot"], xytext=(6, -10), textcoords="offset points", fontsize=6.5, color="#1d1f23",
                        zorder=9, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
        if flags and c["id"] in flags:
            ax.add_patch(plt.Circle(c["foot"], 45, fc="none", ec=flags[c["id"]], lw=1.6, ls="--", zorder=8))
    for b in L.beams:
        if upto is not None and b["step"] > upto:
            continue
        pts = np.array(b["pts"])
        if b["kind"] == "fan":
            col, lw = fan_color(b["lam"]), 0.5
        elif b["kind"] == "sfg":
            col, lw = "#5b3bd6", 1.4
        elif b["kind"] == "thz":
            col, lw = "#1f9e89", 2.2
        elif b["kind"] == "green":
            col, lw = "#2fa83a", 1.4
        else:
            col, lw = "#d4242a", 1.1
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, alpha=0.35 if highlight is not None and b["step"] != highlight else 1,
                zorder=7, solid_capstyle="round")
    ax.set_xlim(-T["w"] / 2 - 20, T["w"] / 2 + 20)
    ax.set_ylim(-T["d"] / 2 - 20, T["d"] / 2 + 20)
    ax.set_aspect("equal")
    # hole numbering every 4th hole (100 mm)
    cols = np.arange(1, len(xs) + 1)
    rows = np.arange(1, len(ys) + 1)
    ax.set_xticks(xs[3::4]), ax.set_xticklabels(cols[3::4], fontsize=6)
    ax.set_yticks(ys[3::4]), ax.set_yticklabels(rows[3::4], fontsize=6)
    ax.tick_params(length=2, pad=1)


def plan(L, res, path):
    flags = {}
    for r in res:
        if r["status"] == "pass":
            continue
        for c in L.comps:
            if c["label"] == r["what"] or c["label"] in r["what"].split(" ↔ "):
                flags[c["id"]] = "#d02020" if r["status"] == "fail" else "#e09a1a"
    fig, ax = plt.subplots(figsize=(16, 10.3))
    draw(ax, L, flags)
    ax.plot([900, 1000], [-700, -700], color="k", lw=2)
    ax.text(950, -690, "100 mm", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("孔列（左起）", fontsize=8)
    ax.set_ylabel("孔行（前沿起）", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def steps(L, path):
    n = max(c["step"] for c in L.comps)
    names = {1: "1 光源与分束", 2: "2 A 臂压缩器 / 光栅对", 3: "3 A 臂取样与延迟线", 4: "4 B 臂", 5: "5 转向镜与 BBO", 6: "6 分离与探测"}
    fig, axs = plt.subplots(2, 3, figsize=(16, 7.4))
    for k, ax in zip(range(1, n + 1), axs.ravel()):
        draw(ax, L, upto=k, highlight=k)
        ax.set_title(names.get(k, str(k)), fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def pack(setup):
    L, sp = E.solve(S.SPECS[setup])
    res = LY.check(L)
    dres, dinfo = DC.check(L, sp)
    order = {"fail": 0, "warn": 1, "pass": 2}
    res = sorted(res + dres, key=lambda r: (order[r["status"]], r["kind"]))
    d = os.path.join(OUT, setup)
    os.makedirs(d, exist_ok=True)
    plan(L, res, os.path.join(d, "plan.png"))
    steps(L, os.path.join(d, "steps.png"))
    lay = LY.to_json(L)
    for k in ("key", "anim", "focus", "sub"):
        lay[k] = sp.get(k)
    data = dict(layout=lay, checks=res, bom=LY.bom(L), placements=LY.placements(L), hash=E.layout_hash(L),
                meta=S.SPECS[setup].meta, dispersion=dinfo)
    if setup == "paper":   # the naive first draft, to show how the checks drove the design
        L0, _ = E.solve(S.SPECS[setup], dict(pick="M05", g2="G50", alpha=40.0))
        data["draft_checks"] = LY.check(L0)
        plan(L0, data["draft_checks"], os.path.join(d, "plan_draft.png"))
    json.dump(data, open(os.path.join(d, "layout.json"), "w"), ensure_ascii=False, indent=1)
    print(setup, data["hash"], sum(r["status"] == "pass" for r in res), "/", len(res), "pass")
    return data


# ---------------------------------------------------------------- page ------------------------------------------
PILL = {"pass": ("通过", "good"), "warn": ("偏紧", "warn"), "fail": ("不通过", "bad")}


def table(rows, head):
    h = "".join(f"<th>{x}</th>" for x in head)
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f'<div class="tblwrap"><table><tr>{h}</tr>{body}</table></div>'


def check_rows(res, only_bad=False):
    return [(f'<span class="pill {PILL[r["status"]][1]}">{PILL[r["status"]][0]}</span>', r["kind"], html.escape(r["what"]),
             html.escape(r["detail"])) for r in res if not only_bad or r["status"] != "pass"]


def section(setup, data, title, intro):
    L = data["layout"]
    data_hash = data["hash"]
    res = data["checks"]
    n_ok = sum(r["status"] == "pass" for r in res)
    n_w = sum(r["status"] == "warn" for r in res)
    n_f = sum(r["status"] == "fail" for r in res)
    pl = [(p["step"], p["id"], html.escape(p["label"]), f'({p["row"]}, {p["col"]})', f'{p["dx"]:+.1f}, {p["dy"]:+.1f}',
           "—" if p["yaw"] is None else f'{p["yaw"]:.1f}°', f'{p["z"]:.0f}', "平移台上" if p["on"] else "")
          for p in data["placements"]]
    bom = [(b["part"], html.escape(b["name"]), b["qty"], "、".join(b["ids"])) for b in data["bom"]]
    s = f"""
<h2 id="{setup}">{title}</h2>
<p>{intro}</p>
<div class="stats"><div class="stat"><div class="k">检查项</div><div class="v">{len(res)}</div></div>
<div class="stat"><div class="k">通过</div><div class="v good-t">{n_ok}</div></div>
<div class="stat"><div class="k">偏紧</div><div class="v warn-t">{n_w}</div></div>
<div class="stat"><div class="k">不通过</div><div class="v bad-t">{n_f}</div></div>
<div class="stat"><div class="k">元件</div><div class="v">{len(L["comps"])}</div></div></div>
<h3>俯视施工图（按比例，坐标轴为 M6 孔的行列号，每 4 孔一标）</h3>
<a href="layout/{setup}/plan.png"><img src="layout/{setup}/plan.png" alt="{title} 俯视施工图"></a>
<p class="note">红色实线为基频光，彩色细线为光栅间的光谱展开（伪彩色），紫色为和频光；虚线圈为检查中标出的元件。设计说明：{"；".join(html.escape(n) for n in L["notes"])}。</p>
<h3>检查报告</h3>
{table(check_rows(res), ["结果", "类别", "对象", "说明"])}
<h3>分步搭建</h3>
<a href="layout/{setup}/steps.png"><img src="layout/{setup}/steps.png" alt="{title} 分步搭建图"></a>
<h3>摆放表</h3>
<p class="note">孔位 = 立柱底座最近的 M6 孔（行从台面前沿数，列从左数），偏移是底座中心相对该孔的 x、y（mm），由压板槽吸收。朝向是镜面法线的方位角（+x 为 0°，逆时针）。高度为光学中心离台面的高度。</p>
{table(pl, ["步骤", "编号", "元件", "孔位 (行, 列)", "偏移 x, y (mm)", "朝向", "高度 (mm)", "备注"])}
<h3>元件清单</h3>
{table(bom, ["件号", "名称", "数量", "编号"])}
<p class="note">布局版本 <code>{data["hash"]}</code>（渲染任务名里带同一个哈希）。完整的布局几何（每个元件的包围盒、光束折线）：<a href="layout/{setup}/layout.json">layout/{setup}/layout.json</a>，Blender 渲染会读取同一份文件。</p>
"""
    if "draft_checks" in data:
        s += f"""
<h3>设计迭代：检查怎样改了初稿</h3>
<p>初稿用的是常见的默认选择：取样镜用普通半英寸镜架，G2 用 50 mm 光栅，入射角 40°，屋脊镜下折 12 mm。检查结果如下：</p>
{table(check_rows(data["draft_checks"], only_bad=True), ["结果", "类别", "对象", "说明"])}
<p>据此做的修改：G2 换成 100 mm 宽（770–830 nm 在 G2 上展开约 46–53 mm，50 mm 的光栅装不下）→ 宽光栅会挡住入射光，入射角改成 45°，让入射光离 G2 更远 → G2 因此伸出台面，整条入射光路往内移 40 mm → 屋脊镜下折改成 15 mm，取样镜的镜架改为下置，让上方的入射光有足够余量。这些修改都是检查结果逐条推出来的。</p>
<a href="layout/{setup}/plan_draft.png"><img src="layout/{setup}/plan_draft.png" alt="初稿施工图"></a>
"""
    return s


def page(datas):
    css = open(os.path.join(os.path.dirname(__file__), "page.css")).read()
    body = "".join(section(k, d, d["meta"]["title"], d["meta"]["intro"]) for k, d in datas.items())
    doc = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Optical Table Pack</title><style>{css}</style></head><body>
<button class="theme" id="theme" title="切换明暗">◐</button>
<main>
<p class="note"><a href="index.html">← 主页</a> · <a href="ideas.html">想法调研</a> · <a href="deep.html">物理检查</a></p>
<h1>光学平台施工包（demo）</h1>
<p class="sub">一份光路规格 → 求解几何 → 自动检查 → 按比例施工图、分步图、摆放表、元件清单。几何由 <code>physics/layout/layout.py</code> 求解，Blender 渲染读取同一份 <code>layout.json</code>。</p>
<div class="cards">
<div class="card"><h4>件库与假设</h4><p>公制光学平台 2400 × 1500 mm，M6 孔，孔距 25 mm。光束高度 100 mm，光斑 1/e² 半径 3 mm。元件是通用尺寸，不对应任何品牌型号，只记录检查需要的关键尺寸（光学件、镜架、调节旋钮、立柱、立柱座、压板底座）。</p></div>
<div class="card"><h4>检查规则</h4><p><b>通光孔径</b>：光斑加 1.5w 的余量要落在通光区域内（≥ 99% 能量通过）。<b>光束遮挡</b>：光束轴线离其他元件 ≥ 1.5w，小于 2.5w 记为"偏紧"。<b>机械干涉</b>：任意两个元件的部件不能重叠（装在平移台上的除外）。<b>台面范围</b>和<b>光程平衡</b>：两臂中心光线的光程由求解器自动配平。</p></div>
</div>
<p class="note">跳转：{" · ".join(f'<a href="#{k}">{html.escape(d["meta"]["title"])}</a>' for k, d in datas.items())}</p>
{body}
<h2>还没做的</h2>
<ul><li>Blender 渲染改为读取 <code>layout.json</code>（下一步）。</li>
<li>元件尺寸换成实验室的真实型号；光栅入射角等参数按实际设计来定。</li>
<li>色散检查（群延迟、GDD 配对、TOD 同号）只对声明了 <code>disp</code> 的光路运行：paper、proposed、proposed_v2。光栅对按 Treacy 公式、玻璃按 Sellmeier 公式计算，透镜像差、光栅效率不在其中。</li>
<li>检查只覆盖几何问题，不涉及偏振、反射率、损伤阈值和热效应。</li></ul>
</main>
<script>
const root=document.documentElement;
try{{const t=localStorage.getItem('theme');if(t)root.dataset.theme=t;}}catch(e){{}}
document.getElementById('theme').addEventListener('click',()=>{{
  const dark=root.dataset.theme?root.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme=dark?'light':'dark';try{{localStorage.setItem('theme',root.dataset.theme);}}catch(e){{}}}});
</script></body></html>"""
    open(os.path.join(OUT, "..", "layout.html"), "w").write(doc)
    print("wrote layout.html")


if __name__ == "__main__":
    only = sys.argv[1:] or list(S.SPECS)
    datas = {s: pack(s) for s in S.SPECS if s in only}
    page(datas)
