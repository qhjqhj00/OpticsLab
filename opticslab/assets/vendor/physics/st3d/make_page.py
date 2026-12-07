"""web/st3d.html from st3d/results/*.json (pull them first: bash pull.sh)."""
import html
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "..", "web")
FIG = os.path.join(WEB, "st3d")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 11})


def R(name):
    p = os.path.join(HERE, "results", name + ".json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return None if d.get("quick") else d


def table(rows, head):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tblwrap"><table><tr>{h}</tr>{b}</table></div>'


def fig_cross(d):
    rs = d["results"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for w in sorted({r["w"] for r in rs}):
        rr = sorted([r for r in rs if r["w"] == w], key=lambda r: r["cross"])
        ax[0].plot([r["cross"] for r in rr], [r["fwhm"] for r in rr], "o-", label=f"w = {w:g} mm")
    ax[0].axhline(np.median([r["fwhm_axis"] for r in rs]), color="k", ls=":", lw=1, label="光轴上一点")
    ax[0].set_xlabel("两束交叉角 (°)"); ax[0].set_ylabel("整束和频谱宽 (cm⁻¹)"); ax[0].legend(fontsize=8)
    ax[0].set_title("v2：交叉角 × 光斑半径")
    npz = np.load(os.path.join(HERE, "results", "cross.npz"))
    nu = npz["nu"]
    for k, c in (("w3.0_c0.0", "#888"), ("w3.0_c0.25", "#2a63c9"), ("w3.0_c1.0", "#c8442f")):
        S = npz[k]
        ax[1].plot(nu, S / S.max(), color=c, label=k.replace("w3.0_c", "w = 3 mm，交叉 ") + "°")
    ax[1].set_xlim(-200, 200); ax[1].set_xlabel("和频频率偏移 (cm⁻¹)"); ax[1].legend(fontsize=8); ax[1].set_yticks([])
    ax[1].set_title("整束光谱（光谱仪收全部光）")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "cross.png"), dpi=120); plt.close(fig)


def fig_courtney(d, ft, pf):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    npz = np.load(os.path.join(HERE, "results", "courtney.npz"))
    nu = npz["nu"]
    for k, c, lab in (("built_w3.0_c0.0", "#888", "原文搭法"), ("fix_w3.0_c0.0", "#c8442f", "改一个压缩器")):
        S = npz[k]
        ax[0].plot(nu, S / npz["built_w3.0_c0.0"].max(), color=c, label=lab)
    ax[0].set_xlim(-25, 25); ax[0].set_xlabel("和频频率偏移 (cm⁻¹)"); ax[0].set_ylabel("谱密度（原文 = 1）"); ax[0].legend()
    ax[0].set_title("Courtney 几何，二维，交叉 0°")
    if ft:
        rr = sorted([r for r in ft["results"] if r["param"] == "L_B"], key=lambda r: r["d"])
        ax[1].plot([r["d"] for r in rr], [r["fwhm"] for r in rr], "o-", color="#c8442f")
        ax[1].set_xlabel("改过的压缩器间距误差 (mm)"); ax[1].set_ylabel("整束谱宽 (cm⁻¹)"); ax[1].set_title("间距容差（交叉 0.25°）")
    if pf:
        for case, c in (("built", "#888"), ("fix", "#c8442f")):
            rr = sorted([r for r in pf["results"] if r["case"] == case], key=lambda r: r["rot_mrad"])
            ax[2].plot([r["rot_mrad"] for r in rr], [r["fwhm"] for r in rr], "o-", color=c, label={"built": "原文搭法", "fix": "改一个压缩器"}[case])
        ax[2].set_xlabel("两臂 G2 反向转角 (mrad)"); ax[2].set_ylabel("整束谱宽 (cm⁻¹)"); ax[2].legend()
        ax[2].set_title("交叉 1°：转 G2 补偿脉冲前沿倾斜")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "courtney.png"), dpi=120); plt.close(fig)


def fig_mc(m, name):
    rs = m["results"]
    fw = np.array([r["fwhm"] for r in rs]); en = np.array([r["energy"] for r in rs])
    keys = [k for k in rs[0] if k.startswith(("G1_", "G2_", "roof_"))]
    X = np.array([[abs(r[k]) for k in keys] for r in rs])
    corr = [abs(np.corrcoef(X[:, i], fw)[0, 1]) if X[:, i].std() > 0 else 0 for i in range(len(keys))]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].hist(fw, bins=40, color="#2a63c9")
    ax[0].set_xlabel("整束谱宽 (cm⁻¹)"); ax[0].set_title(f"{name}：{len(rs)} 次装配")
    o = np.argsort(corr)[::-1]
    ax[1].barh([keys[i] for i in o][::-1], [corr[i] for i in o][::-1], color="#c8442f")
    ax[1].set_xlabel("|相关系数|（误差大小 vs 谱宽）"); ax[1].set_title("哪个旋钮最要紧")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"mc_{name}.png"), dpi=120); plt.close(fig)
    return dict(n=len(rs), p50=float(np.median(fw)), p90=float(np.percentile(fw, 90)), worst=float(fw.max()),
                top=[(keys[i], corr[i]) for i in o[:3]])


def main():
    cr, bb, co, ft, pf = R("cross"), R("bbo"), R("courtney"), R("fixtol"), R("pft")
    mv, mc_ = R("mis_v2") or R("mis"), R("mis_courtney")
    mcv, mcc = R("mc_v2") or R("mc"), R("mc_courtney")
    if cr: fig_cross(cr)
    if co: fig_courtney(co, ft, pf)
    mcs = {}
    for m, nm in ((mcv, "v2"), (mcc, "courtney")):
        if m: mcs[nm] = fig_mc(m, nm)
    gpu = json.load(open(os.path.join(HERE, "results", "gpu.json"))) if os.path.exists(os.path.join(HERE, "results", "gpu.json")) else {}
    e = html.escape
    rc = {(r["w"], r["cross"]): r for r in cr["results"]} if cr else {}
    sections = []
    sections.append(f"""<h2>1 · 模型和自检</h2>
<p>每一臂的光场 E(x, y, ω) 放在 GPU 上（torch，complex64）。光栅压缩器按每个波长做精确的三维光线追迹，三维是指 G1、G2 和屋脊镜都可以任意失调。追迹给出每个频率的出射位置、方向和相位，再作用到光场上；之后用角谱法自由传播到 BBO。BBO 里用分步法解 I 类和频（o + o → e），e 光折射率随 k 的方向变化，所以走离和角度接收带宽都会自然出现。</p>
<ul><li>追迹得到的相位和 Treacy 解析式一致，GDD、TOD 误差约 10⁻⁷；对准状态下没有空间啁啾。</li>
<li>交叉角为 0 时，二维结果和一维模型一致：v2 为 35.4 对 35.36 cm⁻¹，Courtney 原文搭法为 4.09 对 4.09 cm⁻¹。</li>
<li>1° 交叉下，和频中心随位置的斜率模拟值为 35.1 cm⁻¹/mm，解析估计 0.60 cm⁻¹/fs × sin1°/c = 34.9 cm⁻¹/mm。</li></ul>
<p class="note">没有建模的部分：泵浦消耗（和频是相对单位）、热效应、光栅在实际入射角下的效率、透镜像差。BBO 的切割面假设为交叉平面（最坏情况）。</p>""")
    if cr:
        sections.append(f"""<h2>2 · 新发现：交叉角把啁啾和频的谱拉宽</h2>
<p>两束光以角度 θ 交叉时，脉冲前沿有 θ 的相对倾斜，横向位置 x 处两臂的相对延迟是 x·θ/c。啁啾和频的中心频率随延迟变化（v2 是 0.60 cm⁻¹/fs），所以和频光变成空间啁啾：每一点都是窄带的，但整束光的谱被拉宽。一维模型看不到这一项。<b>原文和我们的 v2 用的都是 1° 交叉。</b></p>
<a href="st3d/cross.png"><img src="st3d/cross.png" alt="交叉角与光斑半径对和频谱宽的影响"></a>
<p>v2 在 3 mm 光斑下：交叉 1° 时整束 {rc[(3.0, 1.0)]['fwhm']:.0f} cm⁻¹，0.25° 时 {rc[(3.0, 0.25)]['fwhm']:.0f} cm⁻¹，0.1° 时 {rc[(3.0, 0.1)]['fwhm']:.0f} cm⁻¹；光轴上一点始终约 34 cm⁻¹。可以减小交叉角，或者缩小光斑。交叉角也不能为 0，因为要靠它把和频和两臂各自的倍频分开：3 mm 光束的发散角约 0.005°，0.1–0.25° 足够在 1–2 m 后分开。</p>""")
    if bb:
        rows = [(f'{r["L"]:g}', f'{r["dtheta_mrad"]:+.0f}', f'{r["fwhm"]:.1f}', f'{r["energy"] / max(x["energy"] for x in bb["results"]):.3f}') for r in bb["results"] if r["dtheta_mrad"] in (-2, 0, 2)]
        sections.append(f"""<h2>3 · BBO 厚度与相位匹配角</h2>
<p>v2，交叉 0.25°，光斑 3 mm。晶体越厚，相位匹配的接收带宽越窄，它本身也会起滤波作用：4 mm 时整束谱宽降到约 29 cm⁻¹，信号更强，但对晶体角度更敏感（±1 mrad 就掉约 45%）。</p>
{table(rows, ["BBO 厚 (mm)", "角度偏离 (mrad)", "整束谱宽 (cm⁻¹)", "和频能量（相对最大）"])}""")
    if co:
        rcc = {(r["case"], r["w"], r["cross"]): r for r in co["results"]}
        rows = [(e({"built": "原文搭法", "fix": "改一个压缩器"}[k[0]]), f"{k[1]:g}", f"{k[2]:g}", f'{r["fwhm"]:.2f}', f'{r["fwhm_axis"]:.2f}', f'{r["peak"] / rcc[("built", k[1], k[2])]["peak"]:.2f}')
                for k, r in sorted(rcc.items())]
        sections.append(f"""<h2>4 · Courtney 几何：改一个压缩器，在三维模型里依然成立吗</h2>
<a href="st3d/courtney.png"><img src="st3d/courtney.png" alt="Courtney 几何的二维结果、间距容差和脉冲前沿补偿"></a>
{table(rows, ["方案", "光斑 w (mm)", "交叉 (°)", "整束谱宽 (cm⁻¹)", "光轴 (cm⁻¹)", "峰值 / 原文"])}
<ul><li>成立：交叉 0° 时，谱宽从 4.09 收窄到 2.34 cm⁻¹，峰值约为原来的 2.4 倍。改法有两种等价的选择：把 L+δ 那臂改到 69.4°、399.6 mm，或者把 L−δ 那臂改到 40.8°、217.3 mm；两者效果相同，40.8° 更靠近 Littrow 角，衍射效率更好。</li>
<li>改过的那台压缩器，间距必须细调到 ±0.5 mm 以内，偏 1 mm 就退化到 7 cm⁻¹。入射角错 ±0.2° 不要紧，只要重新调一下间距。</li>
<li>交叉角的影响在这里也存在：交叉 1°、光斑 3 mm 时，整束谱宽从 4.09 变成 7.1 cm⁻¹（原文搭法）。<b>补偿办法：</b>把两台压缩器的 G2 各反向转约 5 mrad，让脉冲前沿倾斜正好抵消交叉角，原文搭法的整束谱宽就回到 4.0 cm⁻¹。不用加任何元件。</li>
<li>施工包（<a href="layout.html#paper_fix">paper_fix</a>）沿用 paper 光路的 45° 假设，对应的解是 36.6°、212.8 mm，几乎就是 Littrow 角。这时 G2 落在入射光路上，检查器报了遮挡。真实的近 Littrow 压缩器靠上下错开高度来解决，而布局引擎还不支持这种几何。这一条留作待办。</li></ul>""")
    for m, nm, title in ((mv, "v2", "v2（300 l/mm）"), (mc_, "courtney", "Courtney（1500 l/mm）")):
        if not m:
            continue
        rows = []
        for r in m["results"]:
            if r["ang_mrad"] in (0.0, 0.2, 1.0, 2.0):
                rows.append((e(r["which"]), e(r["axis"]), f'{r["ang_mrad"]:g}', f'{r["ang_disp_x_urad"]:.1f}', f'{r["ang_disp_y_urad"]:.2f}',
                             f'{1e3 * r["out_dx_mm"]:.1f} / {1e3 * r["out_dy_mm"]:.1f}', f'{r["fwhm"]:.2f}', f'{r["energy"] / m["results"][0]["energy"]:.3f}'))
        sections.append(f"""<h2>5 · 单轴失调扫描（三维）：{title}</h2>
<p>每次只转动一个元件的一个轴，光栅指向在 ω₀ 处的偏差视为已用转向镜重新对准。表中“角色散”是 40 fs 带宽两端的方向差，“空间啁啾”是在出口参考面上的位置差。axis 的含义：vert 为绕竖直轴（面内不平行），perp 为绕面内且垂直于刻线的轴（俯仰），normal 为绕法线（刻线扭转）。</p>
{table(rows, ["元件", "轴", "转角 (mrad)", "角色散 x (µrad)", "角色散 y (µrad)", "空间啁啾 x / y (µm)", "整束谱宽 (cm⁻¹)", "能量 / 对准"])}""")
    for nm, s in mcs.items():
        sections.append(f"""<h2>6 · 蒙特卡洛：{e(nm)}</h2>
<p>{"v2（300 l/mm）" if nm == "v2" else "Courtney 原文搭法（1500 l/mm，扰动 L+δ 那台压缩器）"}，交叉 0.25°，光斑 3 mm。每次装配同时加入随机误差（1σ）：光栅三轴各 0.2 mrad，屋脊镜两轴各 0.5 mrad。用二维模型计算，因为单轴扫描已经证实面外误差在双程结构里被抵消到微米、微弧度量级。</p>
<a href="st3d/mc_{nm}.png"><img src="st3d/mc_{nm}.png" alt="蒙特卡洛分布"></a>
<p>{s["n"]} 次：谱宽中位数 {s["p50"]:.2f} cm⁻¹，P90 {s["p90"]:.2f}，最差 {s["worst"]:.2f}。分布很窄：<b>双程压缩器对角度失调非常宽容</b>，分布的宽度主要来自 G2 绕竖直轴的转动（相关系数最高的是 {"、".join(f"{k}（{c:.2f}）" for k, c in s["top"])}）。它带来的角色散会让脉冲前沿倾斜，在有交叉角时反而会把谱宽收窄一点，原理和第 4 节的补偿相同。真正要卡紧的是光栅间距（第 4 节）和交叉角（第 2 节），不是光栅角度。</p>""")
    if gpu:
        sections.append(f"""<h2>GPU 用量</h2><p>{e(gpu.get("text", ""))}</p>""")
    css = open(os.path.join(HERE, "..", "layout", "page.css")).read()
    doc = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Spatiotemporal SFG</title><style>{css}</style></head><body>
<button class="theme" id="theme" title="切换明暗">◐</button><main>
<p class="note"><a href="index.html">← 主页</a> · <a href="deep.html">物理检查（一维）</a> · <a href="layout.html">施工包</a></p>
<h1>三维时空模拟：一维模型看不到的东西</h1>
<p class="sub">2026-11-17 · A100 · 代码 <code>physics/st3d/</code>（rays.py 光线追迹，field.py 光场，bbo.py 和频，studies.py 各项研究）。</p>
<div class="cards">
<div class="card"><h4>讲解视频</h4><p><a href="st3d/v2film.mp4">st3d/v2film.mp4</a>：初稿 → 检查 → v2 → 啁啾脉冲 → 交叉角。（4K，渲染完成后出现）</p></div>
</div>
{"".join(sections)}
</main><script>
const root=document.documentElement;
try{{const t=localStorage.getItem('theme');if(t)root.dataset.theme=t;}}catch(e){{}}
document.getElementById('theme').addEventListener('click',()=>{{
  const dark=root.dataset.theme?root.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme=dark?'light':'dark';try{{localStorage.setItem('theme',root.dataset.theme);}}catch(e){{}}}});
</script></body></html>"""
    open(os.path.join(WEB, "st3d.html"), "w").write(doc)
    print("wrote st3d.html", list(mcs))


if __name__ == "__main__":
    main()
