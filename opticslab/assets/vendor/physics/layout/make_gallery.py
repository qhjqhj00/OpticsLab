"""Pull the published web copies from the render box and build physics/web/gallery.html.

  python3 make_gallery.py          (needs render_local/a100/ssh_a100)

Per setup: the newest perspective still, top view and animation whose job name carries the current layout hash
(older names without a hash are mapped for the first two setups), plus the check summary from the build pack.
"""
import html
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
import specs as S  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "..", "web")
REN = os.path.join(WEB, "renders")
SSH = os.path.join(HERE, "..", "..", "render_local", "a100", "ssh_a100")
LEGACY = {"paper": dict(still="optics-paper-4k", top="optics-paper-top-4k-v2", anim="optics-paper-anim"),
          "proposed": dict(still="optics-proposed-4k", top=None, anim="optics-proposed-anim")}
PAPER = {"paper": "https://doi.org/10.1364/OL.44.000835", "bna_thz": "https://arxiv.org/abs/2510.22284",
         "jolly_mz": "https://arxiv.org/abs/1802.02508", "srs_focusing": "https://arxiv.org/abs/1905.11953",
         "dcns": "https://arxiv.org/abs/2410.19926", "vsfg": "https://arxiv.org/abs/2405.05729", "cfwm": "https://arxiv.org/abs/2503.22025"}


def pull():
    os.makedirs(REN, exist_ok=True)
    have = set(os.listdir(REN))
    names = subprocess.run([SSH, "ls /share/project/qhj/render/out/physics/web/ 2>/dev/null"], capture_output=True, text=True,
                           timeout=60).stdout.split()
    new = [n for n in names if n not in have]
    if new:
        tar = subprocess.Popen([SSH, "cd /share/project/qhj/render/out/physics/web && tar cf - " + " ".join(new)], stdout=subprocess.PIPE)
        subprocess.run(["tar", "xf", "-", "-C", REN], stdin=tar.stdout, check=True, timeout=1800)
        tar.wait()
    # full-resolution 4K clips (~25 MB each) for download, from out/physics (not the web copies)
    os.makedirs(os.path.join(REN, "4k"), exist_ok=True)
    have4 = set(os.listdir(os.path.join(REN, "4k")))
    big = subprocess.run([SSH, "cd /share/project/qhj/render/out/physics && ls *-anim4k.mp4 2>/dev/null"], capture_output=True,
                         text=True, timeout=60).stdout.split()
    for n in [b for b in big if b not in have4]:
        with open(os.path.join(REN, "4k", n + ".part"), "wb") as fh:
            subprocess.run([SSH, f"cat /share/project/qhj/render/out/physics/{n}"], stdout=fh, check=True, timeout=1800)
        os.replace(os.path.join(REN, "4k", n + ".part"), os.path.join(REN, "4k", n))
    return set(os.listdir(REN)) | {"4k/" + n for n in os.listdir(os.path.join(REN, "4k"))}, new


def pick(files, setup, h):
    leg = LEGACY.get(setup, {})
    f = lambda base, ext: f"{base}.{ext}" if base and f"{base}.{ext}" in files else None
    still = f(f"{setup}-{h}-4k", "jpg") or f(leg.get("still"), "jpg")
    top = f(f"{setup}-{h}-top-4k-v2", "jpg") or f(f"{setup}-{h}-top-4k", "jpg") if setup != "proposed_tunable" else \
        f(f"{setup}-{h}-top-4k-v2", "jpg")
    top = top or f(leg.get("top"), "jpg")
    anim = f(f"{setup}-{h}-anim", "mp4") or f(leg.get("anim"), "mp4")
    return still, top, anim


def card(setup, files):
    p = os.path.join(WEB, "layout", setup, "layout.json")
    if not os.path.exists(p):
        return ""
    d = json.load(open(p))
    h, meta, checks = d["hash"], d["meta"], d["checks"]
    n_ok = sum(c["status"] == "pass" for c in checks)
    n_w = sum(c["status"] == "warn" for c in checks)
    n_f = sum(c["status"] == "fail" for c in checks)
    still, top, anim = pick(files, setup, h)
    media = []
    if still:
        media.append(f'<a href="renders/{still}"><img src="renders/{still}" alt="{html.escape(meta["title"])} 效果图" loading="lazy"></a>')
    if top:
        media.append(f'<a href="renders/{top}"><img src="renders/{top}" alt="{html.escape(meta["title"])} 俯视图" loading="lazy"></a>')
    if anim:
        media.append(f'<video src="renders/{anim}" controls muted loop preload="metadata" playsinline></video>')
    k4 = f"4k/{setup}-{h}-anim4k.mp4"
    if k4 in files:
        media.append(f'<p class="note" style="grid-column:1/-1;margin:0"><a href="renders/{k4}" download>下载 4K 动画（3840×2160，约 25 MB）</a></p>')
    missing = [k for k, v in (("效果图", still), ("俯视图", top), ("动画", anim)) if not v]
    src = f' · <a href="{PAPER[setup]}">原论文</a>' if setup in PAPER else ""
    return f"""
<section class="card" id="{setup}">
<h2>{html.escape(meta["title"])}</h2>
<p class="meta"><span class="pill good">通过 {n_ok}</span>{f' <span class="pill warn">偏紧 {n_w}</span>' if n_w else ''}{f' <span class="pill bad">不通过 {n_f}</span>' if n_f else ''}
 · 布局 <code>{h}</code> · <a href="layout.html#{setup}">施工包</a>{src}</p>
<p>{html.escape(meta["intro"])}</p>
<div class="media">{"".join(media)}</div>
{f'<p class="note">尚未渲染或尚未发布：{"、".join(missing)}</p>' if missing else ''}
</section>"""


def main():
    files, new = pull()
    print("pulled", len(new), "new files")
    css = open(os.path.join(HERE, "page.css")).read()
    extra = """.card{margin:22px 0}.card h2{margin:0 0 4px;border:0;padding:0}.meta{font-size:13px;color:var(--muted)}
.media{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:8px}@media (max-width:760px){.media{grid-template-columns:1fr}}
.media img,.media video{width:100%;border-radius:8px;border:1px solid var(--line);background:#000;margin:0}"""
    cards = "".join(card(k, files) for k in S.SPECS)
    doc = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Optics Setups Gallery</title><style>{css}{extra}</style></head><body>
<button class="theme" id="theme" title="切换明暗">◐</button><main>
<p class="note"><a href="index.html">← 主页</a> · <a href="layout.html">施工包</a> · <a href="ideas.html">想法调研</a></p>
<h1>光路总览</h1>
<p class="sub">每套光路：声明式规格 → 几何求解 → 自动检查 → 施工包 → Blender 渲染（效果图、按比例俯视图、啁啾脉冲动画）。
效果图和施工图读的是同一份布局文件，布局哈希一致。元件尺寸是通用件库的假设值，论文没给的角度和位置也都是假设，见各施工包。</p>
<p class="note">{" · ".join(f'<a href="#{k}">{html.escape(S.SPECS[k].meta["title"])}</a>' for k in S.SPECS)}</p>
{cards}
</main><script>
const root=document.documentElement;try{{const t=localStorage.getItem('theme');if(t)root.dataset.theme=t;}}catch(e){{}}
document.getElementById('theme').addEventListener('click',()=>{{const dark=root.dataset.theme?root.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
root.dataset.theme=dark?'light':'dark';try{{localStorage.setItem('theme',root.dataset.theme);}}catch(e){{}}}});
</script></body></html>"""
    open(os.path.join(WEB, "gallery.html"), "w").write(doc)
    print("wrote gallery.html")


if __name__ == "__main__":
    main()
