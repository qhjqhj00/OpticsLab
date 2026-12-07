"""Reference layouts for the pilot, built through the LabEnv API (also a stress test of the API).
  naive  : output A -> mirror -> 2 mm BBO (direct SHG of the ~250 fs pulse)
  expert : output B -> 50/50 BS -> two compressors with the amplifier's own grating and incidence at separations
           L ∓ δ (Courtney-type opposite chirps) -> lower-level pickoffs -> mirrors -> BBO (small crossing); arm A has
           a U-fold that matches the arm lengths; the crystal is angle-tuned. Uses the hidden parameters (oracle).
Positions come from tracing the central wavelength through the elements placed so far (router trails)."""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import labenv as LE   # noqa: E402
import router as R    # noqa: E402
import simchain as S  # noqa: E402


def central(env):
    src = env._source()
    return R.trace(env.elements(), src.origin, src.direction, src.centre_nm * 1e-3, w_mm=src.beam_radius_mm)


def after(env, eid, k=0, level=None):
    """(point, direction) right after the k-th interaction with element eid on the central ray(s)."""
    for r in central(env):
        hits = [t for t in r.trail if t[0] == eid]
        if len(hits) > k:
            return np.asarray(hits[k][1]), np.asarray(hits[k][2]), r
    return None, None, None


def deg(v):
    return math.degrees(math.atan2(v[1], v[0]))


def grating_item(lines):
    return f"grating_{int(lines)}lpmm_100x50"


def compressor(env, pre, g1_xy, alpha, G, lines, roof_dist=400.0):
    """G1 at g1_xy (incidence alpha, side chosen so the geometry closes), G2 parallel at perpendicular separation G,
    roof mirror after G2. Returns True on success."""
    for side in (+1, -1):
        r = env.place(grating_item(lines), pre + "G1", *g1_xy, incidence_deg=alpha, side=side)
        if not r["ok"]:
            continue
        p1, d1, _ = after(env, pre + "G1")
        if d1 is None:
            env.els.pop(pre + "G1"); continue
        g1 = env.els[pre + "G1"]; n1 = np.array([math.cos(g1["normal"]), math.sin(g1["normal"])])
        p2 = p1 + (G / abs(float(np.dot(d1, n1)))) * d1
        if not (-1150 < p2[0] < 1150 and -850 < p2[1] < 850):
            env.els.pop(pre + "G1"); continue
        r = env.place(grating_item(lines), pre + "G2", *p2, normal_deg=deg(-n1))
        if not r["ok"]:
            env.els.pop(pre + "G1"); continue
        _, d2, _ = after(env, pre + "G2")
        if d2 is None:
            env.els.pop(pre + "G1"); env.els.pop(pre + "G2"); continue
        r = env.place("roof_mirror", pre + "RF", *(p2 + roof_dist * d2), normal_deg=deg(-d2))
        if not r["ok"]:
            env.els.pop(pre + "G1"); env.els.pop(pre + "G2"); continue
        return True
    return False


def build_naive(seed):
    env = LE.LabEnv(seed)
    env.use_port("compressed")
    env.place("mirror_1in", "M1", -700, 300, aim_from=(-1100, 300), aim_to=(-700, 0))
    env.place("BBO_typeI_2.0mm_cut23.4", "X", -700, 0, incidence_deg=0)
    return env


def on_beam(env, guess, level):
    """Closest point to `guess` on the central beam travelling on `level` (place an element where the beam really is)."""
    g = np.asarray(guess, float)
    best = None
    for r in central(env):
        for a, b, lv in zip(r.pts[:-1], r.pts[1:], r.lv):
            if lv != level:
                continue
            ab = b - a
            t = float(np.clip(np.dot(g - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1))
            q = a + t * ab
            d = float(np.linalg.norm(q - g))
            if best is None or d < best[0]:
                best = (d, q)
    return best[1] if best and best[0] < 50 else None


def build_expert(seed, delta=None, crystal="BBO_typeI_1.0mm_cut23.4", X_xy=(-900.0, 75.0), ideal=False,
                 g1A_x=850.0, g1B_x=850.0, yA=-300.0, yB=450.0, roof_dist=400.0, pa_x=680.0, pb_x=640.0, max_stretch_ps=30.0,
                 fold_y=-850.0, amp=None):
    """Courtney-type reference designed for amplifier parameters `amp` (dict amp_lines / amp_alpha / amp_L); default =
    the hidden true values (oracle, baseline variant (i)); pass prior-nominal values for the pure-calculation baseline (ii). δ = the paper's ratio δ/L = 9.2 %
    (Courtney 2019, the E-level gate), capped so each chirped arm stays ≤ max_stretch_ps (recap-2). Geometry knobs are
    parameters so that build_expert_adaptive can search a layout that closes for any grating in the prior."""
    env = LE.LabEnv(seed, ideal=ideal)
    t = dict(env.src_true, **(amp or {}))
    if delta is None:
        delta = 0.092 * t["amp_L"]
        cap = stretch_cap_delta(env, max_stretch_ps, amp=amp)
        delta = min(delta, cap)
    env.expert_delta = delta
    env.use_port("uncompressed")
    assert env.place("beamsplitter_50_50", "BS", -1000, yA, aim_to=(-1000, yB))["ok"]
    assert env.place("mirror_1in", "MB", -1000, yB, aim_to=(g1B_x, yB))["ok"]
    assert compressor(env, "A", tuple(on_beam(env, (g1A_x, yA), 0)), t["amp_alpha"], t["amp_L"] - delta, t["amp_lines"],
                      roof_dist=roof_dist)
    assert compressor(env, "B", tuple(on_beam(env, (g1B_x, yB), 0)), t["amp_alpha"], t["amp_L"] + delta, t["amp_lines"],
                      roof_dist=roof_dist)
    pa = on_beam(env, (pa_x, yA), 1); pb = on_beam(env, (pb_x, yB), 1)
    assert pa is not None and pb is not None, "no lower-level return beam where the pickoffs should go"
    assert env.place("pickoff_D_halfin", "PA", *pa, aim_to=(pa[0], fold_y))["ok"]
    u1 = on_beam(env, (pa[0], fold_y), 1)
    assert u1 is not None
    assert env.place("mirror_1in", "U1", *u1, aim_to=(u1[0] + 80, u1[1]))["ok"]
    u2 = on_beam(env, (u1[0] + 80, u1[1]), 1)
    assert u2 is not None
    ya, yb = X_xy[1] - 15.0, X_xy[1] + 25.0          # final steering heights relative to the crystal
    assert env.place("mirror_1in", "U2", *u2, aim_to=(u2[0], ya))["ok"]
    assert env.place("pickoff_D_halfin", "PB", *pb, aim_to=(pb[0] + 60, yb))["ok"]
    ma = on_beam(env, (u2[0], ya), 1); mb = on_beam(env, (pb[0] + 60, yb), 1)
    assert ma is not None and mb is not None
    assert env.place("mirror_1in", "MA1", *ma, aim_to=X_xy)["ok"]
    assert env.place("mirror_1in", "MB1", *mb, aim_to=X_xy)["ok"]
    x = on_beam(env, X_xy, 1)
    assert x is not None
    r = env.place(crystal, "X", *x, incidence_deg=0)
    assert r["ok"], r
    return env


def stretch_cap_delta(env, max_ps, amp=None):
    """Largest δ whose chirped arm (net phase Treacy(L±δ) − Treacy(L)) stays ≤ max_ps, from the closed form
    (for the ASSUMED amplifier parameters `amp`, default the true ones)."""
    import disp as D
    t = dict(env.src_true, **(amp or {}))
    src = env._source()
    amp = D.treacy(t["amp_lines"], t["amp_alpha"], t["amp_L"])
    def fw(delta):
        ph = lambda w: D.treacy(t["amp_lines"], t["amp_alpha"], t["amp_L"] + delta)(w) - amp(w)
        W = S.W
        sig_w = 2 * math.pi * S.C_CM_FS * src.fwhm_cm1 / (2 * math.sqrt(2 * math.log(2)))
        ok = np.abs(W) < 5 * sig_w                                   # the spectrum only (±5σ)
        p = np.zeros_like(W)
        with np.errstate(invalid="ignore"):
            p[ok] = ph(src.w0 + W[ok])
        ok &= np.isfinite(p)                                          # no propagating order -> no light there
        p = np.where(ok, p, 0.0)
        m = ok & (np.abs(W) < 0.01); p[ok] -= np.polyval(np.polyfit(W[m], p[m], 1), W[ok])
        E = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(np.where(ok, src.amplitude(W) * np.exp(-1j * p), 0))))
        return S.fwhm(S.T, np.abs(E) ** 2) / 1e3
    lo, hi = 1.0, 0.2 * t["amp_L"]
    if fw(hi) <= max_ps:
        return hi
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if fw(mid) <= max_ps else (lo, mid)
    return lo


def layout_ok(env, crystal="X", core_sigma=2.5):
    """Two arms reach the crystal (stray paths < 1 % ignored) and each arm's path carries every traced wavelength
    within ±core_sigma of the spectrum (the far wings may be clipped — a real, small loss)."""
    src = env._source()
    arms, _ = S.trace_spectrum(env.elements(), src, n=21)
    merged = S.merged_arms(arms, src, crystal)
    if len(merged) != 2:
        return False
    core = [l for l in src.sample_lams(21) if abs(2 * math.pi * S.C_UM_FS / l - src.w0) <=
            core_sigma * 2 * math.pi * S.C_CM_FS * src.fwhm_cm1 / (2 * math.sqrt(2 * math.log(2))) + 1e-12]
    return all(all(float(l) in smp for l in core) for _, smp, _ in merged)


def build_expert_adaptive(seed, **kw):
    """Search the geometry knobs until the expert layout closes (see layout_ok) and the arms can be balanced.
    The U-fold depth is first estimated from a trial build (like an experimenter estimating the delay needed),
    then the layout is rebuilt with the fold at that depth."""
    tried = []
    for X_xy in ((-900.0, 75.0), (-900.0, -80.0), (-900.0, 250.0)):
        for g1 in (850.0, 1000.0, 700.0):
            for rd in (400.0, 550.0, 300.0):
                for yB in (450.0, 600.0):
                    for pa_x, pb_x in ((g1 - 170, g1 - 210), (g1 - 250, g1 - 290)):
                        knobs = dict(g1A_x=g1, g1B_x=g1, roof_dist=rd, yB=yB, pa_x=pa_x, pb_x=pb_x, X_xy=X_xy)
                        try:
                            env = build_expert(seed, **knobs, **kw)
                            if not layout_ok(env):
                                tried.append("paths differ"); continue
                            g = arm_gd(env)
                            fy = -850.0 - 0.5 * (g["B"] - g["A"]) * R.C_MM_FS     # deeper fold if arm A is short
                            fy = float(np.clip(fy, -1150.0, -300.0 - 80.0))
                            env = build_expert(seed, **knobs, fold_y=fy, **kw)
                            if not layout_ok(env):
                                tried.append("paths differ after fold"); continue
                            balance(env, X_xy=X_xy)
                            env.expert_geometry = dict(X=X_xy, g1=g1, roof_dist=rd, yB=yB, pa_x=pa_x, pb_x=pb_x, fold_y=fy)
                            return env
                        except (AssertionError, RuntimeError, R.RouterOutOfRange) as ex:
                            tried.append(str(ex)[:40])
    raise RuntimeError(f"no closing expert geometry for seed {seed}; tried {len(tried)}")


def arm_gd(env, crystal="X"):
    """Group delays (fs) of the arms reaching the crystal (oracle inspection for the reference build)."""
    src = env._source()
    arms, _ = S.trace_spectrum(env.elements(), src, n=21)
    out = {}
    for sig, smp in arms.items():
        if sig and sig[-1] == "merge" and crystal in sig:
            out["A" if "PA" in sig else "B"] = S.field_from_samples(src, smp)[1]
    return out


def balance(env, X_xy=(-900.0, 75.0), tol_fs=100.0, it=15):
    """Equalize the arm group delays with the U-fold 'stage': slide U1 and U2 together along the fold axis by half the
    missing path, then re-aim U2 -> MA1 and MA1 -> crystal (each step costs lab time like any move / align)."""
    for _ in range(it):
        g = arm_gd(env)
        if "A" not in g or "B" not in g:
            raise RuntimeError(f"an arm no longer reaches the crystal: {list(g)}")
        d = g["B"] - g["A"]                       # >0: arm A is early -> lengthen arm A
        if abs(d) < tol_fs:
            return d
        half = 0.5 * d * R.C_MM_FS                # each mm of fold depth adds 2 mm of path
        for m in ("U1", "U2"):
            e = env.els[m]
            c = e.get("requested", e)            # command the stage relative to its commanded position
            assert env.move(m, c["x"], c["y"] - half)["ok"]
        u2 = env.els["U2"]; ma = env.els["MA1"]
        assert env.align("U1", aim_to=(u2["x"], u2["y"]))["ok"]
        assert env.align("U2", aim_to=(ma["x"], ma["y"]))["ok"]
        assert env.align("MA1", aim_to=X_xy)["ok"]
    g = arm_gd(env)
    d = g["B"] - g["A"]
    if abs(d) > 2 * tol_fs:
        raise RuntimeError(f"arm delays did not converge: B − A = {d:.0f} fs after {it} iterations")
    return d


def tune_crystal(env, crystal="X", span=1.0, step=0.05):
    """Scan the crystal tilt and keep the angle of maximum SFG power (each point is a measurement)."""
    best = None
    for tilt in np.arange(-span, span + 1e-9, step):
        env.set(crystal, tilt_deg=float(tilt))
        r = env.measure("power_meter", f"crystal:{crystal}")
        p = r["reading"]["sfg_power_au"] if r.get("ok") and r.get("reading") else 0.0
        if best is None or p > best[0]:
            best = (p, float(tilt))
    env.set(crystal, tilt_deg=best[1])
    return best


def oracle_width(env, crystal="X", collection="free"):
    """SFG FWHM (cm⁻¹) with oracle-tuned crystal angle and delay (internal calls: no lab time). Returns (width, tilt)."""
    src = env._source()
    arms, _ = S.trace_spectrum(env.elements(), src, n=21)
    fs = [S.field_from_samples(src, smp) for _, smp, _ in S.merged_arms(arms, src, crystal)]
    if len(fs) == 1:
        fs = fs * 2
    if len(fs) != 2:
        return float("nan"), None
    cr = [e for e in env.elements() if e.id == crystal][0]
    best = None
    for tilt in np.arange(-0.6, 0.61, 0.05):
        cr.params["tilt_deg"] = float(tilt)
        nu, Sp = S.sfg_spectrum(fs[0], fs[1], src, cr, mode=collection)
        if best is None or Sp.sum() > best[0]:
            best = (Sp.sum(), float(tilt))
    cr.params["tilt_deg"] = best[1]
    bestd = None
    for dly in np.arange(-600, 601, 20.0):
        nu, Sp = S.sfg_spectrum(fs[0], fs[1], src, cr, mode=collection, extra_delay_fs=dly)
        if bestd is None or Sp.sum() > bestd[0]:
            bestd = (Sp.sum(), nu, Sp)
    return S.fwhm(bestd[1], bestd[2]), best[1]


def expert_anchor(seed, dG=np.arange(-4.0, 4.01, 0.5)):
    """Upper anchor: the expert layout with the B-arm separation fine-tuned (Courtney's chirp matching) — oracle.
    Steps whose geometry no longer closes (an arm misses the crystal) are skipped and counted."""
    best, failed = None, []
    for g in dG:
        try:
            env = build_expert(seed)
            e1 = env.els["BG1"]; n1 = np.array([math.cos(e1["normal"]), math.sin(e1["normal"])])
            for m in ("BG2", "BRF"):
                e = env.els[m]
                e["x"] += float(g) * float(-n1[0]); e["y"] += float(g) * float(-n1[1])   # move away from G1 by g
            balance(env)
            w, tilt = oracle_width(env)
        except (AssertionError, RuntimeError, R.RouterOutOfRange) as ex:
            failed.append((float(g), str(ex)[:80])); continue
        if best is None or (w == w and w < best[0]):
            best = (w, float(g), tilt)
    return (best if best else (float("nan"), None, None)), failed


def naive_anchor(seed):
    env = build_naive(seed)
    return oracle_width(env)
