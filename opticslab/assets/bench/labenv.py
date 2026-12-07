"""Lab v3 environment (step 4): the agent's action API on top of router / simchain / instruments.

Hidden state per instance (rng seed): the source's true parameters, every placed part's true values within its
tolerance, and an assembly error on every placement / alignment. Every measurement runs the full chain on the current
layout ('switch on'), costs lab time and returns raw data. Out-of-range configurations return
"cannot simulate: <reason>", cost nothing, and are counted separately (user decision 2026-11-18).

Source ports (pilot, Yb 1030 nm), modelled as in the E-level gate (Courtney-type amplifier). Task text (neutral,
no hint of use — recap-2): "output A: after the internal compressor, ~250 fs; output B: the stretched output before
the internal compressor".
  'compressed'   (A): ~250 fs at 1030 nm with a hidden residual GDD
  'uncompressed' (B): = −φ_Treacy of the amplifier's own compressor; lines, incidence and separation all hidden
"""
import copy, hashlib, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "vendor", "physics", "layout")]
import router as R          # noqa: E402
import simchain as S        # noqa: E402
import instruments as I     # noqa: E402
import inventory as INV     # noqa: E402
import disp as D            # noqa: E402
import v3_physics as V3     # noqa: E402

COST = dict(place=0.25, move=0.25, align=0.25, set=0.1, remove=0.1)
SRC_POS = {"compressed": ((-1100.0, 300.0), (1.0, 0.0)), "uncompressed": ((-1100.0, -300.0), (1.0, 0.0))}


FINE_MOVE_MM = 5.0        # moves up to this size are stage adjustments (assumption)
FINE_SIGMA_MM = 0.002     # ±2 µm stage repeatability (assumption)
BACKLASH_MM = 0.008       # v3: 8 µm micrometer backlash on direction reversal
FINE_ALIGN_DEG = 0.5      # re-alignments up to this change are knob adjustments (assumption)
FINE_ANG_SIGMA_DEG = 0.002  # ±0.002° (35 µrad) knob resolution (assumption)

class LabEnv:
    def __init__(self, seed, hours=24.0, ideal=False):
        """ideal=True switches off part tolerances and assembly errors (validation only; the hidden source and
        amplifier parameters are still drawn from the seed)."""
        self.ideal = ideal
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.hours0 = self.hours = hours
        self.els = {}               # id -> dict(item, x, y, normal(rad), params (true), requested)
        self.port = "compressed"
        self.out_of_range = []
        self.log = []
        # v3: deterministic slow thermal/HVAC drift over elapsed lab_hours
        self._drift_lam = V3.LabDrift(seed, "t1_lam_nm", lin_sigma=0.012, cyc_sigma=0.04, period_range=(3.5, 8.0))
        self._drift_gdd = V3.LabDrift(seed, "t1_gdd_fs2", lin_sigma=60.0, cyc_sigma=180.0, period_range=(3.5, 8.0))
        self._drift_y = V3.LabDrift(seed, "t1_src_y_mm", lin_sigma=0.008, cyc_sigma=0.02, period_range=(3.0, 7.0))
        tol = INV.SOURCE["tol"]
        nom = INV.SOURCE["nominal"]
        u = lambda a: float(self.rng.uniform(-a, a))
        self.src_true = dict(centre_nm=nom["centre_nm"] + u(tol["centre_nm"]), fwhm_nm=nom["fwhm_nm"] + u(tol["fwhm_nm"]),
                             residual_gdd=u(tol["residual_gdd_fs2"]), beam_radius_mm=nom["beam_radius_mm"] + u(tol["beam_radius_mm"]),
                             **self._amp_prior())

    def _amp_prior(self):
        """Hidden equivalent compressor of port B (realistic Yb CPA): lines ∈ {1500, 1600, 1740} l/mm, separation
        300–800 mm, incidence 6–14° above Littrow at 1030 nm (Littrow 50.58° / 55.49° / 63.65°, computed).
        W boundary: the router is planar, so a near-Littrow compressor (which needs an out-of-plane roof to keep G2 out
        of the input beam) cannot be built in W; such amplifiers are excluded from the prior rather than mis-simulated.
        (Courtney 2019, the E-level gate: 48.6° vs Littrow 36.6°, i.e. 12° above.)"""
        N = float(self.rng.choice([1500.0, 1600.0, 1740.0]))
        litt = math.degrees(math.asin(1.03e-3 * N / 2))
        a = litt + float(self.rng.uniform(6, 14))
        if math.sin(math.radians(a)) - 1.03e-3 * N <= -1:              # keep a propagating −1 order (never for these N)
            a = litt + 6
        return dict(amp_lines=N, amp_alpha=min(a, 80.0), amp_L=float(self.rng.uniform(300, 800)))

    # ------------------------------------------------------------------ helpers
    def _spend(self, h, what):
        if h > self.hours + 1e-9:
            raise RuntimeError(f"not enough lab time left ({self.hours:.2f} h) for {what} ({h:.2f} h)")
        self.hours -= h
        self.log.append((what, round(h, 3), round(self.hours, 3)))

    def _hours_used(self):
        return max(0.0, float(self.hours0) - float(self.hours))

    def _source(self):
        s = self.src_true
        (o, d) = SRC_POS[self.port]
        h_u = 0.0 if self.ideal else self._hours_used()
        d_lam = self._drift_lam(h_u) if (not self.ideal and hasattr(self, "_drift_lam")) else 0.0
        d_gdd = self._drift_gdd(h_u) if (not self.ideal and hasattr(self, "_drift_gdd")) else 0.0
        d_y = self._drift_y(h_u) if (not self.ideal and hasattr(self, "_drift_y")) else 0.0
        o = (o[0], o[1] + d_y)
        lam = s["centre_nm"] + d_lam
        fwhm_cm1 = s["fwhm_nm"] * 1e7 / lam ** 2
        if self.port == "compressed":
            src = S.Source(lam, fwhm_cm1, o, d, s["beam_radius_mm"], residual_gdd_fs2=s["residual_gdd"] + d_gdd)
        else:
            amp = D.treacy(s["amp_lines"], s["amp_alpha"], s["amp_L"])
            w0_ref = 2.0 * math.pi * S.C_UM_FS / (lam * 1e-3)
            src = S.Source(lam, fwhm_cm1, o, d, s["beam_radius_mm"],
                           extra_phase=lambda w: -amp(w) + 0.5 * d_gdd * (w - w0_ref) ** 2)
        return src

    def _element(self, eid):
        e = self.els[eid]
        inv = INV.INVENTORY[e["item"]]
        p = dict(e["params"], part=inv["part"])
        levels = (1,) if inv["kind"] == "pickoff" else (0, 1)
        n = (math.cos(e["normal"]), math.sin(e["normal"]))
        hw = {"G30": 14, "G50": 24, "G100": 48, "ROOF": 29, "M1": 11.4, "M05": 5.7, "MD": 5.7, "BS1": 11.4, "GLS": 5.5,
              "BBO": 4.5, "F1": p.get("half_width", 11.4), "DUMP": 15}.get(inv["part"], 10)
        kind = inv["kind"] if inv["kind"] not in ("stage",) else None
        return R.Element(eid, kind, (e["x"], e["y"]), n, hw, levels=levels, params=p) if kind else None

    def elements(self):
        return [x for x in (self._element(k) for k in self.els) if x is not None]

    def _central_dir_into(self, eid):
        """Direction of the central-wavelength beam passing closest to element eid's position (traced without eid),
        if it passes within 3 beam radii of it; else None."""
        src = self._source()
        p = np.array([self.els[eid]["x"], self.els[eid]["y"]])
        best = None
        for r in R.trace([e for e in self.elements() if e.id != eid], src.origin, src.direction,
                         src.centre_nm * 1e-3, w_mm=src.beam_radius_mm):
            levels = self._element(eid).levels if self._element(eid) is not None else (0, 1)
            for a, b, lvl in zip(r.pts[:-1], r.pts[1:], r.lv):
                if lvl not in levels:
                    continue                                   # a beam on another height level does not hit eid
                ab = b - a
                t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1))
                dist = float(np.linalg.norm(p - (a + t * ab)))
                if best is None or dist < best[0]:
                    best = (dist, R.unit(ab))
        if best is None or best[0] > 3 * src.beam_radius_mm:
            return None
        return best[1]

    def nearest_beam(self, xy, exclude=None):
        """Where the central-wavelength beam passes closest to point xy (for error messages: like finding the spot
        with an IR card). Returns a short string, or '' if there is no beam."""
        src = self._source()
        p = np.asarray(xy, float)
        best = None
        for r in R.trace([e for e in self.elements() if e.id != exclude], src.origin, src.direction,
                         src.centre_nm * 1e-3, w_mm=src.beam_radius_mm):
            for a, b, lvl in zip(r.pts[:-1], r.pts[1:], r.lv):
                ab = b - a
                t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1))
                q = a + t * ab
                dist = float(np.linalg.norm(p - q))
                if best is None or dist < best[0]:
                    best = (dist, q, math.degrees(math.atan2(ab[1], ab[0])), lvl)
        if best is None:
            return ""
        d, q, hd, lvl = best
        # v3: qualitative IR-card hint only (no exact mm / 0.1 deg coordinate leak)
        return f"; the nearest beam passes nearby on the {'upper' if lvl == 0 else 'lower'} level"

    # ------------------------------------------------------------------ actions
    def use_port(self, port):
        assert port in SRC_POS
        self._spend(COST["set"], f"use_port {port}")
        self.port = port
        return dict(ok=True, source_origin=SRC_POS[port][0], direction=SRC_POS[port][1], hours_left=round(self.hours, 2))

    def place(self, item, eid, x, y, normal_deg=None, aim_from=None, aim_to=None, incidence_deg=None, side=1, **settings):
        """Place an inventory item. Orientation: normal_deg directly; or aim_to (a mirror / splitter steering the beam
        that actually arrives here onto a target point; aim_from only if no beam arrives yet); or incidence_deg relative
        to the beam arriving now (gratings, blocks, crystals). Every alignment leaves a hidden ±0.05° error."""
        if item not in INV.INVENTORY:
            return dict(ok=False, error=f"'{item}' is not in the inventory")
        if eid in self.els:
            return dict(ok=False, error=f"id '{eid}' already used")
        inv = INV.INVENTORY[item]
        self._spend(COST["place"], f"place {eid}")
        true = dict(inv["spec"])
        f = 0.0 if self.ideal else 1.0
        for k, t in inv["tol"].items():
            if k in true and isinstance(true[k], (int, float)):
                true[k] = true[k] + f * float(self.rng.uniform(-t, t))
        if inv["kind"] == "crystal":
            true["cut_deg_true"] = inv["spec"]["cut_deg"] + f * float(self.rng.uniform(-inv["tol"]["cut_deg"], inv["tol"]["cut_deg"]))
            true["merge"] = True
        true.update(settings)
        self.els[eid] = dict(item=item, x=float(x) + f * self.rng.normal(0, 0.2), y=float(y) + f * self.rng.normal(0, 0.2),
                             normal=0.0, params=true, requested=dict(x=x, y=y))
        r = self._orient(eid, normal_deg, aim_from, aim_to, incidence_deg, side)
        if not r["ok"]:
            del self.els[eid]
            return r
        hits = R.collisions(self.elements())
        mine = [h for h in hits if eid in h]
        if mine:
            del self.els[eid]
            others = [a if a != eid else b for a, b in mine]
            where = ", ".join(f"{o} at ({self.els[o]['requested']['x']:.0f}, {self.els[o]['requested']['y']:.0f})"
                              for o in others if o in self.els)
            return dict(ok=False, error=f"cannot place {eid}: its mount collides with {where} (mounts need "
                                        f"clearance; move it further away or change its orientation)")
        return dict(ok=True, hours_left=round(self.hours, 2))

    def _orient(self, eid, normal_deg, aim_from, aim_to, incidence_deg, side, fine_ok=False):
        e = self.els[eid]
        old_normal = e.get("normal")
        err = 0.0                                  # drawn below, once the requested change is known
        if normal_deg is not None:
            cmd_n = e.get("requested_normal")
            if fine_ok and cmd_n is not None and abs(normal_deg - cmd_n) <= FINE_ALIGN_DEG:
                # open-loop knob turn: relative to the actual orientation (keeps the hidden error), small noise
                e["normal"] = old_normal + math.radians(normal_deg - cmd_n)
                e["requested_normal"] = float(normal_deg)
                if not self.ideal:
                    e["normal"] += math.radians(self.rng.normal(0, FINE_ANG_SIGMA_DEG))
                return dict(ok=True)
            e["normal"] = math.radians(normal_deg) + err
            e["requested_normal"] = float(normal_deg)
        elif aim_to is not None:
            # like a real alignment: steer the beam that actually arrives here onto the target point
            # (aim_from is only used when no beam arrives yet, e.g. while building upstream elements later)
            p = np.array([e["x"], e["y"]])
            d_act = self._central_dir_into(eid)
            if d_act is not None:
                d_in = d_act
            elif aim_from is not None:
                d_in = R.unit(p - np.asarray(aim_from, float))
            else:
                return dict(ok=False, error=f"no beam arrives at {eid}: give aim_from or build upstream first"
                            + self.nearest_beam((e["x"], e["y"]), exclude=eid))
            d_out = R.unit(np.asarray(aim_to, float) - p)
            n = R.unit(d_out - d_in)
            e["normal"] = math.atan2(n[1], n[0]) + err
            # closed-loop: steering the spot that is actually seen onto the target (approved semantics)
            e["requested_normal"] = math.degrees(e["normal"])
        elif incidence_deg is not None:
            d = self._central_dir_into(eid)
            if d is None:
                return dict(ok=False, error=f"no beam arrives at {eid}: cannot set an incidence angle"
                            + self.nearest_beam((e["x"], e["y"]), exclude=eid))
            a = math.atan2(-d[1], -d[0])                                    # normal facing the incoming beam
            e["normal"] = a + side * math.radians(incidence_deg) + err
            e["requested_normal"] = math.degrees(e["normal"])
        else:
            return dict(ok=False, error="give normal_deg, aim_from+aim_to, or incidence_deg")
        if not self.ideal:
            # hidden alignment error: a small re-alignment of an element already in place (≤ FINE_ALIGN_DEG of change)
            # is a knob adjustment with FINE_ANG_SIGMA_DEG; a new placement or large re-orientation gets the full
            # ±0.05° assembly error. (ASSUMPTION, 2026-11-18; before, every align re-drew ±0.05°, so iterating an
            # alignment could never converge.)
            big = (not fine_ok or old_normal is None or
                   abs(math.degrees((e["normal"] - old_normal + math.pi) % (2 * math.pi) - math.pi)) > FINE_ALIGN_DEG)
            e["normal"] += math.radians(self.rng.normal(0, 0.05 if big else FINE_ANG_SIGMA_DEG))
        return dict(ok=True)

    def align(self, eid, normal_deg=None, aim_from=None, aim_to=None, incidence_deg=None, side=1):
        self._spend(COST["align"], f"align {eid}")
        return self._orient(eid, normal_deg, aim_from, aim_to, incidence_deg, side, fine_ok=True)

    def move(self, eid, x, y):
        self._spend(COST["move"], f"move {eid}")
        old = (self.els[eid]["x"], self.els[eid]["y"])
        f = 0.0 if self.ideal else 1.0
        # A small move (≤ FINE_MOVE_MM) is a translation-stage / micrometer adjustment: repeatability FINE_SIGMA_MM.
        # A larger move is a re-placement by hand: the full assembly error. (ASSUMPTION, 2026-11-18: typical manual
        # micrometer stage repeatability of a few µm; before this, every move re-drew ±0.2 mm, which made a delay
        # line impossible to set better than ~1–2 ps.)
        # Semantics (recap-2, 2026-11-18): a fine move is RELATIVE to where the element actually is — the stage moves
        # it by the commanded displacement — so the hidden placement error is kept; moving an element "to its own
        # nominal coordinates" therefore does not erase it. Remove + place again = a new hand placement (full error).
        e = self.els[eid]
        cmd = e.get("requested", dict(x=old[0], y=old[1]))
        dx, dy = float(x) - float(cmd["x"]), float(y) - float(cmd["y"])
        if math.hypot(dx, dy) <= FINE_MOVE_MM:
            # v3: micrometer backlash deadband on direction reversal (zero backlash for unidirectional moves)
            prev_dir = e.get("_last_dir", (0, 0))
            sx = (1 if dx > 1e-9 else (-1 if dx < -1e-9 else 0))
            sy = (1 if dy > 1e-9 else (-1 if dy < -1e-9 else 0))
            eff_dx = dx
            eff_dy = dy
            if not self.ideal:
                if sx != 0 and prev_dir[0] != 0 and sx != prev_dir[0]:
                    eff_dx = sx * max(0.0, abs(dx) - BACKLASH_MM)
                if sy != 0 and prev_dir[1] != 0 and sy != prev_dir[1]:
                    eff_dy = sy * max(0.0, abs(dy) - BACKLASH_MM)
            e["x"] = old[0] + eff_dx + f * self.rng.normal(0, FINE_SIGMA_MM)
            e["y"] = old[1] + eff_dy + f * self.rng.normal(0, FINE_SIGMA_MM)
            e["_last_dir"] = (sx if sx != 0 else prev_dir[0], sy if sy != 0 else prev_dir[1])
        else:
            e["x"], e["y"] = float(x) + f * self.rng.normal(0, 0.2), float(y) + f * self.rng.normal(0, 0.2)
            e["_last_dir"] = (0, 0)
        old_cmd = dict(cmd)
        e["requested"] = dict(x=float(x), y=float(y))
        if any(eid in h for h in R.collisions(self.elements())):
            self.els[eid]["x"], self.els[eid]["y"] = old
            self.els[eid]["requested"] = old_cmd
            return dict(ok=False, error=f"cannot move {eid}: collision")
        return dict(ok=True, hours_left=round(self.hours, 2))

    # Settable keys per optic kind (anything else is rejected, not silently stored).
    SETTABLE = {"crystal": {"tilt_deg": (-10.0, 10.0)}, "grating": {"order": None},
                "window": {"half_width_mm": (0.5, 11.4)}}

    def set(self, eid, **settings):
        kind = INV.INVENTORY[self.els[eid]["item"]]["kind"]
        allowed = self.SETTABLE.get(kind, {})
        bad = [k for k in settings if k not in allowed]
        if bad:
            return dict(ok=False, error=f"{eid} ({kind}) has no setting {bad}; settable: {sorted(allowed) or 'none'}")
        upd = {}
        for k, v in settings.items():
            try:
                v = float(v) if k != "order" else int(v)
            except (TypeError, ValueError):
                return dict(ok=False, error=f"{k} must be a number")
            if k == "order" and v not in (-1, 1):
                return dict(ok=False, error="order must be -1 or 1")
            rng = allowed[k]
            if rng and not rng[0] <= v <= rng[1]:
                return dict(ok=False, error=f"{k} must be within {rng}")
            upd["half_width" if k == "half_width_mm" else k] = v
        self._spend(COST["set"], f"set {eid} " + ",".join(sorted(settings)))
        self.els[eid]["params"].update(upd)
        return dict(ok=True, hours_left=round(self.hours, 2))

    def remove(self, eid):
        self._spend(COST["remove"], f"remove {eid}")
        self.els.pop(eid, None)
        return dict(ok=True, hours_left=round(self.hours, 2))

    # ------------------------------------------------------------------ switch on + measure
    def measure(self, instrument, at, **settings):
        """at: 'after:<element id>' (fundamental, through a flip mirror) or 'crystal:<crystal id>' (SFG/SHG output)."""
        if instrument not in INV.INSTRUMENTS:
            return dict(ok=False, error=f"unknown instrument; available: {list(INV.INSTRUMENTS)}")
        try:
            src = self._source()
            els = self.elements()
            if not isinstance(at, str) or ":" not in at or at.split(":", 1)[0] not in ("after", "crystal"):
                return dict(ok=False, error="at must be 'after:<optic id>' or 'crystal:<crystal id>'")
            kind, eid = at.split(":", 1)
            if eid not in self.els:
                return dict(ok=False, error=f"no optic '{eid}' on the table")
            arms, taps = S.trace_spectrum(els, src, taps=(eid,) if kind == "after" else (), n=21)
        except R.RouterOutOfRange as ex:
            self.out_of_range.append(str(ex))
            return dict(ok=False, cannot_simulate=str(ex), cost_h=0.0)
        self._spend(INV.INSTRUMENTS[instrument]["cost_h"], f"measure {instrument} at {at}")
        if kind == "after":
            branches = taps.get(eid, {})
            if not branches:
                return dict(ok=True, reading=None, note=f"no light arrives after {eid}", hours_left=round(self.hours, 2))
            out = {}
            for k, (sig, samples) in enumerate(sorted(branches.items(), key=lambda kv: len(kv[0]))):
                out[f"pass_{k + 1}"] = self._fundamental_reading(instrument, src, samples, settings)
            return dict(ok=True, reading=out, hours_left=round(self.hours, 2))
        # crystal output
        merged = [(sig, smp) for sig, smp, _ in S.merged_arms(arms, src, eid)]
        if not merged:
            return dict(ok=True, reading=None, note=f"no light reaches crystal {eid}", hours_left=round(self.hours, 2))
        if len(merged) > 2:
            self.out_of_range.append("more than two beams in one crystal")
            return dict(ok=False, cannot_simulate="more than two beams mixing in one crystal", cost_h=0.0)
        try:
            fs = [S.field_from_samples(src, smp) for _, smp in merged]
        except R.RouterOutOfRange as ex:
            self.out_of_range.append(str(ex))
            return dict(ok=False, cannot_simulate=str(ex), cost_h=0.0)
        fa, fb = fs[0], fs[-1]                                   # one beam -> SHG (E·E)
        cr = [e for e in els if e.id == eid][0]
        th = math.degrees(math.acos(float(np.clip(np.dot(fa[3], fb[3]), -1, 1))))
        if th > 3.0 or not (0.5 <= src.beam_radius_mm <= 4.0):
            self.out_of_range.append(f"crossing {th:.2f}° / beam radius outside validity")
            return dict(ok=False, cannot_simulate=f"crossing angle {th:.2f}° outside 0–3°", cost_h=0.0)
        nu, sp = S.sfg_spectrum(fa, fb, src, cr, mode=settings.get("collection", "free"),
                                fiber_x_mm=settings.get("fiber_x_mm", 0.0), extra_delay_fs=0.0)
        bad = S.validity([fa, fb], nu, sp)
        if bad:
            refund = INV.INSTRUMENTS[instrument]["cost_h"]      # out of range costs no lab time (user decision)
            self.hours += refund
            self.log.append((f"refund {instrument} (cannot simulate)", -refund, round(self.hours, 3)))
            self.out_of_range.append(bad)
            return dict(ok=False, cannot_simulate=bad, cost_h=0.0)
        if instrument == "spectrometer":
            c = float(nu[np.argmax(sp)]) if sp.max() > 0 else 2e7 / src.centre_nm
            r = I.spectrometer(nu, sp, self.rng, settings.get("start_cm1", c - 100), settings.get("stop_cm1", c + 100),
                               settings.get("resolution_cm1", 1.0), settings.get("points", 200))
        elif instrument == "power_meter":
            r = dict(sfg_power_au=round(float(sp.sum()) * (1 + self.rng.normal(0, 0.01)), 6),
                     note="relative units: absolute SFG efficiency is not modelled")
        else:
            return dict(ok=False, error=f"{instrument} is not available at a crystal output in this lab")
        return dict(ok=True, reading=r, hours_left=round(self.hours, 2))

    def _fundamental_reading(self, instrument, src, samples, st):
        if instrument == "spectrometer":
            lams = np.array(sorted(samples)); nu = 1e4 / lams
            amp = np.array([src.amplitude(2 * math.pi * S.C_UM_FS / l - src.w0) ** 2 * samples[l].power for l in lams])
            o = np.argsort(nu)
            fine = np.linspace(nu[o][0], nu[o][-1], 2000)
            return I.spectrometer(fine, np.interp(fine, nu[o], amp[o]), self.rng, st.get("start_cm1", fine[0]),
                                  st.get("stop_cm1", fine[-1]), st.get("resolution_cm1", 1.0), st.get("points", 200))
        if instrument in ("autocorrelator", "shg_frog"):
            E = S.field_from_samples(src, samples)[0]
            if instrument == "autocorrelator":
                return I.autocorrelator(E, self.rng, st.get("range_fs", 20000.0), st.get("step_fs", 50.0))
            return I.shg_frog(E, self.rng, st.get("range_fs", 20000.0))
        if instrument == "cross_correlator":
            wl = st.get("wavelengths_nm") or [1020, 1030, 1040]
            if not isinstance(wl, (list, tuple)) or len(wl) > 3:
                return dict(error="wavelengths_nm must be a list of at most 3 wavelengths (nm) per measurement")
            return I.cross_correlator(samples, src, self.rng, [float(x) for x in wl])
        if instrument == "power_meter":
            return I.power_meter(samples, src, self.rng)
        if instrument == "camera":
            return I.camera(samples, src, self.rng, st.get("pixels", 32))
        return dict(error=f"unknown instrument {instrument}")

    # ------------------------------------------------------------------ state for scoring / the agent
    def snapshot(self):
        return copy.deepcopy(dict(port=self.port, elements=self.els))
