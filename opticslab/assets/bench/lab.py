"""L1 (build-level) lab environment — interface draft (D6–D7), with a minimal working world for the NOPA tasks.

An agent builds a seed arm from an *ideal inventory* (generic specs, unlimited quantity; stated in the task), then
spends a query budget on instrument readings. Every reading carries `validated`: whether the physics behind that
number has been checked against experiment/closed form in D3 (see d3/*_report.md). Unvalidated readings may be
shown to the agent but must never be used as ground truth for scoring.

Speed tiers (design target):  geometry / Gaussian-beam / dispersion  ~ms  (always on)
                              1D NOPA selection model                ~0.1 s
                              opa3d / st3d                           ~minutes on A100, only for specific readings
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import materials as M  # noqa: E402

C = M.C_UM_FS

# ---- ideal inventory: name -> spec (generic, unlimited quantity) --------------------------------------------------
INVENTORY = {
    **{f"sapphire_window_{t}mm": dict(kind="plate", material="sapphire", L=t, birefringent=True) for t in (3, 5, 10)},
    **{f"NSF1_cube_{t}mm": dict(kind="cube", material="N-SF1", L=t) for t in (10, 12.7, 25.4)},
    **{f"NSF10_block_{t}mm": dict(kind="plate", material="N-SF10", L=t) for t in (10, 20, 30)},
}
INSTRUMENTS = {
    "autocorrelator": "intensity autocorrelation FWHM of the seed after the arm (fs)",
    "imaging_spectrometer": "centroid wavelength vs position across the beam -> lateral spatial chirp (µm over 680-1000 nm)",
    "delay_scan_spectrum": "NOPA output spectrum FWHM (nm) at the pump delay tuned to a target wavelength",
    "polarization_analyzer": "fraction of seed energy in the orthogonal polarization and its delay (fs)",
}


class Lab:
    def __init__(self, budget=4, hidden=None, tau_p=180.0, seed_tau=4.4, beam_mm=1.2):
        """hidden: world state the agent cannot see, e.g. {'c_axis_tilt_deg': 10} for a sapphire window."""
        self.budget, self.hidden, self.tau_p, self.seed_tau, self.beam = budget, hidden or {}, tau_p, seed_tau, beam_mm
        self.arm, self.log = [], []

    # ---- build actions (free) --------------------------------------------------------------------------------
    def place(self, item, incidence_deg=0.0):
        if item not in INVENTORY:
            raise ValueError(f"{item} is not in the inventory")
        self.arm.append(dict(item=item, incidence_deg=incidence_deg, **INVENTORY[item]))
        return self._state()

    def clear(self):
        self.arm = []
        return self._state()

    def _state(self):
        return [dict(item=e["item"], incidence_deg=e["incidence_deg"]) for e in self.arm]

    # ---- physics helpers (validated: material dispersion, Snell geometry) --------------------------------------
    def _path(self, e, lam=0.8):
        name = "sapphire_o" if e["material"] == "sapphire" else e["material"]
        th = math.radians(e["incidence_deg"])
        return name, e["L"] / math.cos(math.asin(math.sin(th) / float(M.n(name, lam))))

    def _phase(self, w):
        """Exact spectral phase of the arm (rad), w in rad/fs (array): each parallel plate of thickness L at incidence θ
        contributes (ω/c)·L·sqrt(n(ω)² − sin²θ)  (reduces to n·ω·L/c at normal incidence).
        Note: 'n(λ) × in-glass path(λ)' is NOT equivalent — it was 12 % off in the group-delay spread of the
        47.5° sapphire plate; a fixed 800 nm path agrees with the exact form to 0.15 %."""
        w = np.asarray(w, float)
        tot = np.zeros_like(w)
        for e in self.arm:
            name = "sapphire_o" if e["material"] == "sapphire" else e["material"]
            s2 = math.sin(math.radians(e["incidence_deg"])) ** 2
            n = M.n(name, 2 * math.pi * C / w)
            tot = tot + w / C * 1e3 * e["L"] * np.sqrt(n ** 2 - s2)
        return tot

    def _gd(self, lam, h=1e-4):
        """Group delay (fs) through the arm from the exact phase; lam (µm) may be an array."""
        w = 2 * math.pi * C / np.asarray(lam, float)
        return (self._phase(w + h) - self._phase(w - h)) / (2 * h)

    def _seed_after(self):
        """Exact-phase propagation of the TL Gaussian seed through the arm; returns (t, |E|², λ-mapping)."""
        lam0 = 0.8
        w0 = 2 * math.pi * C / lam0
        nt, dt = 2 ** 15, 0.5
        t = (np.arange(nt) - nt // 2) * dt
        W = np.fft.fftshift(np.fft.fftfreq(nt, dt)) * 2 * math.pi
        w = w0 + W
        sig = self.seed_tau / (2 * math.sqrt(2 * math.log(2)))
        S = np.exp(-(W ** 2) * sig ** 2)
        lam = 2 * math.pi * C / np.where(w > 0, w, 1)
        ok = (lam > 0.4) & (lam < 1.5)
        ph = np.zeros_like(w)
        ph[ok] = self._phase(w[ok])
        m = ok & (np.abs(W) < 0.02)
        if self.arm:
            ph[ok] -= np.polyval(np.polyfit(W[m], ph[m], 1), W[ok])
        E = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(np.where(ok, S * np.exp(-1j * ph), 0))))
        return t, np.abs(E) ** 2

    # ---- instruments (each costs 1 query) ----------------------------------------------------------------------
    def measure(self, instrument, **kw):
        if self.budget <= 0:
            return dict(error="query budget exhausted")
        if instrument not in INSTRUMENTS:
            return dict(error=f"unknown instrument {instrument}; available: {list(INSTRUMENTS)}")
        self.budget -= 1
        r = getattr(self, "_" + instrument)(**kw)
        self.log.append(dict(instrument=instrument, kw=kw, arm=self._state(), reading=r))
        return r

    def _autocorrelator(self):
        t, I = self._seed_after()
        ac = np.convolve(I, I[::-1], mode="same")
        return dict(value=_fwhm(t, ac), unit="fs", validated=True,
                    note="intensity autocorrelation of the seed; exact material phase (D3 #2: GDD and mapping verified)")

    def _imaging_spectrometer(self):
        tot = 0.0
        for e in self.arm:
            if e["incidence_deg"] == 0:
                continue
            name, _ = self._path(e)
            th = math.radians(e["incidence_deg"])
            sh = lambda lam: e["L"] * math.sin(th) * (1 - math.cos(th) / math.sqrt(float(M.n(name, lam)) ** 2 - math.sin(th) ** 2))
            tot += sh(0.68) - sh(1.0)
        return dict(value=abs(tot) * 1e3, unit="µm lateral shift 680 vs 1000 nm", beam_diameter_mm=self.beam,
                    validated=True, note="parallel plates: Snell lateral displacement only (no angular dispersion)")

    def _delay_scan_spectrum(self, target_nm=840.0, lnG=9.2):
        lam = np.linspace(0.62, 1.15, 3000)
        gd = self._gd(lam)
        t0 = np.interp(target_nm * 1e-3, lam, gd)
        s = self.tau_p / (2 * math.sqrt(2 * math.log(2)))
        sigw = (0.441 / self.seed_tau) * 2 * math.pi / (2 * math.sqrt(2 * math.log(2)))
        seed = np.exp(-(2 * math.pi * C / lam - 2 * math.pi * C / 0.8) ** 2 / (2 * sigw ** 2))
        spec = seed * np.exp(lnG * np.exp(-(gd - t0) ** 2 / (4 * s ** 2)))
        o = np.argsort(lam)
        return dict(value=_fwhm(lam[o] * 1e3, spec[o]), unit="nm", validated=False,
                    note="L1 selection model without saturation; only validated as a range (D3 #2). Not for scoring.")

    def _polarization_analyzer(self):
        tilt = self.hidden.get("c_axis_tilt_deg", 0.0)
        out = []
        for e in self.arm:
            if e.get("birefringent") and tilt:
                frac = math.sin(2 * math.radians(tilt)) ** 2 / 2          # crude projection model (draft)
                _, L = self._path(e)
                d = M.dispersion("sapphire_o", 0.8, L)["gd_fs"] - M.dispersion("sapphire_e", 0.8, L)["gd_fs"]
                out.append(dict(item=e["item"], orthogonal_fraction=frac, delay_fs=d))
        return dict(value=out, validated=False,
                    note="o/e delay from validated Sellmeier; the energy split is a draft projection model")


def _fwhm(x, y):
    y = np.asarray(y, float); y = y / y.max(); i = np.where(y >= 0.5)[0]
    c = lambda a, b: x[a] + (0.5 - y[a]) * (x[b] - x[a]) / (y[b] - y[a])
    return float(abs(c(i[-1], i[-1] + 1) - c(i[0] - 1, i[0])))


if __name__ == "__main__":
    # replay of the T3 sample: the paper's first design, then the fix
    lab = Lab(budget=4, hidden={"c_axis_tilt_deg": 0.0})
    lab.place("sapphire_window_5mm", incidence_deg=47.5)
    for ins in ("autocorrelator", "imaging_spectrometer", "delay_scan_spectrum"):
        print(ins, json.dumps(lab.measure(ins), ensure_ascii=False))
    lab.clear(); lab.place("NSF1_cube_12.7mm")
    print("after fix: delay_scan_spectrum", json.dumps(lab.measure("delay_scan_spectrum"), ensure_ascii=False))
    print("budget left", lab.budget, "| 5th query ->", lab.measure("autocorrelator"))
