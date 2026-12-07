"""L1 lab with an OPEN measurement space (v3, recap-2 2026-11-18): any instrument, at any position (after any element),
with settings; every measurement costs lab time and has noise; readings are raw traces that need interpretation.

Seed line of the chirped-seed NOPA (arXiv 2605.02749 family):
    OSC -> CM (chirped-mirror pair, k bounces) -> PER (periscope, 2 mirrors) -> POL (polarizer, sets horizontal)
        -> STR (stretcher: 12.7 mm N-SF1 PBS cube, transmits horizontal) -> AMP_IN
Hidden state = a nominal line plus ONE fault (drawn), with a random magnitude. Physics used for readings (all P-level):
  material dispersion from cited Sellmeier data; exact spectral phase -> time domain; Gaussian spectrum with hard
  band edges; Malus projection for polarizers / PBS.
  (A misoriented-birefringent-plate fault was drafted and removed: the o and e replicas are orthogonally polarized, so
  the SHG autocorrelator reading needs a polarization-resolved, partially coherent model that is not validated.)
Instrument time costs (hours) model a real lab day; moving an instrument to a new position costs extra alignment time.
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "vendor", "physics", "layout")]
import materials as M   # noqa: E402

C = M.C_UM_FS
POSITIONS = ["OSC", "CM", "PER", "POL", "STR", "AMP_IN"]          # "after <element>"; AMP_IN = same as after STR
COST = dict(spectrometer=0.5, autocorrelator=1.0, xcorr=1.5, power_meter=0.25, polarization=0.5)
MOVE_COST = 0.5
NOMINAL_CM_GDD = -60.0          # fs² per bounce (a typical double-chirped mirror), nominal 4 bounces


def n_any(mat, lam):
    import disp as VD
    return float(VD.n_glass(mat, lam)) if mat in ("SF11", "FS") else float(M.n(mat, lam))


class Line:
    """Nominal seed line + hidden fault. Each element maps (field spectrum, polarization) -> (field, polarization)."""

    def __init__(self, fault, mag, rng):
        self.fault, self.mag, self.rng = fault, mag, rng
        self.band = (600.0, 1200.0)
        self.cm_bounces = 4
        self.pol_in_deg = 0.0           # polarization angle entering POL (0 = horizontal)
        self.str_elem = ("N-SF1", 12.7, 0.0)      # (material, mm, incidence)
        if fault == "narrow_spectrum":
            self.band = (800 - mag / 2, 800 + mag / 2)
        elif fault == "extra_cm_bounces":
            self.cm_bounces = 4 + int(mag)
        elif fault == "wrong_stretcher":
            self.str_elem = ("sapphire_o", float(mag), 0.0)
        elif fault == "upstream_glass":
            self.extra_glass = ("FS", float(mag))         # an extra FS plate left in before CM (adds +GDD)
        elif fault == "polarization_rotated":
            self.pol_in_deg = float(mag)                  # periscope rotates polarization; POL then clips power
        self.extra_glass = getattr(self, "extra_glass", None)

    # spectral phase (rad) accumulated up to and including element `upto`
    def phase(self, w, upto):
        lam = 2 * math.pi * C / w
        ph = np.zeros_like(w)
        idx = POSITIONS.index(upto if upto != "AMP_IN" else "STR")
        if self.extra_glass:                 # left inside the oscillator output: present at every position
            g, L = self.extra_glass
            ph += self._glass_phase(g, L, w)
        if idx >= POSITIONS.index("CM"):
            ph += 0.5 * NOMINAL_CM_GDD * self.cm_bounces * (w - 2 * math.pi * C / 0.8) ** 2
        if idx >= POSITIONS.index("STR"):
            g, L, _ = self.str_elem
            ph += self._glass_phase(g, L, w)
        return ph

    def _glass_phase(self, g, L, w):
        lam = 2 * math.pi * C / w
        if g in ("SF11", "FS"):
            import disp as VD
            n = VD.n_glass(g, lam)
        else:
            n = M.n(g, lam)
        return n * w / C * 1e3 * L

    def transmission(self, upto):
        """Power transmission up to `upto` (Malus at POL; PBS transmits the horizontal component)."""
        idx = POSITIONS.index(upto if upto != "AMP_IN" else "STR")
        T = 1.0
        if idx >= POSITIONS.index("POL"):
            T *= math.cos(math.radians(self.pol_in_deg)) ** 2
        return T

    def field(self, upto, nt=2 ** 15, dt=0.5):
        w0 = 2 * math.pi * C / 0.8
        W = np.fft.fftshift(np.fft.fftfreq(nt, dt)) * 2 * math.pi
        w = w0 + W
        lam_nm = 2 * math.pi * C / np.where(w > 0, w, 1) * 1e3
        ok = (lam_nm >= self.band[0]) & (lam_nm <= self.band[1])
        sig = 4.4 / (2 * math.sqrt(2 * math.log(2)))
        S = np.where(ok, np.exp(-(W ** 2) * sig ** 2), 0.0) * math.sqrt(self.transmission(upto))
        ph = np.zeros_like(w)
        ph[ok] = self.phase(w[ok], upto)
        m = ok & (np.abs(W) < 0.02)
        ph[ok] -= np.polyval(np.polyfit(W[m], ph[m], 1), W[ok])
        E = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(S * np.exp(-1j * ph))))
        t = (np.arange(nt) - nt // 2) * dt
        return t, E, lam_nm, np.abs(S) ** 2


class Lab:
    def __init__(self, line, hours, rng):
        self.line, self.hours, self.rng, self.log, self.where = line, hours, rng, [], {}

    def _charge(self, inst, pos):
        c = COST[inst] + (MOVE_COST if self.where.get(inst) != pos else 0.0)
        if c > self.hours + 1e-9:
            raise RuntimeError(f"not enough lab time left ({self.hours:.2f} h) for {inst} at {pos} ({c:.2f} h)")
        self.hours -= c
        self.where[inst] = pos
        return c

    def measure(self, instrument, position, **s):
        if position not in POSITIONS:
            raise ValueError(f"position must be one of {POSITIONS}")
        if instrument not in COST:
            raise ValueError(f"instrument must be one of {list(COST)}")
        cost = self._charge(instrument, position)
        r = getattr(self, "_" + instrument)(position, **s)
        self.log.append(dict(instrument=instrument, position=position, settings=s, cost_h=cost))
        return dict(r, cost_h=cost, hours_left=round(self.hours, 2))

    def _spectrometer(self, pos, start_nm=550, stop_nm=1250, step_nm=10):
        t, E, lam, S = self.line.field(pos)
        grid = np.arange(start_nm, stop_nm + 1e-9, max(step_nm, 1.0))
        o = np.argsort(lam)
        y = np.interp(grid, lam[o], S[o]) * (1 + self.rng.normal(0, 0.02, len(grid))) + self.rng.normal(0, 0.003, len(grid))
        return dict(wavelength_nm=[float(x) for x in grid], intensity=[round(float(v), 4) for v in y])

    def _autocorrelator(self, pos, range_fs=3000, step_fs=20):
        t, E, _, _ = self.line.field(pos)
        I = np.abs(E) ** 2
        ac = np.convolve(I, I[::-1], mode="same")
        ac = ac / ac.max()
        grid = np.arange(-range_fs / 2, range_fs / 2 + 1e-9, max(step_fs, 2.0))
        y = np.interp(grid, t, ac) * (1 + self.rng.normal(0, 0.02, len(grid)))
        return dict(delay_fs=[float(x) for x in grid], signal=[round(float(v), 4) for v in y])

    def _xcorr(self, pos, wavelengths_nm=(700, 900)):
        """Arrival time (fs) of spectral components relative to 800 nm (σ = 5 fs); null outside the band."""
        w = 2 * math.pi * C / (np.array(wavelengths_nm[:3], float) * 1e-3)
        h = 1e-4
        w0 = 2 * math.pi * C / 0.8
        gd = lambda ww: (self.line.phase(np.array([ww + h]), pos)[0] - self.line.phase(np.array([ww - h]), pos)[0]) / (2 * h)
        g0 = gd(w0)
        out = {}
        for l, ww in zip(wavelengths_nm[:3], w):
            inside = self.line.band[0] <= l <= self.line.band[1]
            out[str(l)] = float(gd(ww) - g0 + self.rng.normal(0, 5)) if inside else None
        return dict(arrival_fs=out)

    def _power_meter(self, pos):
        return dict(relative_power=round(self.line.transmission(pos) * (1 + self.rng.normal(0, 0.01)), 4))

    def _polarization(self, pos, analyzer_deg=0.0):
        """Transmitted fraction through an analyzer at angle analyzer_deg (0 = horizontal)."""
        idx = POSITIONS.index(pos if pos != "AMP_IN" else "STR")
        ang = self.line.pol_in_deg if idx < POSITIONS.index("POL") else 0.0
        frac = math.cos(math.radians(ang - analyzer_deg)) ** 2
        return dict(transmitted_fraction=round(frac * (1 + self.rng.normal(0, 0.01)), 4))
