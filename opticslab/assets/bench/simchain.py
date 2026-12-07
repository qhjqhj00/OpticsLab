"""Lab v3 simulation chain (step 3): router -> exact per-arm spectral phase -> fields -> SFG at the merge crystal ->
instruments with raw data and noise.

Tiers (plan): geometry + dispersion every run (router, ms); 1D SFG + crossing integration (this module, < 1 s);
st3d only for validation (the crossing model here is the analytic local-delay integral, checked against st3d:
5.2 vs 5.16 cm⁻¹, gate/report.md).

Conventions: spectral field × exp(−iφ(ω)), φ = Σ k·ℓ (+ grating terms), as vendor disp.py. Times in fs, ω in rad/fs.
Physics levels: 1D chirped SFG bandwidth E-level at 795 nm for δ = 15–32 mm (Courtney 2019, gate); everything else here
P-level (closed forms / cited Sellmeier). SFG absolute efficiency is NOT modelled: SFG power is relative (a.u.).
"""
import math, os, sys
from dataclasses import dataclass, field
import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import router as R      # noqa: E402
import materials as M   # noqa: E402

C_UM_FS = 0.299792458
C_CM_FS = 2.99792458e-5
N_T, DT = 2 ** int(os.environ.get("SIMCHAIN_LOG2N", "17")), 2.0   # default 2^17: 262 ps window, 0.127 cm⁻¹ resolution
T = (np.arange(N_T) - N_T // 2) * DT
W = np.fft.fftshift(np.fft.fftfreq(N_T, DT)) * 2 * math.pi
NU = W / (2 * math.pi * C_CM_FS)             # cm⁻¹ offset


@dataclass
class Source:
    centre_nm: float
    fwhm_cm1: float                           # intensity FWHM of the spectrum (cm⁻¹)
    origin: tuple
    direction: tuple
    beam_radius_mm: float = 2.0
    level: int = 0
    residual_gdd_fs2: float = 0.0
    extra_phase: object = None                # callable φ(ω) added at the source (e.g. an amplifier's stretched output)

    @property
    def w0(self):
        return 2 * math.pi * C_UM_FS / (self.centre_nm * 1e-3)

    def sample_lams(self, n=61, span_sigma=4.0):
        sig_w = 2 * math.pi * C_CM_FS * self.fwhm_cm1 / (2 * math.sqrt(2 * math.log(2)))
        ws = self.w0 + np.linspace(-span_sigma, span_sigma, n) * sig_w
        return 2 * math.pi * C_UM_FS / ws

    def amplitude(self, Om):
        sig_w = 2 * math.pi * C_CM_FS * self.fwhm_cm1 / (2 * math.sqrt(2 * math.log(2)))
        return np.exp(-(Om ** 2) / (4 * sig_w ** 2))              # field (intensity σ = sig_w)

    def phase(self, w):
        p = 0.5 * self.residual_gdd_fs2 * (w - self.w0) ** 2
        if self.extra_phase is not None:
            p = p + self.extra_phase(w)
        return p


def _signature(ray):
    return tuple(h[0] for h in ray.hits if isinstance(h[0], str) and h[0] not in ("edge",))


def trace_spectrum(elements, src, taps=(), n=61):
    """Trace src.sample_lams through the layout. Returns {arm signature: {lam: Ray}} for rays that reach a merge
    crystal or a detector, and {tap_id: {branch signature: {lam: Ray}}}."""
    arms, tapd = {}, {}
    for lam in src.sample_lams(n):
        log = {}
        for r in R.trace(elements, src.origin, src.direction, float(lam), w_mm=src.beam_radius_mm,
                         level=src.level, taps=taps, tap_log=log):
            if r.hits and r.hits[-1][0] in ("merge",) or (r.hits and r.hits[-1][0] not in ("lost",) and r.power > 0):
                arms.setdefault(_signature(r), {})[float(lam)] = r
        for tid, rays in log.items():
            for r in rays:
                tapd.setdefault(tid, {}).setdefault(_signature(r), {})[float(lam)] = r
    return arms, tapd


def merged_arms(arms, src, crystal_id, min_frac=0.01):
    """Signatures reaching crystal_id, with stray paths carrying < min_frac of the merged energy dropped (a weak stray
    beam is treated as background — approximation, documented). Returns [(signature, samples, energy fraction)]."""
    rows = []
    for sig, smp in arms.items():
        if sig and sig[-1] == "merge" and crystal_id in sig:
            e = sum(src.amplitude(2 * math.pi * C_UM_FS / l - src.w0) ** 2 * r.power for l, r in smp.items())
            rows.append((sig, smp, e))
    tot = sum(r[2] for r in rows) or 1.0
    return [(sig, smp, e / tot) for sig, smp, e in rows if e / tot >= min_frac]


MIN_SAMPLES = 5          # fewer sampled wavelengths than this in one beam: spectrum too clipped to model


def field_from_samples(src, samples):
    """Complex envelope E(t) on the global grid from per-wavelength ray samples (phase, power). The absolute group
    delay at ω0 is kept (it decides temporal overlap between arms). Returns E, gd0 (fs), mean position / direction."""
    if len(samples) < MIN_SAMPLES:
        raise R.RouterOutOfRange(f"only {len(samples)} of the sampled wavelengths of a beam get through (a heavily "
                                 "spectrally clipped beam: outside the validated regime)")
    lams = np.array(sorted(samples))
    ws = 2 * math.pi * C_UM_FS / lams
    order = np.argsort(ws)
    ws = ws[order]
    rays = [samples[l] for l in lams[order]]
    ph = np.array([r.phase for r in rays])
    pw = np.array([r.power for r in rays])
    lin = np.polyfit(ws - src.w0, ph, 1)
    # group delay at ω0 = LOCAL derivative of the traced phase. (A broadband linear-fit slope picks up a TOD term,
    # d·⟨Ω⁴⟩/(6⟨Ω²⟩), which made two opposite-TOD arms look ~1 ps apart — bug found 2026-11-18.)
    gd0 = float(CubicSpline(ws, ph).derivative()(src.w0))
    resid = CubicSpline(ws, ph - np.polyval(lin, ws - src.w0))
    tr = CubicSpline(ws, pw)
    w = src.w0 + W
    inside = (w >= ws[0]) & (w <= ws[-1])
    phi = np.where(inside, resid(np.clip(w, ws[0], ws[-1])) + src.phase(w), 0.0)
    amp = np.where(inside, src.amplitude(W) * np.sqrt(np.clip(tr(np.clip(w, ws[0], ws[-1])), 0, None)), 0.0)
    E = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(amp * np.exp(-1j * phi))))
    i0 = int(np.argmin(np.abs(ws - src.w0)))
    # aliasing guard (bug found 2026-11-18: a 560 ps chirp wrapped round the 262 ps window and read as 0.3 ps):
    # the spread of group delay dφ/dω over the occupied spectrum, computed from the phase, not from the aliased E(t)
    occ = inside & (amp > 1e-3 * amp.max()) if amp.max() > 0 else inside
    occ = occ & np.roll(occ, 1) & np.roll(occ, -1)          # interior points only (φ is set to 0 outside the band)
    gd = np.gradient(phi, W[1] - W[0])
    gd_span = float(gd[occ].max() - gd[occ].min()) if occ.sum() > 2 else 0.0
    return (E, float(gd0 + 0.0), rays[i0].o.copy(), rays[i0].d.copy(),
            float(np.sum(pw * src.amplitude(ws - src.w0) ** 2) / np.sum(src.amplitude(ws - src.w0) ** 2)), gd_span)


def bbo_acceptance(nu3_cm1_abs, crystal, src):
    """Type-I SHG-like phase-matching factor sinc²(Δk L/2) for SFG frequency ω3 (fundamentals at ω3/2), BBO
    (Eimerl 1987 in W — closer to the E-level data of #5 near 800 nm: measured 29.0° vs Eimerl 29.03°, Tamošauskas
    29.21°; recap-2 2026-11-18. The agent's tool gets the other data set), internal angle θ = true cut + asin(sin(tilt)/n_o)."""
    L = crystal.params.get("thickness", 1.0)
    cut = math.radians(crystal.params.get("cut_deg_true", crystal.params.get("cut_deg", 23.4)))
    tilt = math.radians(crystal.params.get("tilt_deg", 0.0))
    lam3 = 1e4 / nu3_cm1_abs                                   # µm
    lam1 = 2 * lam3
    no1 = M.n("BBO_o", lam1)
    th = cut + math.asin(math.sin(tilt) / float(M.n("BBO_o", 2 * 1e4 / np.median(nu3_cm1_abs))))
    k3 = M.n_uniaxial_e("BBO_o", "BBO_e", lam3, th) * 2 * math.pi / (lam3 * 1e-3)
    k1 = no1 * 2 * math.pi / (lam1 * 1e-3)
    dk = k3 - 2 * k1
    acc = np.sinc(dk * L / 2 / math.pi) ** 2
    return np.nan_to_num(acc, nan=0.0)          # outside the Sellmeier's validity (far wings): no conversion


def sfg_spectrum(fa, fb, src, crystal, mode="free", fiber_x_mm=0.0, fiber_radius_mm=0.1, nx=41, crossing=True,
                 extra_delay_fs=0.0, theta_override_deg=None):
    """SFG power spectrum (a.u.) at the merge crystal for arms (E, gd0, pos, dir, P) fa, fb.
    Transverse coordinate x ⟂ the bisector; local relative delay τ(x) = x·θ/c (crossing), beam centres from the
    router; intensity weight I_A(x)·I_B(x); collection: 'free' = whole beam, 'fiber' = |x − fiber_x| ≤ r."""
    EA, gA, pA, dA, PA = fa[:5]
    EB, gB, pB, dB, PB = fb[:5]
    theta = math.acos(float(np.clip(np.dot(dA, dB), -1, 1))) if crossing else 0.0
    if theta_override_deg is not None:            # validation only (compare with st3d at a given angle)
        theta = math.radians(theta_override_deg)
    bis = R.unit(dA + dB)
    perp = np.array([-bis[1], bis[0]])
    xa, xb = float(np.dot(pA, perp)), float(np.dot(pB, perp))
    w = src.beam_radius_mm
    lo, hi = min(xa, xb) - 2.5 * w, max(xa, xb) + 2.5 * w
    xs = np.linspace(lo, hi, nx)
    wt = np.exp(-2 * (xs - xa) ** 2 / w ** 2) * np.exp(-2 * (xs - xb) ** 2 / w ** 2)
    if mode == "fiber":
        wt = wt * (np.abs(xs - fiber_x_mm) <= fiber_radius_mm)
    dgd = gB - gA + extra_delay_fs                             # B arrives later by dgd (fs); stage adds extra_delay_fs
    S = np.zeros(N_T)
    nu3 = 2 * (1e7 / src.centre_nm) + NU                       # absolute SFG wavenumber (cm⁻¹)
    if wt.max() <= 0:
        return nu3, S                                          # no spatial overlap / nothing collected
    for x, wx in zip(xs, wt):
        if wx < 1e-6 * wt.max():
            continue
        tau = dgd + x * 1.0 * math.sin(theta) / (C_UM_FS * 1e-3) if theta else dgd
        sh = int(round(tau / DT))
        if abs(sh) > N_T // 2 - 10:
            continue                                            # no temporal overlap inside the window
        prod = EA * np.roll(EB, sh)
        S += wx * np.abs(np.fft.fftshift(np.fft.fft(np.fft.ifftshift(prod)))) ** 2
    S = S * bbo_acceptance(np.clip(nu3, 1, None), crystal, src)
    return nu3, S


MAX_STRETCH_FS = 35000.0          # validity: chirped arms ≤ 35 ps (E-level gate at ~10 ps; window 262 ps)
MIN_BINS = 5                       # validity: an SFG width must span ≥ 5 spectral bins (0.64 cm⁻¹)


def validity(fields, nu, S_spec):
    """W boundary for chirped SFG: returns None if valid, else the reason (-> 'cannot simulate')."""
    for f in fields:
        if len(f) > 5 and f[5] > 0.5 * N_T * DT:
            return (f"a chirped arm spans {f[5] / 1e3:.0f} ps of group delay (> half the {N_T * DT / 1e3:.0f} ps window: "
                    "it would alias; outside the validated regime)")
        I = np.abs(f[0]) ** 2
        if I.max() > 0 and fwhm(T, I) > MAX_STRETCH_FS:
            return f"a chirped arm is {fwhm(T, I) / 1e3:.0f} ps long (> {MAX_STRETCH_FS / 1e3:.0f} ps: outside the validated regime)"
    if S_spec.max() > 0:
        w = fwhm_envelope(nu, S_spec)
        if w < MIN_BINS * abs(nu[1] - nu[0]):
            return f"the SFG spectrum is narrower than the simulator's spectral resolution ({MIN_BINS} bins = {MIN_BINS * abs(nu[1] - nu[0]):.2f} cm⁻¹)"
    return None


def fwhm_envelope(x, y):
    """Full width between the OUTERMOST half-maximum crossings (bug found 2026-11-20: on a spiky / fringed SFG spectrum
    `fwhm` measured one 0.7 cm⁻¹ spike of a 60 cm⁻¹ broad spectrum, formal_flash_r3 seed 23). Equal to `fwhm` for a
    single-peaked spectrum."""
    if y.max() <= 0:
        return float("nan")
    h = 0.5 * y.max()
    idx = np.nonzero(y > h)[0]
    a, b = int(idx[0]), int(idx[-1])
    xa = x[a] if a == 0 else x[a - 1] + (h - y[a - 1]) * (x[a] - x[a - 1]) / (y[a] - y[a - 1])
    xb = x[b] if b == len(y) - 1 else x[b] + (h - y[b]) * (x[b + 1] - x[b]) / (y[b + 1] - y[b])
    return float(xb - xa)


def fwhm(x, y):
    if y.max() <= 0:
        return float("nan")
    i = int(np.argmax(y)); h = 0.5 * y[i]
    a = i
    while a > 0 and y[a] > h:
        a -= 1
    b = i
    while b < len(y) - 1 and y[b] > h:
        b += 1
    xa = x[a] + (h - y[a]) * (x[a + 1] - x[a]) / (y[a + 1] - y[a])
    xb = x[b - 1] + (h - y[b - 1]) * (x[b] - x[b - 1]) / (y[b] - y[b - 1])
    return float(xb - xa)
