"""Spectral phase of real optics, from first principles (grating equation, Sellmeier), for the layout specs.

Conventions follow ideas/chirpmix.py and main.m: Φ(Ω) multiplies the spectrum as exp(-iΦ), Ω is the offset from
the carrier in rad/fs, GDD in fs², TOD in fs³, FOD in fs⁴. Every element returns its full phase Φ(ω) as a function
so the SFG simulation can use the exact phase, not just its Taylor terms.
"""
import math

import numpy as np

C = 299.792458          # speed of light, nm/fs  (= µm/ps = mm/ns)
C_MM_FS = 2.99792458e-4  # mm/fs

# Sellmeier B, C (C in µm²). Sources: SCHOTT catalogue (SF11, N-BK7, N-SF10), Malitson 1965 (fused silica),
# Malitson 1963 (CaF2). BBO uses Eimerl 1987 (o-ray, extended Sellmeier, see n_bbo_o).
SELLMEIER = {
    "SF11":  ((1.73759695, 0.313747346, 1.89878101), (0.013188707, 0.0623068142, 155.23629)),
    "N-SF10": ((1.62153902, 0.256287842, 1.64447552), (0.0122241457, 0.0595736775, 147.468793)),
    "N-BK7": ((1.03961212, 0.231792344, 1.01046945), (0.00600069867, 0.0200179144, 103.560653)),
    "N-SF66": ((2.0245976, 0.470187196, 2.59970433), (0.0147053225, 0.0692998276, 161.817601)),
    "FS":    ((0.6961663, 0.4079426, 0.8974794), (0.0684043 ** 2, 0.1162414 ** 2, 9.896161 ** 2)),
    "CaF2":  ((0.5675888, 0.4710914, 3.8484723), (0.050263605 ** 2, 0.1003909 ** 2, 34.649040 ** 2)),
}


def n_glass(name, lam_um):
    if name == "BBO":
        return n_bbo_o(lam_um)
    if name == "air":
        return 1 + 0.05792105 / (238.0185 - lam_um ** -2) + 0.00167917 / (57.362 - lam_um ** -2)  # Ciddor 1996
    B, Cs = SELLMEIER[name]
    l2 = lam_um ** 2
    return np.sqrt(1 + sum(b * l2 / (l2 - c) for b, c in zip(B, Cs)))


def n_bbo_o(lam_um):
    return np.sqrt(2.7405 + 0.0184 / (lam_um ** 2 - 0.0179) - 0.0155 * lam_um ** 2)


def lam_um(w):
    """Angular frequency rad/fs -> wavelength µm."""
    return 2 * np.pi * C / w / 1e3


# ---- elements: each is phi(w) with w absolute angular frequency (rad/fs) ----

def glass(name, L_mm):
    return lambda w: w * n_glass(name, lam_um(w)) * L_mm / C_MM_FS


def treacy(lines_mm, alpha_deg, G_mm, passes=2):
    """Grating pair (Treacy 1969), perpendicular separation G, incidence alpha, order −1: sinθ = sinα − λ/d.
    Phase = (ω/c)·P(ω) + 2π·x₂/d per pass, where P is the geometric ray path from G1 to a fixed plane normal to the
    output beam and x₂ the hit point on G2. Checked: dΦ/dω equals P/c (group delay = path), GDD matches
    −λ³G/(2πc²d²cos³θ) per pass."""
    d = 1e6 / lines_mm   # nm
    a = math.radians(alpha_deg)
    ux, uy = math.sin(a), -math.cos(a)
    X = 4 * G_mm + 100.0

    def phi(w):
        lam = 2 * np.pi * C / w                  # nm
        st = math.sin(a) - lam / d
        ct = np.sqrt(1 - st ** 2)
        x2 = G_mm * st / ct
        P = G_mm / ct + (X - x2) * ux - G_mm * uy
        return passes * (w * P / C_MM_FS + 2 * np.pi * x2 * 1e6 / d)
    return phi


def diff_angle(lines_mm, alpha_deg, lam_nm):
    """Diffraction angle θ (deg, signed as in treacy) or None past grazing."""
    st = math.sin(math.radians(alpha_deg)) - lam_nm * lines_mm / 1e6
    return math.degrees(math.asin(st)) if abs(st) < 1 else None


def martinez(lines_mm, alpha_deg, G_eff_mm, passes=2):
    """Ideal (aberration-free) 4f stretcher with effective grating distance G_eff (lens-image picture): the phase of
    a grating pair at negative separation, i.e. −treacy(...). Real stretchers add lens/mirror aberrations."""
    t = treacy(lines_mm, alpha_deg, G_eff_mm, passes)
    return lambda w: -t(w)


def poly(gdd=0.0, tod=0.0, fod=0.0, w0=None):
    return lambda w: gdd / 2 * (w - w0) ** 2 + tod / 6 * (w - w0) ** 3 + fod / 24 * (w - w0) ** 4


def prism_slope(glass_name, lam_nm, passes=1):
    """GDD per mm of apex separation of a Brewster prism pair at minimum deviation, angular-dispersion term only:
    a dispersed beam over length l has P'' = −l·(dθ/dλ)², and dθ/dλ = 2·dn/dλ for a Brewster prism, so
    GDD = −(λ³/2πc²)·4·(dn/dλ)² per mm per pass (material insertion terms excluded)."""
    lu = lam_nm / 1e3
    h = 1e-4
    dn = (n_glass(glass_name, lu + h) - n_glass(glass_name, lu - h)) / (2 * h) / 1e3   # per nm
    lam_mm = lam_nm * 1e-6
    return -passes * lam_nm ** 3 / (2 * math.pi * C ** 2) * 4 * dn ** 2 * 1e6   # fs²/mm


def chain(*phis):
    return lambda w: sum(p(w) for p in phis)


# ---- Taylor terms ----

def taylor(phi, w0, h=0.004, order=4):
    """GD, GDD, TOD, FOD at w0 by a degree-8 fit over ±12 h (h in rad/fs); phase constant/linear terms ignored."""
    x = np.linspace(-12 * h, 12 * h, 97)
    y = phi(w0 + x)
    p = np.polynomial.polynomial.polyfit(x / h, y - y.mean(), 8)
    out = {}
    names = ["GD", "GDD", "TOD", "FOD"]
    for k in range(1, order + 1):
        out[names[k - 1]] = float(p[k] * math.factorial(k) / h ** k)
    return out


def w_of(lam_nm):
    return 2 * np.pi * C / lam_nm


def gdd_ref(lines_mm, alpha_deg, G_mm, lam_nm, passes=2):
    """Closed form check: GDD = −passes·λ³G / (2π c² d² cos³β)."""
    d = 1e6 / lines_mm
    b = math.asin(lam_nm / d - math.sin(math.radians(alpha_deg)))
    return -passes * lam_nm ** 3 * G_mm * 1e6 / (2 * math.pi * C ** 2 * d ** 2 * math.cos(b) ** 3)
