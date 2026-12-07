"""Refractive indices read directly from refractiveindex.info database YAML files (data/ri/), never hand-typed.
Each material records its source file and the reference given in that file.

refractiveindex.info formula conventions (λ in µm):
  formula 1:  n² − 1 = C0 + Σ Bi λ² / (λ² − Ci²)
  formula 2:  n² − 1 = C0 + Σ Bi λ² / (λ² − Ci)
  formula 4:  n² = C1 + C2 λ^C3 / (λ² − C4^C5) + C6 λ^C7 / (λ² − C8^C9) + C10 λ^C11 + C12 λ^C13 + …
Crystal axes: LBO x,y,z = Chen n_α, n_β, n_γ (n_x < n_y < n_z). BBO / α-BBO / sapphire: o, e.
"""
import math, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RI = os.path.join(HERE, "..", "data", "ri")
C_UM_FS = 0.299792458          # µm/fs
VD_NSF10 = 28.53                 # SCHOTT catalog Vd (from the yml SPECS)

FILES = {
    "sapphire_o": "main_Al2O3_nk_Malitson-o.yml",
    "sapphire_e": "main_Al2O3_nk_Malitson-e.yml",
    "N-SF1": "specs_schott_optical_N-SF1.yml",
    "N-SF10": "specs_schott_optical_N-SF10.yml",
    "LBO_x": "vendor_LBO-x.yml",                  # vendor standard (Crylink / United Crystals); default
    "LBO_y": "vendor_LBO-y.yml",
    "LBO_z": "vendor_LBO-z.yml",
    "LBOc_x": "main_LiB3O5_nk_Chen-alpha.yml",    # Chen 1989 / Hanson & Dick 1991 (fails the paper checks)
    "LBOc_y": "main_LiB3O5_nk_Chen-beta.yml",
    "LBOc_z": "main_LiB3O5_nk_Chen-gamma.yml",
    "BiBO_x": "main_BiB3O6_nk_Umemura-alpha.yml",   # Umemura, Miyata, Kato 2007; x,y,z = α,β,γ (n_x<n_y<n_z)
    "BiBO_y": "main_BiB3O6_nk_Umemura-beta.yml",
    "BiBO_z": "main_BiB3O6_nk_Umemura-gamma.yml",
    "BBO_o": "main_BaB2O4_nk_Eimerl-o.yml",
    "BBOt_o": "main_BaB2O4_nk_Tamosauskas-o.yml",   # Tamošauskas et al. 2018, 0.188-5.2 µm
    "BBOt_e": "main_BaB2O4_nk_Tamosauskas-e.yml",
    "BBO_e": "main_BaB2O4_nk_Eimerl-e.yml",
    "aBBO_o": "vendor_alpha-BBO-o.yml",
    "aBBO_e": "vendor_alpha-BBO-e.yml",
}


def _load(fname):
    txt = open(os.path.join(RI, fname)).read()
    m = re.search(r"type:\s*formula\s*(\d+)\s*\n\s*wavelength_range:\s*([\d.]+)\s+([\d.]+)\s*\n\s*coefficients:\s*([^\n]+)", txt)
    ftype, lo, hi, coef = int(m.group(1)), float(m.group(2)), float(m.group(3)), [float(c) for c in m.group(4).split()]
    ref = re.search(r"REFERENCES:\s*\|\s*\n(.*?)\n[A-Z]+:", txt, re.S)
    return dict(ftype=ftype, range=(lo, hi), coef=coef, ref=re.sub(r"<[^>]+>", "", ref.group(1)).strip() if ref else "")


_CACHE = {}


def info(name):
    if name not in _CACHE:
        _CACHE[name] = _load(FILES[name])
    return _CACHE[name]


def n(name, lam_um):
    d = info(name)
    lam = np.asarray(lam_um, dtype=float)
    l2 = lam ** 2
    c = d["coef"]
    if d["ftype"] == 4:
        c = c + [0.0] * (17 - len(c))
        s = c[0] + c[1] * lam ** c[2] / (l2 - c[3] ** c[4]) + c[5] * lam ** c[6] / (l2 - c[7] ** c[8])
        for A, p in zip(c[9::2], c[10::2]):
            s = s + A * lam ** p
        return np.sqrt(s)
    s = c[0] + 0 * l2
    for B, Ci in zip(c[1::2], c[2::2]):
        s = s + B * l2 / (l2 - (Ci ** 2 if d["ftype"] == 1 else Ci))
    return np.sqrt(1 + s)


def n_xy_plane(axis_x, axis_y, lam_um, phi):
    """Index of the wave polarized in the XY plane, k in the XY plane at angle phi from X (polarization ⟂ k)."""
    nx, ny = n(axis_x, lam_um), n(axis_y, lam_um)
    return 1 / np.sqrt(np.sin(phi) ** 2 / nx ** 2 + np.cos(phi) ** 2 / ny ** 2)


def n_uniaxial_e(o, e, lam_um, theta):
    no, ne = n(o, lam_um), n(e, lam_um)
    return 1 / np.sqrt(np.cos(theta) ** 2 / no ** 2 + np.sin(theta) ** 2 / ne ** 2)


def in_range(name, lam_um):
    lo, hi = info(name)["range"]
    return lo <= lam_um <= hi


def k_per_mm(name, w):
    """w: angular frequency (rad/fs) -> k (rad/mm)."""
    lam = 2 * math.pi * C_UM_FS / w
    return n(name, lam) * w / C_UM_FS * 1e3


def dispersion(name, lam_um, L_mm=1.0, h=1e-4):
    """Group delay (fs), GDD (fs²), TOD (fs³) for L_mm of material at lam_um, by finite differences of k(ω)."""
    w0 = 2 * math.pi * C_UM_FS / lam_um
    k = lambda w: k_per_mm(name, w) * L_mm
    k1 = (k(w0 + h) - k(w0 - h)) / (2 * h)
    k2 = (k(w0 + h) - 2 * k(w0) + k(w0 - h)) / h ** 2
    k3 = (k(w0 + 2 * h) - 2 * k(w0 + h) + 2 * k(w0 - h) - k(w0 - 2 * h)) / (2 * h ** 3)
    return dict(gd_fs=k1, gdd_fs2=k2, tod_fs3=k3)


def selfcheck():
    """Known-value checks with stated sources. Returns list of (name, computed, expected, tol, ok)."""
    out = []
    # N-SF1: SCHOTT catalog nd = 1.71736, Vd = 29.62 (values listed in the same refractiveindex.info entry, SPECS)
    nd = float(n("N-SF1", 0.5875618)); nF = float(n("N-SF1", 0.4861327)); nC = float(n("N-SF1", 0.6562725))
    out.append(("N-SF1 nd", nd, 1.71736, 2e-5))
    out.append(("N-SF1 Vd", (nd - 1) / (nF - nC), 29.62, 0.02))
    # N-SF10: SCHOTT catalog values listed in the same refractiveindex.info entry (SPECS)
    nd = float(n("N-SF10", 0.5875618)); nF = float(n("N-SF10", 0.4861327)); nC = float(n("N-SF10", 0.6562725))
    out.append(("N-SF10 nd", nd, 1.72828, 2e-5))
    out.append(("N-SF10 Vd", (nd - 1) / (nF - nC), VD_NSF10, 0.02))
    # sapphire: arXiv 2605.02749 Fig. 2 table lists n = 1.76 (sapphire) and 1.70 (N-SF1 PBS) for the NIR seed
    out.append(("sapphire_o n(0.8µm)", float(n("sapphire_o", 0.8)), 1.76, 0.005))
    out.append(("N-SF1 n(0.8µm)", float(n("N-SF1", 0.8)), 1.70, 0.005))
    # β-BBO: refractiveindex.info Eimerl entry must equal the coefficients hard-coded in vendor st3d/bbo.py
    for lam in (0.4, 0.8):
        out.append((f"BBO_o yml vs vendor @{lam}", float(n("BBO_o", lam)),
                    float(np.sqrt(2.7405 + 0.0184 / (lam ** 2 - 0.0179) - 0.0155 * lam ** 2)), 1e-12))
        out.append((f"BBO_e yml vs vendor @{lam}", float(n("BBO_e", lam)),
                    float(np.sqrt(2.3730 + 0.0128 / (lam ** 2 - 0.0156) - 0.0044 * lam ** 2)), 1e-12))
    # α-BBO: Newlight index table (same page as the coefficients; checks the transcription)
    for lam, no, ne in ((1.55, 1.6499, 1.5298), (1.064, 1.6579, 1.5380), (0.8, 1.6639, 1.5432), (0.5320, 1.6776, 1.5534),
                        (0.4, 1.6963, 1.5667), (0.266, 1.7617, 1.6114)):
        out.append((f"aBBO_o @{lam}", float(n("aBBO_o", lam)), no, 2e-4))
        out.append((f"aBBO_e @{lam}", float(n("aBBO_e", lam)), ne, 2e-4))
    # LBO: arXiv 2605.18527 (24 °C): type-I o+o->e SHG 1030->515 in the XY plane cut at φ = 13.5°, walk-off 8.22 mrad
    # vendor pages: type-I SHG 1064 at room temperature φ = 11.4° (United Crystals) / 11.6° (Crylink)
    # arXiv 2607.03092: pump(515, XY-polarized) − signal(783, z) group delay difference 400 fs over 12 mm
    for S in ("LBO", "LBOc"):
        phi = lbo_shg_phi(1.03, S)
        out.append((f"[{S}] SHG 1030 φ_pm (deg) [2605.18527]", math.degrees(phi), 13.5, 0.6))
        out.append((f"[{S}] SHG 1030 walk-off (mrad) [2605.18527]", lbo_walkoff(0.515, phi, S) * 1e3, 8.22, 0.5))
        out.append((f"[{S}] SHG 1064 φ_pm (deg) [vendor 11.4-11.6]", math.degrees(lbo_shg_phi(1.064, S)), 11.5, 0.3))
        phi = lbo_opa_phi(0.515, 0.783, S)
        out.append((f"[{S}] OPA 515->783 GD(p)−GD(s), 12 mm (fs) [2607.03092]",
                    lbo_gd_xy(0.515, phi, 12, S=S) - gd(S + "_z", 0.783, 12), 400, 40))
    return [(a, b, c, t, abs(b - c) <= t) for a, b, c, t in out]


def gd(name, lam, L_mm):
    return dispersion(name, lam, L_mm)["gd_fs"]


def lbo_gd_xy(lam, phi, L_mm, h=1e-4, S="LBO"):
    """Group delay (fs) of the XY-plane-polarized wave at fixed φ (k along the cut)."""
    w0 = 2 * math.pi * C_UM_FS / lam
    k = lambda w: float(n_xy_plane(S + "_x", S + "_y", 2 * math.pi * C_UM_FS / w, phi)) * w / C_UM_FS * 1e3 * L_mm
    return (k(w0 + h) - k(w0 - h)) / (2 * h)


def _bisect(f, lo, hi, it=80):
    flo = f(lo)
    for _ in range(it):
        m = 0.5 * (lo + hi)
        fm = f(m)
        lo, hi, flo = (m, hi, fm) if (fm > 0) == (flo > 0) else (lo, m, flo)
    return 0.5 * (lo + hi)


def lbo_shg_phi(lam_f, S="LBO"):
    """Type-I SHG in LBO XY plane (θ = 90°): z-polarized fundamental, XY-polarized SH: n_xy(λ/2, φ) = n_z(λ)."""
    return _bisect(lambda p: float(n_xy_plane(S + "_x", S + "_y", lam_f / 2, p)) - float(n(S + "_z", lam_f)), 0.0, math.pi / 2)


def lbo_opa_phi(lam_p, lam_s, S="LBO"):
    """Type-I OPA in LBO XY plane: XY-polarized pump -> z-polarized signal + idler, collinear."""
    lam_i = 1 / (1 / lam_p - 1 / lam_s)
    t = float(n(S + "_z", lam_s)) / lam_s + float(n(S + "_z", lam_i)) / lam_i
    return _bisect(lambda p: float(n_xy_plane(S + "_x", S + "_y", lam_p, p)) / lam_p - t, 0.0, math.pi / 2)


def lbo_walkoff(lam, phi, S="LBO"):
    """Poynting-vector walk-off of the XY-polarized wave: tanρ = (n²/2)(1/n_x² − 1/n_y²) sin2φ (magnitude)."""
    nx, ny = float(n(S + "_x", lam)), float(n(S + "_y", lam))
    nn = float(n_xy_plane(S + "_x", S + "_y", lam, phi))
    return abs(math.atan(nn ** 2 / 2 * (1 / nx ** 2 - 1 / ny ** 2) * math.sin(2 * phi)))


if __name__ == "__main__":
    for k in FILES:
        d = info(k); print(f"{k}: formula {d['ftype']}, {d['range']} µm\n   ref: {d['ref'][:140]}")
    bad = 0
    for r in selfcheck():
        xfail = r[0].startswith("[LBOc]")          # Chen 1989 LBO kept only as a documented contrast: expected to fail
        tag = ("XFAIL" if not r[4] else "XPASS") if xfail else ("OK " if r[4] else "BAD")
        bad += (not r[4]) and not xfail
        print(f"{tag} {r[0]}: {r[1]:.5f} (expected {r[2]} ± {r[3]})")
    print(f"\n{'all checks pass' if bad == 0 else f'{bad} FAILED'} (XFAIL = Chen LBO, documented contrast)")
