"""Physics core and quantitative E-level verification for T12: Wavefront Sensing & Adaptive Optics.

References:
  - Noll, R. J. (1976), "Zernike polynomials and atmospheric turbulence", J. Opt. Soc. Am. 66(3), 207-211.
  - Goodman, J. W. (2005), Introduction to Fourier Optics, 3rd ed., Ch. 6 (OTF/PSF, Strehl ratio).
  - Born, M. & Wolf, E. (1999), Principles of Optics, 7th ed., Ch. 9 (Marechal approximation S ~ exp(-sigma^2)).
  - Booth, M. J. (2006), "Wave front sensor-less adaptive optics: a model-based approach using sphere packings",
    Opt. Express 14(4), 1339-1352.
"""
import json, math, os
import numpy as np

# 8 aberration modes: Noll indices j = 4..11 (excluding piston Z1 and tip/tilt Z2, Z3)
MODE_INDICES = (4, 5, 6, 7, 8, 9, 10, 11)
MODE_NAMES = (
    "Z4_defocus",
    "Z5_astig_oblique",
    "Z6_astig_vertical",
    "Z7_coma_vertical",
    "Z8_coma_horizontal",
    "Z9_trefoil_vertical",
    "Z10_trefoil_oblique",
    "Z11_spherical",
)
N_MODES = len(MODE_INDICES)


def zernike_eval(x, y):
    """Evaluate orthonormal Noll Z4..Z11 on Cartesian arrays (x, y) inside the unit disk.
    Returns array of shape (8, *x.shape).
    """
    r2 = x * x + y * y
    z4 = math.sqrt(3.0) * (2.0 * r2 - 1.0)
    z5 = 2.0 * math.sqrt(6.0) * x * y
    z6 = math.sqrt(6.0) * (x * x - y * y)
    z7 = math.sqrt(8.0) * (3.0 * r2 - 2.0) * y
    z8 = math.sqrt(8.0) * (3.0 * r2 - 2.0) * x
    z9 = math.sqrt(8.0) * (3.0 * x * x * y - y * y * y)
    z10 = math.sqrt(8.0) * (x * x * x - 3.0 * x * y * y)
    z11 = math.sqrt(5.0) * (6.0 * r2 * r2 - 6.0 * r2 + 1.0)
    return np.stack([z4, z5, z6, z7, z8, z9, z10, z11], axis=0)


def zernike_grad(x, y):
    """Analytic Cartesian partial derivatives (dZ/dx, dZ/dy) of Noll Z4..Z11.
    Returns (dz_dx, dz_dy), each of shape (8, *x.shape).
    """
    r2 = x * x + y * y
    dz4_x = 4.0 * math.sqrt(3.0) * x
    dz4_y = 4.0 * math.sqrt(3.0) * y

    dz5_x = 2.0 * math.sqrt(6.0) * y
    dz5_y = 2.0 * math.sqrt(6.0) * x

    dz6_x = 2.0 * math.sqrt(6.0) * x
    dz6_y = -2.0 * math.sqrt(6.0) * y

    s8 = math.sqrt(8.0)
    dz7_x = 6.0 * s8 * x * y
    dz7_y = s8 * (3.0 * x * x + 9.0 * y * y - 2.0)

    dz8_x = s8 * (9.0 * x * x + 3.0 * y * y - 2.0)
    dz8_y = 6.0 * s8 * x * y

    dz9_x = 6.0 * s8 * x * y
    dz9_y = 3.0 * s8 * (x * x - y * y)

    dz10_x = 3.0 * s8 * (x * x - y * y)
    dz10_y = -6.0 * s8 * x * y

    c11 = 12.0 * math.sqrt(5.0) * (2.0 * r2 - 1.0)
    dz11_x = c11 * x
    dz11_y = c11 * y

    return (
        np.stack([dz4_x, dz5_x, dz6_x, dz7_x, dz8_x, dz9_x, dz10_x, dz11_x], axis=0),
        np.stack([dz4_y, dz5_y, dz6_y, dz7_y, dz8_y, dz9_y, dz10_y, dz11_y], axis=0),
    )


def zernike_rotation_matrix(angle_deg):
    """Exact 8x8 modal rotation matrix R(phi) such that rotating the wavefront by +phi CCW
    (i.e. evaluating W(r, theta - phi)) transforms Zernike coefficient vector c -> R(phi) @ c.

    For azimuthal order m >= 1 with (sin(m*theta), cos(m*theta)) ordering:
      sin(m(theta - phi)) =  cos(m*phi) sin(m*theta) - sin(m*phi) cos(m*theta)
      cos(m(theta - phi)) =  sin(m*phi) sin(m*theta) + cos(m*phi) cos(m*theta)
    So on [c_sin, c_cos]^T:
      c_sin' =  cos(m*phi) c_sin + sin(m*phi) c_cos
      c_cos' = -sin(m*phi) c_sin + cos(m*phi) c_cos
    """
    phi = math.radians(angle_deg)
    R = np.eye(N_MODES, dtype=float)
    # Pairs: (Z5, Z6) m=2; (Z7, Z8) m=1; (Z9, Z10) m=3
    for idx_sin, idx_cos, m in [(1, 2, 2), (3, 4, 1), (5, 6, 3)]:
        c = math.cos(m * phi)
        s = math.sin(m * phi)
        R[idx_sin, idx_sin] = c
        R[idx_sin, idx_cos] = s
        R[idx_cos, idx_sin] = -s
        R[idx_cos, idx_cos] = c
    return R


class PupilOptics:
    """Precomputed 2D circular pupil FFT engine + Shack-Hartmann lenslet slope matrix."""

    def __init__(self, n_pupil=64, n_fft=256, n_lens_grid=10):
        self.n_pupil = n_pupil
        self.n_fft = n_fft
        # Cell-centered grid spanning [-1, 1] across n_pupil pixels
        lin = (np.arange(n_pupil) + 0.5) / n_pupil * 2.0 - 1.0
        X, Y = np.meshgrid(lin, lin)
        self.X = X
        self.Y = Y
        self.mask = (X * X + Y * Y) <= 1.0
        self.pupil = self.mask.astype(np.float64)
        self.Z_pupil = zernike_eval(X, Y) * self.pupil[None, :, :]

        # Diffraction-limited reference PSF
        self.psf0 = self._psf_from_phase(np.zeros((n_pupil, n_pupil), dtype=np.float64))
        self.psf0_peak = float(np.max(self.psf0))
        self.psf0_norm = self.psf0 / self.psf0_peak

        # Shack-Hartmann subaperture array (circularly masked n_lens_grid x n_lens_grid)
        pitch = 2.0 / n_lens_grid
        centers = []
        gx_rows, gy_rows = [], []
        # 4x4 Gauss-like subgrid inside each square lenslet intersected with unit disk
        sub_off = (np.arange(4) + 0.5) / 4.0 * pitch - 0.5 * pitch
        OX, OY = np.meshgrid(sub_off, sub_off)
        for iy in range(n_lens_grid):
            cy = -1.0 + (iy + 0.5) * pitch
            for ix in range(n_lens_grid):
                cx = -1.0 + (ix + 0.5) * pitch
                if cx * cx + cy * cy > 0.88 * 0.88:
                    continue
                sx = cx + OX.ravel()
                sy = cy + OY.ravel()
                inside = (sx * sx + sy * sy) <= 1.0
                if np.sum(inside) < 8:
                    continue
                dzx, dzy = zernike_grad(sx[inside], sy[inside])
                centers.append((float(cx), float(cy)))
                gx_rows.append(np.mean(dzx, axis=1))
                gy_rows.append(np.mean(dzy, axis=1))
        self.lenslet_centers = np.array(centers, dtype=float)
        self.G_x = np.array(gx_rows, dtype=float)  # (N_lens, 8)
        self.G_y = np.array(gy_rows, dtype=float)  # (N_lens, 8)
        self.G = np.vstack([self.G_x, self.G_y])   # (2*N_lens, 8)
        self.G_pinv = np.linalg.pinv(self.G)       # (8, 2*N_lens)

    def _psf_from_phase(self, phase):
        U = np.zeros((self.n_fft, self.n_fft), dtype=np.complex128)
        U[:self.n_pupil, :self.n_pupil] = self.pupil * np.exp(1j * phase)
        F = np.fft.fftshift(np.fft.fft2(U))
        return (F.real * F.real + F.imag * F.imag)

    def psf(self, coeffs):
        """Return (psf_normalized, strehl, peak_xy_airy) for modal phase vector coeffs (len 8, rad)."""
        c = np.asarray(coeffs, dtype=float)
        phase = np.tensordot(c, self.Z_pupil, axes=(0, 0))
        I = self._psf_from_phase(phase)
        peak = float(np.max(I))
        strehl = peak / self.psf0_peak
        iy, ix = np.unravel_index(int(np.argmax(I)), I.shape)
        # 1 Airy unit (lambda*f/D) = n_fft / n_pupil pixels
        px_per_ld = self.n_fft / self.n_pupil
        cx = (ix - self.n_fft // 2) / px_per_ld
        cy = (iy - self.n_fft // 2) / px_per_ld
        return I / self.psf0_peak, float(strehl), (float(cx), float(cy))

    def psf_moments(self, psf_norm):
        """Compute encircled energy within 1.22 lambda/D (Airy core) and second-moment spot radius (in lambda/D)."""
        n = self.n_fft
        px_per_ld = n / self.n_pupil
        iy0, ix0 = np.unravel_index(int(np.argmax(psf_norm)), psf_norm.shape)
        # Window +/- 6 lambda/D around peak
        hw = int(round(6.0 * px_per_ld))
        y0, y1 = max(0, iy0 - hw), min(n, iy0 + hw + 1)
        x0, x1 = max(0, ix0 - hw), min(n, ix0 + hw + 1)
        patch = psf_norm[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = (xx - ix0) / px_per_ld
        dy = (yy - iy0) / px_per_ld
        r = np.hypot(dx, dy)
        tot = float(np.sum(psf_norm))
        ee_airy = float(np.sum(patch[r <= 1.21967]) / tot)
        wsum = float(np.sum(patch))
        rx = float(np.sqrt(np.sum(patch * dx * dx) / wsum))
        ry = float(np.sqrt(np.sum(patch * dy * dy) / wsum))
        return dict(ee_airy=ee_airy, rms_x_ld=rx, rms_y_ld=ry)

    def wfs_slopes(self, coeffs):
        """Return noiseless SH-WFS subaperture slope vector (sx, sy) of length 2*N_lens."""
        return self.G @ np.asarray(coeffs, dtype=float)

    def reconstruct_zernikes(self, slopes):
        """Least-squares modal reconstruction from SH-WFS slopes."""
        return self.G_pinv @ np.asarray(slopes, dtype=float)


_ENGINE = None


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = PupilOptics()
    return _ENGINE


def run_verification():
    eng = get_engine()
    checks = []

    # 1. Noll Zernike orthonormality via exact Gauss-Legendre radial quadrature (u = r^2 in [0, 1])
    gl_x, gl_w = np.polynomial.legendre.leggauss(16)
    u_pts = 0.5 * (gl_x + 1.0)
    u_w = 0.5 * gl_w  # integral_0^1 f(r^2) d(r^2) = 2 * integral_0^1 f(r) r dr
    r = np.sqrt(u_pts)
    nt = 64
    th = (np.arange(nt) + 0.5) / nt * 2.0 * math.pi
    RR, TT = np.meshgrid(r, th, indexing="ij")
    XX, YY = RR * np.cos(TT), RR * np.sin(TT)
    Z = zernike_eval(XX, YY)  # (8, 16, nt)
    w = u_w[:, None] * (1.0 / nt)  # (1/pi) * r dr dtheta = (1/(2*pi)) d(r^2) dtheta
    gram = np.einsum("ijk,ljk,jk->il", Z, Z, w)
    ortho_err = float(np.max(np.abs(gram - np.eye(N_MODES))))
    checks.append(dict(name="noll_orthonormality", ok=ortho_err < 1e-13, max_err=ortho_err))

    # 2. Analytic Zernike gradients vs central finite differences
    rng = np.random.default_rng(42)
    pts_r = rng.uniform(0.05, 0.95, 50)
    pts_t = rng.uniform(0.0, 2.0 * math.pi, 50)
    px, py = pts_r * np.cos(pts_t), pts_r * np.sin(pts_t)
    h = 1e-6
    dzx_a, dzy_a = zernike_grad(px, py)
    dzx_fd = (zernike_eval(px + h, py) - zernike_eval(px - h, py)) / (2.0 * h)
    dzy_fd = (zernike_eval(px, py + h) - zernike_eval(px, py - h)) / (2.0 * h)
    grad_err = float(max(np.max(np.abs(dzx_a - dzx_fd)), np.max(np.abs(dzy_a - dzy_fd))))
    checks.append(dict(name="analytic_gradients_vs_fd", ok=grad_err < 1e-8, max_err=grad_err))

    # 3. Exact Zernike rotational equivariance: W_rot(x, y) = W(x cos phi + y sin phi, -x sin phi + y cos phi)
    phi_deg = 27.3
    phi = math.radians(phi_deg)
    c0 = np.array([0.4, -0.5, 0.7, 0.3, -0.6, 0.25, -0.45, 0.35])
    R = zernike_rotation_matrix(phi_deg)
    c_rot = R @ c0
    xr = px * math.cos(phi) + py * math.sin(phi)
    yr = -px * math.sin(phi) + py * math.cos(phi)
    w_direct = np.tensordot(c0, zernike_eval(xr, yr), axes=(0, 0))
    w_modal = np.tensordot(c_rot, zernike_eval(px, py), axes=(0, 0))
    rot_err = float(np.max(np.abs(w_direct - w_modal)))
    checks.append(dict(name="zernike_rotation_equivariance", ok=rot_err < 1e-12, max_err=rot_err))

    # 4. Diffraction-limited Airy PSF first dark ring & encircled energy (~0.8378 for J1 first zero 1.21967)
    psf0, s0, _ = eng.psf(np.zeros(N_MODES))
    mom0 = eng.psf_moments(psf0)
    # 1D slice through center
    mid = eng.n_fft // 2
    profile = psf0[mid, mid:mid + 20]
    px_per_ld = eng.n_fft / eng.n_pupil
    # Find first minimum near 1.22 * px_per_ld (search [0.5, 1.75] lambda/D)
    r_grid = np.arange(len(profile)) / px_per_ld
    i_min = int(np.argmin(profile[2:8])) + 2
    airy_err = abs(r_grid[i_min] - 1.21967)
    ee_err = abs(mom0["ee_airy"] - 0.8378)
    checks.append(dict(
        name="airy_disk_diffraction_limit",
        ok=(abs(s0 - 1.0) < 1e-12 and airy_err < 0.15 and ee_err < 0.02),
        strehl0=s0, first_min_ld=float(r_grid[i_min]), ee_airy=round(mom0["ee_airy"], 4),
    ))

    # 5. Marechal approximation S ~ exp(-sigma_phi^2) for small aberrations (sigma = 0.20 rad)
    c_small = rng.normal(0.0, 1.0, N_MODES)
    c_small = c_small / np.linalg.norm(c_small) * 0.20
    _, s_small, _ = eng.psf(c_small)
    s_marechal = math.exp(-0.20 ** 2)
    mar_err = abs(s_small - s_marechal)
    checks.append(dict(
        name="marechal_small_aberration",
        ok=mar_err < 0.005,
        strehl_fft=round(s_small, 5), strehl_marechal=round(s_marechal, 5), abs_err=round(mar_err, 5),
    ))

    # 6. Exact modal invertibility of Shack-Hartmann lenslet slope matrix
    cond_G = float(np.linalg.cond(eng.G))
    c_rec = eng.reconstruct_zernikes(eng.wfs_slopes(c0))
    rec_err = float(np.linalg.norm(c_rec - c0))
    checks.append(dict(
        name="sh_wfs_slope_reconstruction",
        ok=(rec_err < 1e-12 and cond_G < 5.0 and len(eng.lenslet_centers) >= 40),
        n_lenslets=int(len(eng.lenslet_centers)), cond_G=round(cond_G, 3), rec_err=rec_err,
    ))

    # 7. Parseval energy conservation: sum(PSF) is invariant to arbitrary phase aberration
    psf_ab, s_ab, _ = eng.psf(c0 * 1.5)
    parseval_rel = abs(float(np.sum(psf_ab)) - float(np.sum(psf0))) / float(np.sum(psf0))
    checks.append(dict(
        name="parseval_energy_conservation",
        ok=(parseval_rel < 1e-12 and s_ab < 0.40),
        rel_err=parseval_rel, strehl_aberrated=round(s_ab, 4),
    ))

    for c in checks:
        c["ok"] = bool(c["ok"])
    passed = sum(1 for c in checks if c["ok"])
    out = dict(passed=passed, total=len(checks), all_ok=(passed == len(checks)), checks=checks)
    out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_t12.json")
    json.dump(out, open(out_p, "w"), indent=2)
    for c in checks:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: { {k: v for k, v in c.items() if k not in ('name', 'ok')} }")
    print(f"T12 physics verification: {passed}/{len(checks)}")
    return out


if __name__ == "__main__":
    res = run_verification()
    raise SystemExit(0 if res["all_ok"] else 1)
