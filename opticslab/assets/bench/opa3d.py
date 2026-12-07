"""(2+1)D three-wave OPA with diffraction, dispersion, k-dependent index of an anisotropic wave, and depletion.

Same equations and conventions as bench/opa1d.py, on the vendor st3d (x, y, Ω) grid (field.Grid: x, y in mm,
Ω offset in rad/fs, to_k / to_x / to_t / to_w), in torch complex128 (GPU).
  linear step  : each field × exp(−i (k_z,j(kx, ky, ω) − k_j0 − Ω·v_ref⁻¹) dz),  k_z = sqrt(k_j² − kx² − ky²)
                 an anisotropic wave passes `ndir`: n(λ, ky/k) — the index as a function of the in-crystal tilt
                 in the critical plane (y), so walk-off and angular acceptance come out of k_z(k_y).
  nonlinear    : RK4 on dA_s = −iκ_s A_p A_i* e^{−iΔkz}, dA_i = −iκ_i A_p A_s* e^{−iΔkz}, dA_p = −iκ_p A_s A_i e^{iΔkz}
Also: free-space (vacuum) propagation, a spectral-phase plate, idler dump, power loss.
"""
import math, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "vendor", "physics", "st3d")]
from field import Grid  # noqa: E402  (vendor)

C = 2.99792458e-4        # mm/fs
C_SI = 2.99792458e8
EPS0 = 8.8541878128e-12
CT = torch.complex128


def lam_um(w):
    return 2 * math.pi * C / w * 1e3


class Wave:
    def __init__(self, w0, n_fn=None, ndir=None):
        """n_fn(λ_µm) for an isotropic wave, or ndir(λ_µm, tilt_rad) for the anisotropic one."""
        self.w0, self.n_fn, self.ndir = w0, n_fn, ndir

    def n(self, lam, tilt=0.0):
        return self.ndir(lam, tilt) if self.ndir else self.n_fn(lam)


class OPA3D:
    def __init__(self, g: Grid, waves: dict, d_eff_pm, dk=None, vinv=None):
        """waves: {'p','s','i'} -> Wave. vinv: frame (fs/mm); default the signal group delay per mm."""
        self.g, self.wv = g, waves
        dev = g.dev
        self.n0 = {j: float(waves[j].n(lam_um(waves[j].w0))) for j in "psi"}
        k0 = {j: self.n0[j] * waves[j].w0 / C for j in "psi"}
        self.k0 = k0
        self.dk = (k0["p"] - k0["s"] - k0["i"]) if dk is None else dk
        h = 1e-4
        ks = lambda w: float(waves["s"].n(lam_um(w))) * w / C
        self.vinv = (ks(waves["s"].w0 + h) - ks(waves["s"].w0 - h)) / (2 * h) if vinv is None else vinv
        d = d_eff_pm * 1e-12
        self.kappa = {j: waves[j].w0 * 1e15 * d / (self.n0[j] * C_SI) * 1e-3 for j in "psi"}
        KX, KY, OM = [a.cpu().numpy() for a in (g.KX, g.KY, g.OM)]
        self.D = {}
        for j in "psi":
            w = waves[j].w0 + OM
            ok = w > 0.05
            with np.errstate(invalid="ignore", divide="ignore"):
                lam = lam_um(np.where(ok, w, 1.0))
                kmag0 = np.where(ok, waves[j].n(lam) * w / C, 1.0)           # isotropic estimate for the tilt
                tilt = np.arcsin(np.clip(KY / kmag0, -1, 1)) if waves[j].ndir else 0.0
                k = waves[j].n(lam, tilt) * w / C if waves[j].ndir else waves[j].n(lam) * w / C
                kz = np.sqrt(np.maximum(k ** 2 - KX ** 2 - KY ** 2, 0.0))
            ok = ok & np.isfinite(kz)
            self.D[j] = torch.tensor(np.where(ok, kz - k0[j] - OM * self.vinv, 0.0), device=dev)
            self.D[j + "ok"] = torch.tensor(ok.astype(float), device=dev)
        # vacuum operator (frame moving at c): kz − k − Ω/c
        self.Dvac = {}
        for j in "psi":
            w = waves[j].w0 + OM
            k = w / C
            kz = np.sqrt(np.maximum(k ** 2 - KX ** 2 - KY ** 2, 0.0))
            self.Dvac[j] = torch.tensor(kz - waves[j].w0 / C - OM / C, device=dev)

    # --- steps -------------------------------------------------------------------------------------------------
    def _lin(self, f, op, dz, mask=None):
        """f is (x, y, t); go to (kx, ky, Ω), multiply by exp(−i·op·dz) (and a validity mask), come back."""
        g = self.g
        F = g.to_k(g.to_w(f)) * torch.exp(-1j * op * dz).to(CT)
        if mask is not None:
            F = F * mask
        return g.to_t(g.to_x(F))

    def rhs(self, z, s, i, p):
        e = complex(math.cos(-self.dk * z), math.sin(-self.dk * z))
        ks, ki, kp = self.kappa["s"], self.kappa["i"], self.kappa["p"]
        return (-1j * ks * e * p * i.conj(), -1j * ki * e * p * s.conj(), -1j * kp * e.conjugate() * s * i)

    def nl(self, z, dz, s, i, p):
        k1 = self.rhs(z, s, i, p)
        k2 = self.rhs(z + dz / 2, s + dz / 2 * k1[0], i + dz / 2 * k1[1], p + dz / 2 * k1[2])
        k3 = self.rhs(z + dz / 2, s + dz / 2 * k2[0], i + dz / 2 * k2[1], p + dz / 2 * k2[2])
        k4 = self.rhs(z + dz, s + dz * k3[0], i + dz * k3[1], p + dz * k3[2])
        return tuple(a + dz / 6 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip((s, i, p), k1, k2, k3, k4))

    def crystal(self, s, i, p, L, nz, linear=True, z0=0.0):
        dz = L / nz
        z = z0
        for _ in range(nz):
            if linear:
                s, i, p = (self._lin(f, self.D[j], dz / 2, self.D[j + "ok"]) for f, j in ((s, "s"), (i, "i"), (p, "p")))
            s, i, p = self.nl(z, dz, s, i, p)
            if linear:
                s, i, p = (self._lin(f, self.D[j], dz / 2, self.D[j + "ok"]) for f, j in ((s, "s"), (i, "i"), (p, "p")))
            z += dz
        return s, i, p

    def vacuum(self, s, i, p, d):
        return tuple(self._lin(f, self.Dvac[j], d) for f, j in ((s, "s"), (i, "i"), (p, "p")))

    def plate(self, f, j, k_fn, L, vinv_ref):
        """Spectral phase of a plate (no diffraction): exp(−i (k(ω) − k(ω0) − Ω vinv_ref) L) on wave j."""
        g = self.g
        w = self.wv[j].w0 + g.W.cpu().numpy()
        ph = (k_fn(w) - k_fn(np.array([self.wv[j].w0]))[0] - (w - self.wv[j].w0) * vinv_ref) * L
        P = torch.tensor(ph, device=g.dev)[None, None, :]
        return g.to_t(g.to_w(f) * torch.exp(-1j * P).to(CT))

    # --- diagnostics -------------------------------------------------------------------------------------------
    def energy_J(self, f, j):
        """∫ I dt dA (J): I = ½ n ε0 c |A|²; dA in mm², dt in fs."""
        g = self.g
        s = float((f.abs() ** 2).sum()) * g.dx * g.dy * 1e-6 * g.dt * 1e-15
        return 0.5 * self.n0[j] * EPS0 * C_SI * s

    def photons(self, s, i, p):
        return {j: self.energy_J(f, j) / self.wv[j].w0 for j, f in (("s", s), ("i", i), ("p", p))}


def amp_from_I(I_Wm2, n):
    return math.sqrt(2 * I_Wm2 / (n * EPS0 * C_SI))
