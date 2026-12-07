"""1D (time) three-wave OPA / DFG / SFG with pump depletion, by split-step.

Fields: complex envelopes A_j(t) [V/m] around carriers ω_p = ω_s + ω_i, in a frame moving at v_ref.
  dA_s/dz = −i κ_s A_p A_i*  e^{−iΔk z},  dA_i/dz = −i κ_i A_p A_s* e^{−iΔk z},  dA_p/dz = −i κ_p A_s A_i e^{+iΔk z}
  κ_j = ω_j d_eff / (n_j c).   Δk = k_p − k_s − k_i at the carriers (projected on z for noncollinear use).
Linear step (exact, spectral): each field gets exp(−i (k_j(ω) − k_j(ω_j) − (ω−ω_j)/v_ref) dz).
Nonlinear step: RK4 on the pointwise (in t) ODE, Strang-split around it.
Photon flux N_j = n_j |A_j|² / ω_j (carrier values): Manley–Rowe  N_s − N_i and N_s + N_p are invariants.

Units: t fs, z mm, ω rad/fs, intensity W/m² (helpers take GW/cm²), d_eff pm/V.
Accuracy: the RK4 step resolves the e^{iΔk z} rotation only if Δk·dz ≪ 1 (choose nz ≳ 10·Δk·L); with a large
mismatch and coarse steps Manley–Rowe drifts (seen at Δk·dz ~ 1–2: 3e-4).
Indices are passed in as callables n_j(λ_µm), so any Sellmeier source can be used (bench/materials.py, vendor disp.py).
"""
import math
import numpy as np

C_MM_FS = 2.99792458e-4
C_SI = 2.99792458e8
EPS0 = 8.8541878128e-12


def I_to_A(I_Wm2, n):
    return np.sqrt(2 * np.asarray(I_Wm2) / (n * EPS0 * C_SI))


def A_to_I(A, n):
    return 0.5 * n * EPS0 * C_SI * np.abs(A) ** 2


class OPA1D:
    def __init__(self, lam_p_um, lam_s_um, n_p, n_s, n_i, d_eff_pm=2.0, nt=4096, dt=1.0,
                 dk_override=None, v_ref="s", kz=None):
        """n_j: callables n(λ_µm). kz: optional dict j -> callable kz(ω) (rad/mm) replacing n(ω)ω/c, e.g. for a
        noncollinear or angle-dependent wave. dk_override: force Δk (rad/mm) at the carriers (tests)."""
        self.wp = 2 * math.pi * C_MM_FS * 1e3 / lam_p_um
        self.ws = 2 * math.pi * C_MM_FS * 1e3 / lam_s_um
        self.wi = self.wp - self.ws
        self.nt, self.dt = nt, dt
        self.t = (np.arange(nt) - nt // 2) * dt
        self.W = np.fft.fftshift(np.fft.fftfreq(nt, dt)) * 2 * math.pi
        lam = lambda w: 2 * math.pi * C_MM_FS * 1e3 / w
        nfun = dict(p=n_p, s=n_s, i=n_i)
        car = dict(p=self.wp, s=self.ws, i=self.wi)
        kz = kz or {}
        self.kfun = {j: (kz[j] if j in kz else (lambda w, f=nfun[j]: f(lam(w)) * w / C_MM_FS)) for j in "psi"}
        self.n0 = {j: float(nfun[j](lam(car[j]))) for j in "psi"}
        self.car = car
        k0 = {j: float(self.kfun[j](car[j])) for j in "psi"}
        self.dk = (k0["p"] - k0["s"] - k0["i"]) if dk_override is None else dk_override
        h = 1e-4
        self.k1 = {j: float((self.kfun[j](car[j] + h) - self.kfun[j](car[j] - h)) / (2 * h)) for j in "psi"}
        self.vinv = self.k1[v_ref] if isinstance(v_ref, str) else v_ref
        d = d_eff_pm * 1e-12
        self.kappa = {j: car[j] * 1e15 * d / (self.n0[j] * C_SI) * 1e-3 for j in "psi"}   # 1/mm per V/m
        self.Dop, self.ok = {}, {}
        for j in "psi":
            w = car[j] + self.W
            ok = w > 0.05
            with np.errstate(invalid="ignore", divide="ignore"):
                kk = self.kfun[j](np.where(ok, w, 1.0))
            ok &= np.isfinite(kk)                       # outside a Sellmeier's validity -> masked (no field there)
            self.Dop[j] = np.where(ok, kk - k0[j] - self.W * self.vinv, 0.0)
            self.ok[j] = ok

    # spectral transforms
    def to_w(self, a):
        return np.fft.fftshift(np.fft.fft(np.fft.ifftshift(a)))

    def to_t(self, A):
        return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(A)))

    def lin(self, f, dz, j):
        return self.to_t(self.to_w(f) * np.exp(-1j * self.Dop[j] * dz) * self.ok[j])

    def rhs(self, z, s, i, p, dk, nl=True):
        e = np.exp(-1j * dk * z)
        return (-1j * self.kappa["s"] * p * np.conj(i) * e,
                -1j * self.kappa["i"] * p * np.conj(s) * e,
                -1j * self.kappa["p"] * s * i * np.conj(e))

    def nl(self, z, dz, s, i, p):
        dk = self.dk
        k1 = self.rhs(z, s, i, p, dk)
        k2 = self.rhs(z + dz / 2, *(a + dz / 2 * b for a, b in zip((s, i, p), k1)), dk)
        k3 = self.rhs(z + dz / 2, *(a + dz / 2 * b for a, b in zip((s, i, p), k2)), dk)
        k4 = self.rhs(z + dz, *(a + dz * b for a, b in zip((s, i, p), k3)), dk)
        return tuple(a + dz / 6 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip((s, i, p), k1, k2, k3, k4))

    def run(self, s, i, p, L_mm, nz=200, z0=0.0, record=False, linear=True):
        """Propagate L_mm. Returns (s, i, p) and, if record, a list of photon-flux invariants per step."""
        dz = L_mm / nz
        z = z0
        hist = []
        for _ in range(nz):
            if linear:
                s, i, p = self.lin(s, dz / 2, "s"), self.lin(i, dz / 2, "i"), self.lin(p, dz / 2, "p")
            s, i, p = self.nl(z, dz, s, i, p)
            if linear:
                s, i, p = self.lin(s, dz / 2, "s"), self.lin(i, dz / 2, "i"), self.lin(p, dz / 2, "p")
            z += dz
            if record:
                hist.append(self.flux(s, i, p))
        return (s, i, p, hist) if record else (s, i, p)

    def flux(self, s, i, p):
        """Time-integrated photon-flux-like quantities N_j = n_j ∫|A_j|² dt / ω_j (carrier values)."""
        N = {j: self.n0[j] * float(np.sum(np.abs(a) ** 2)) * self.dt / self.car[j] for j, a in zip("sip", (s, i, p))}
        return N

    def gaussian(self, tau_fwhm, I_GWcm2, j, t0=0.0, gdd=0.0):
        sig = tau_fwhm / (2 * math.sqrt(2 * math.log(2)))
        a = I_to_A(I_GWcm2 * 1e13, self.n0[j]) * np.exp(-(self.t - t0) ** 2 / (4 * sig ** 2))
        if gdd:
            a = self.to_t(self.to_w(a) * np.exp(-0.5j * gdd * self.W ** 2))
        return a.astype(complex)


def small_signal_gain(kappa_s, kappa_i, Ap, dk, L):
    """CW plane-wave, undepleted pump, no idler at input: G = 1 + (Γ/g)² sinh²(gL), g² = Γ² − (Δk/2)²."""
    G2 = kappa_s * kappa_i * abs(Ap) ** 2
    g = np.sqrt(complex(G2 - (dk / 2) ** 2))
    return float(np.real(1 + G2 / g ** 2 * np.sinh(g * L) ** 2))
