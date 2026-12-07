"""Spatio-temporal fields on the GPU: E(x, y, Ω) envelopes (torch, complex64), x/y in mm, t in fs, Ω in rad/fs.

Same spectral-phase convention as layout/disp.py: a phase Φ(ω) multiplies the spectrum as exp(−iΦ); free space and
crystals use exp(−i·(k_z − ω/v_ref)·z) in a frame moving at v_ref. ny = 1 gives an (x, t) slice (no y diffraction).
"""
import math

import numpy as np
import torch

C = 2.99792458e-4    # mm/fs
CT = torch.complex64


class Grid:
    def __init__(self, nx=512, dx=0.03, ny=1, dy=0.2, nt=2048, dt=6.0, dev="cuda"):
        self.nx, self.ny, self.nt, self.dx, self.dy, self.dt, self.dev = nx, ny, nt, dx, dy, dt, dev
        f = lambda n, d: (torch.arange(n, device=dev, dtype=torch.float64) - n // 2) * d
        self.x, self.y, self.t = f(nx, dx), f(ny, dy), f(nt, dt)
        k = lambda n, d: torch.fft.fftshift(torch.fft.fftfreq(n, d, device=dev, dtype=torch.float64)) * 2 * math.pi
        self.kx, self.ky, self.W = k(nx, dx), k(ny, dy), k(nt, dt)   # W: Ω offset (rad/fs)
        # broadcast shapes (x, y, Ω)
        self.X, self.Y = self.x[:, None, None], self.y[None, :, None]
        self.KX, self.KY = self.kx[:, None, None], self.ky[None, :, None]
        self.OM = self.W[None, None, :]

    # transforms: spectral <-> time along the last axis; space <-> k along the first two
    def to_t(self, E):
        return torch.fft.fftshift(torch.fft.ifft(torch.fft.ifftshift(E, dim=-1), dim=-1), dim=-1) / self.dt

    def to_w(self, e):
        return torch.fft.fftshift(torch.fft.fft(torch.fft.ifftshift(e, dim=-1), dim=-1), dim=-1) * self.dt

    def to_k(self, E):
        d = (0, 1) if self.ny > 1 else (0,)
        return torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(E, dim=d), dim=d), dim=d)

    def to_x(self, E):
        d = (0, 1) if self.ny > 1 else (0,)
        return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(E, dim=d), dim=d), dim=d)


def beam(g, w0_abs, w_mm=3.0, tau0=40.0):
    """Collimated Gaussian beam (1/e² radius w_mm), transform-limited Gaussian pulse (intensity FWHM tau0)."""
    sig = tau0 / 2 / math.sqrt(2 * math.log(2))
    spec = torch.exp(-(g.OM ** 2) * sig ** 2)          # |E(Ω)| for exp(-t²/4σ²)
    sp = torch.exp(-(g.X ** 2 + (g.Y ** 2 if g.ny > 1 else 0 * g.Y)) / w_mm ** 2)
    return (sp * spec).to(CT)


def phase(g, E, phi_fn, w0_abs):
    """Apply an exact spectral phase Φ(ω) (numpy function of absolute ω), with Φ(ω0) and GD removed."""
    w = (w0_abs + g.W).cpu().numpy()
    ph = phi_fn(w)
    x = w - w0_abs
    m = np.abs(x) < 0.05
    gd = np.polyfit(x[m], ph[m], 1)[0]
    ph = ph - phi_fn(np.array([w0_abs]))[0] - gd * x
    ok = np.isfinite(ph)
    ph = np.where(ok, ph, 0.0)
    P = torch.tensor(ph, device=g.dev)[None, None, :]
    return E * torch.exp(-1j * P).to(CT) * torch.tensor(ok, device=g.dev)[None, None, :]


def transfer(g, E, w0_abs, x0, y0, ax, ay, phi, ok):
    """Per-frequency ray transfer (st3d/rays.py): shift by (x0, y0), tilt by (ax, ay), phase Φ (GD and Φ(ω0) removed;
    the reference shift/tilt at ω0 removed too so the beam stays centred on the grid)."""
    w = w0_abs + g.W.cpu().numpy()
    i0 = np.argmin(np.abs(w - w0_abs))
    x0, y0, ax, ay = [np.where(ok, a - a[i0], 0.0) for a in (x0, y0, ax, ay)]
    xx = w - w0_abs
    m = (np.abs(xx) < 0.05) & ok
    gd = np.polyfit(xx[m], phi[m], 1)[0]
    ph = np.where(ok, phi - phi[i0] - gd * xx, 0.0)
    T = lambda a: torch.tensor(a, device=g.dev)[None, None, :]
    k = T(w / C)
    Ek = g.to_k(E) * torch.exp(-1j * (g.KX * T(x0) + g.KY * T(y0))).to(CT)
    E = g.to_x(Ek)
    E = E * torch.exp(1j * k * (T(ax) * (g.X - T(x0)) + T(ay) * (g.Y - T(y0)))).to(CT)
    return E * torch.exp(-1j * T(ph)).to(CT) * T(ok.astype(float))


def tilt(g, E, w0_abs, ang_x):
    """Tilt the beam by ang_x (rad) in the x-z plane (all frequencies, same angle)."""
    k = (w0_abs + g.OM) / C
    return E * torch.exp(1j * k * math.sin(ang_x) * g.X).to(CT)


def freespace(g, E, w0_abs, z_mm):
    """Paraxial-exact angular spectrum step in air (n = 1), in the pulse frame (ω/c removed)."""
    k = (w0_abs + g.OM) / C
    kz = torch.sqrt(torch.clamp(k ** 2 - g.KX ** 2 - g.KY ** 2, min=0))
    return g.to_x(g.to_k(E) * torch.exp(-1j * (kz - k) * z_mm).to(CT))


def stats(g, E):
    """Centroid and rms size per frequency, energy (for spatial chirp diagnostics)."""
    I = (E.abs() ** 2).sum(dim=1)                 # (x, Ω)
    tot = I.sum(0) + 1e-30
    xc = (I * g.x[:, None]).sum(0) / tot
    return xc, tot
