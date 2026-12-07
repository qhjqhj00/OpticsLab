"""Type-I SFG (o + o -> e) in BBO by split-step: A, B (o-waves near ω0) and C (e-wave near 2ω0) as (x, y, Ω) envelopes.

Linear step: exp(−i(k_z − ω/v_ref)dz) per field, with the e-wave index depending on the angle between k and the
optic axis (critical plane = x-z plane, so x tilts change θ: walk-off and angular acceptance come out of k_z(k_x)).
Nonlinear step (undepleted, relative units): e_C += −i·κ·dz·e_A·e_B in the time domain.
BBO Sellmeier: Eimerl et al. 1987.
"""
import math

import numpy as np
import torch

from field import C, CT


def n_o(lu):
    return np.sqrt(2.7405 + 0.0184 / (lu ** 2 - 0.0179) - 0.0155 * lu ** 2)


def n_e(lu):
    return np.sqrt(2.3730 + 0.0128 / (lu ** 2 - 0.0156) - 0.0044 * lu ** 2)


def n_eth(lu, th):
    return 1 / np.sqrt(np.cos(th) ** 2 / n_o(lu) ** 2 + np.sin(th) ** 2 / n_e(lu) ** 2)


def lam_um(w):
    return 2 * math.pi * C / w * 1e3


def phase_match_angle(w1, w2):
    """θ where n_e(θ, ω1+ω2)(ω1+ω2) = n_o(ω1)ω1 + n_o(ω2)ω2 (collinear)."""
    w3 = w1 + w2
    target = (n_o(lam_um(w1)) * w1 + n_o(lam_um(w2)) * w2) / w3
    lo, hi = 0.1, 1.5
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if n_eth(lam_um(w3), m) > target:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


class BBO:
    def __init__(self, g, w0, L_mm=1.0, nz=40, theta_c=None, crossing_in_plane=True):
        """w0: fundamental carrier (rad/fs); C at 2·w0. theta_c: optic-axis angle from z (default: collinear phase
        matching); crossing_in_plane: beams cross in the critical plane (x-z)."""
        self.g, self.w0, self.L, self.nz = g, w0, L_mm, nz
        self.dz = L_mm / nz
        self.th = phase_match_angle(w0, w0) if theta_c is None else theta_c
        wA = (w0 + g.OM).cpu().numpy() if False else None
        dev = g.dev
        W = g.W.cpu().numpy()
        # group velocity of the o-wave at ω0 defines the frame
        h = 1e-4
        k_o = lambda w: n_o(lam_um(w)) * w / C
        self.vinv = (k_o(w0 + h) - k_o(w0 - h)) / (2 * h)
        KX, KY = g.KX.cpu().numpy(), g.KY.cpu().numpy()
        wa = w0 + W[None, None, :]
        wc = 2 * w0 + W[None, None, :]
        ka = n_o(lam_um(wa)) * wa / C
        kza = np.sqrt(np.maximum(ka ** 2 - KX ** 2 - KY ** 2, 0))
        nc0 = n_eth(lam_um(wc), self.th)
        thk = self.th + np.arcsin(np.clip(KX / (nc0 * wc / C), -1, 1))     # k tilted in x rotates it in the x-z plane
        kc = n_eth(lam_um(wc), thk) * wc / C
        kzc = np.sqrt(np.maximum(kc ** 2 - KX ** 2 - KY ** 2, 0))
        T = lambda a: torch.tensor(a, device=dev)
        self.LA = torch.exp(-1j * T((kza - wa * self.vinv) * self.dz / 2)).to(CT)
        self.LC = torch.exp(-1j * T((kzc - wc * self.vinv) * self.dz / 2)).to(CT)
        self.dk0 = float(2 * k_o(w0) - n_eth(lam_um(2 * w0), self.th) * 2 * w0 / C)

    def lin(self, E, L):
        g = self.g
        return g.to_x(g.to_k(E) * L)

    def run(self, A, B, kappa=1.0):
        g = self.g
        Cf = torch.zeros_like(A)
        for _ in range(self.nz):
            A, B, Cf = self.lin(A, self.LA), self.lin(B, self.LA), self.lin(Cf, self.LC)
            pc = g.to_t(A) * g.to_t(B)
            Cf = Cf + (-1j * kappa * self.dz) * g.to_w(pc)
            A, B, Cf = self.lin(A, self.LA), self.lin(B, self.LA), self.lin(Cf, self.LC)
        return Cf
