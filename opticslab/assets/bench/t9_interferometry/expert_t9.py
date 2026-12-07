"""T9 expert and baselines through the agent's tools (noise, stage repeatability), glass catalog only.

expert:  coarse stage search for fringes; OPD sign from a known stage move; park at OPD ≈ +450 µm (stays positive with
         any plate); regions A/B → step height from Δ group OPD (fringe order) + Δφ0 (fine); plate in → glass from
         Δφ2/Δφ1 = (dn_g/dk)/(n_g − n_air) against the catalog, thickness from Δφ1 then refined by Δφ0.
group:   the same measurements but group delay only (no phase), plate assumed N-BK7 (informational in v2).
v1_protocol: the frozen v1 expert (the v2 S3 baseline).
naive:   FFT-peak OPDs only, plate assumed N-BK7, no sign test.
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import env_t9 as E, si_tools as T   # noqa: E402

K0 = 2 * math.pi / 0.84      # µm⁻¹
NA = E.N_AIR
PHI2_SYS = 0.05   # µm², p68 of the session-level φ2 error on development seeds 1–8 (2026-11-24)


def _despike_spec(y):
    """Remove isolated single-pixel hot-pixel / cosmic-ray spikes from a spectrometer readout."""
    arr = np.asarray(y, float).copy()
    if len(arr) < 5:
        return arr
    interp = 0.5 * (arr[:-2] + arr[2:])
    diff = arr[1:-1] - interp
    mad = float(np.median(np.abs(diff))) / 0.6745
    thr = max(6.0 * mad, 400.0)
    mask = diff > thr
    if np.any(mask):
        arr[1:-1][mask] = interp[mask]
    return arr


def background(env, frames=5):
    env.block("reference"); bs = _despike_spec(env.acquire(0.5, frames)["counts"])
    env.block("sample"); br = _despike_spec(env.acquire(0.5, frames)["counts"])
    env.block("none")
    return np.asarray(bs) + np.asarray(br)


def meas(env, frames=5, reps=1, bg=None):
    rs = []
    for _ in range(reps):
        a = env.acquire(0.5, frames)
        rs.append(T.analyze(a["wavelength_nm"], _despike_spec(a["counts"]), k0=K0, background=bg))
    return rs


def avg(rs, key):
    v = np.array([r[key] for r in rs]); return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0


def glass_props(name, k=K0):
    n = lambda kk: E.n_glass(name, 2 * math.pi / kk * 1e3)
    h = 1e-3
    n0 = n(k); n1 = (n(k + h) - n(k - h)) / (2 * h); n2 = (n(k + h) - 2 * n0 + n(k - h)) / h ** 2
    ng = n0 + k * n1; dng = 2 * n1 + k * n2
    return n0, ng, dng


def find_and_park(env, target_opd_um=450.0):
    best = None
    for z in np.arange(-11.0, 11.01, 1.0):
        env.move_stage(z); r = meas(env, frames=1)[0]
        if r.get("fringes_found") and (best is None or r["peak_to_noise"] > best[1]["peak_to_noise"]):
            best = (z, r)
    if best is None:
        return None
    z, r = best
    # refine around the best coarse position (strongest fringes), then the sign test
    fine = []
    for zz in np.arange(z - 1.0, z + 1.01, 0.25):
        env.move_stage(zz); rr = meas(env, frames=1)[0]
        if rr.get("fringes_found"):
            fine.append((rr["peak_to_noise"], zz))
    if fine:
        z = max(fine)[1]
    # sign test: from a position with |OPD| > 60 µm (no zero crossing), a +0.02 mm step changes |OPD| by ±40 µm
    sign, a = None, None
    for zz in (z, z + 0.15, z - 0.15, z + 0.3, z - 0.3):
        env.move_stage(zz); ra = meas(env, 1)[0]
        if not ra.get("fringes_found") or ra["group_opd_um"] < 60:
            continue
        env.move_stage(zz + 0.02); rb = meas(env, 1)[0]
        if not rb.get("fringes_found"):
            continue
        z, a = zz, ra["group_opd_um"]; sign = 1.0 if rb["group_opd_um"] > a else -1.0
        break
    if sign is None:
        return None
    opd_z = sign * a                                    # signed OPD at stage z (µm)
    z_t = z + (target_opd_um - opd_z) / (2 * NA * 1e3)
    env.move_stage(z_t)
    return z_t


def step_and_plate(env, use_phase=True, glass_id=True, reps=3, use_bg=True, pairs=4):
    """v3: ABBA drift-cancelling alternation across `pairs` A/B pairs (each set_region re-seats the sample
    with random piston, while alternating A-B-B-A cancels slow linear thermal OPD drift!)."""
    # Acquire arm backgrounds first so A/B measurement visits are tightly spaced in time
    bgA, bgB = None, None
    if use_bg:
        env.set_region("A"); bgA = background(env)
        env.set_region("B"); bgB = background(env)
    A, B = [], []
    for i in range(pairs):
        if i % 2 == 0:
            env.set_region("A"); A += meas(env, 5, 1, bgA)
            env.set_region("B"); B += meas(env, 5, 1, bgB)
        else:
            env.set_region("B"); B += meas(env, 5, 1, bgB)
            env.set_region("A"); A += meas(env, 5, 1, bgA)
    g1, sg1 = avg(B, "group_opd_um"); g0, sg0 = avg(A, "group_opd_um")
    dgrp = g1 - g0; s_dgrp = math.hypot(sg1, sg0) + 1e-4
    p0 = float(np.angle(np.mean(np.exp(1j * np.array([r["phi0_rad"] for r in A])))))
    if use_phase:
        dps = [(b["phi0_rad"] - a["phi0_rad"] + math.pi) % (2 * math.pi) - math.pi for a, b in zip(A, B)]
        dphi = float(np.angle(np.mean(np.exp(1j * np.array(dps)))))
        N = round((K0 * dgrp - dphi) / (2 * math.pi))
        dps = [((x - dphi + math.pi) % (2 * math.pi) - math.pi) + dphi for x in dps]
        dopd = (float(np.mean(dps)) + 2 * math.pi * N) / K0
        # σ of the mean A→B difference from the POOLED re-seat scatter of all visits (6 dof for 4 pairs), t(68 %, 6) = 1.09
        uA = np.unwrap([r["phi0_rad"] for r in A]); uB = np.unwrap([r["phi0_rad"] for r in B])
        pooled = (np.sum((uA - uA.mean()) ** 2) + np.sum((uB - uB.mean()) ** 2)) / max(1, len(uA) + len(uB) - 2)
        s_dopd = 1.09 * math.sqrt(pooled * (1 / len(uA) + 1 / len(uB))) / K0 if len(dps) > 1 else 2e-4
    else:
        dopd, s_dopd = dgrp, s_dgrp
    h_nm = dopd / (2 * NA) * 1e3; s_h = s_dopd / (2 * NA) * 1e3
    sp0 = 0.0
    env.set_region("A"); env.set_plate(True); bgP = background(env) if use_bg else None; P = meas(env, 5, reps, bgP)
    q1, sq1 = avg(P, "group_opd_um"); r2, sr2 = avg(P, "phi2_um2"); a2, sa2 = avg(A, "phi2_um2")
    d1 = q1 - g0; d2 = r2 - a2; s_d1 = math.hypot(sq1, sg0) + 1e-4
    pp, spp = avg(P, "phi0_rad")
    dphi_p = (pp - p0 + math.pi) % (2 * math.pi) - math.pi          # = −K0·2d(n0 − n_air) mod 2π
    cand = {g: glass_props(g) for g in E.GLASSES}
    def phase_resid(g):
        n0, ng, _ = cand[g]; dg = -d1 / (2 * (ng - NA))
        r = dphi_p - (-K0 * 2 * dg * (n0 - NA)); return abs((r + math.pi) % (2 * math.pi) - math.pi)
    if glass_id:
        # v2: maximum-likelihood glass ID from both observables with their real uncertainties — the dispersion ratio
        # Δφ2/Δφ1 (measured σ ⊕ the melt's ν_d tolerance) and the plate-phase coincidence (σ from the melt's n
        # tolerance, 2 k0 d σ_n); v1 used the ratio only as a ±35 % gate, and the melt breaks pure coincidence.
        ratio = d2 / d1
        # φ2 has a per-session systematic (where the stage parks) that repeats within a session do not reveal:
        # PHI2_SYS = 0.05 µm² is its p68, calibrated on development seeds 1–8 (outside the formal range)
        s_ratio = math.hypot(math.hypot(math.hypot(sr2, sa2), PHI2_SYS) / max(abs(d2), 1e-12), E.MELT_DNU_REL / math.sqrt(3))
        def nll(g):
            r_g = cand[g][2] / (cand[g][1] - NA)
            t = ((ratio / r_g - 1) / s_ratio) ** 2
            if use_phase:
                # coincidence residual of the TRUE glass caused by the melt (d from the group delay with catalog n_g,
                # phase predicted with catalog n): 2 k0 d [Δn − (n−1) Δn_g/(n_g−1)], with Δn = Δn_d + δ(n − n_d),
                # Δn_g = Δn_d + δ(n_g − n_d); uniform tolerances → 1σ = bound/√3
                n0g, ngg = cand[g][0], cand[g][1]; ndg = E.n_glass(g, E.LAM_D)
                dg = abs(d1 / (2 * (ngg - NA)))
                c_dn = abs(1 - (n0g - 1) / (ngg - 1)); c_nu = abs((n0g - ndg) - (n0g - 1) * (ngg - ndg) / (ngg - 1))
                s_ph = math.hypot(2 * K0 * dg * math.hypot(c_dn * E.MELT_DN_D, c_nu * E.MELT_DNU_REL) / math.sqrt(3), 0.05)
                t += (phase_resid(g) / s_ph) ** 2
            return t
        glass = min(E.GLASSES, key=nll)
    else:
        glass = "N-BK7"
    n0, ng, _ = cand[glass]
    d_um = -d1 / (2 * (ng - NA)); s_d = s_d1 / (2 * (ng - NA))
    if use_phase:
        N = round((-K0 * 2 * d_um * (n0 - NA) - dphi_p) / (2 * math.pi))
        d_um = -(dphi_p + 2 * math.pi * N) / (K0 * 2 * (n0 - NA)); s_d = math.hypot(spp, sp0) / (K0 * 2 * (n0 - NA)) + 2e-4
    s_melt = abs(d_um) * E.melt_sigma_n(glass) / (n0 - NA) if use_phase else abs(d_um) * E.melt_sigma_n(glass) / (ng - NA)
    env.set_plate(False)
    return dict(step_height_nm=h_nm, sigma_step_nm=math.hypot(s_h, 0.1), plate_glass=glass, plate_thickness_um=d_um,
                sigma_thickness_um=math.hypot(s_d, s_melt))


# ---- v1 protocol, verbatim (frozen 2026-11-21): ignores the melt and the region re-seat; the v2 S3 baseline ----
def step_and_plate_v1(env, use_phase=True, glass_id=True, reps=3, use_bg=True):
    env.set_region("A"); bgA = background(env) if use_bg else None; A = meas(env, 5, reps, bgA)
    env.set_region("B"); bgB = background(env) if use_bg else None; B = meas(env, 5, reps, bgB)
    g1, sg1 = avg(B, "group_opd_um"); g0, sg0 = avg(A, "group_opd_um")
    dgrp = g1 - g0; s_dgrp = math.hypot(sg1, sg0) + 1e-4
    p1, sp1 = avg(B, "phi0_rad"); p0, sp0 = avg(A, "phi0_rad")
    if use_phase:
        dphi = (p1 - p0 + math.pi) % (2 * math.pi) - math.pi
        N = round((K0 * dgrp - dphi) / (2 * math.pi)); dopd = (dphi + 2 * math.pi * N) / K0
        s_dopd = math.hypot(sp1, sp0) / K0 + 2e-4
    else:
        dopd, s_dopd = dgrp, s_dgrp
    h_nm = dopd / (2 * NA) * 1e3; s_h = s_dopd / (2 * NA) * 1e3
    env.set_region("A"); env.set_plate(True); bgP = background(env) if use_bg else None; P = meas(env, 5, reps, bgP)
    q1, sq1 = avg(P, "group_opd_um"); r2, sr2 = avg(P, "phi2_um2"); a2, sa2 = avg(A, "phi2_um2")
    d1 = q1 - g0; d2 = r2 - a2; s_d1 = math.hypot(sq1, sg0) + 1e-4
    pp, spp = avg(P, "phi0_rad")
    dphi_p = (pp - p0 + math.pi) % (2 * math.pi) - math.pi          # = −K0·2d(n0 − n_air) mod 2π
    cand = {g: glass_props(g) for g in E.GLASSES}
    def phase_resid(g):
        n0, ng, _ = cand[g]; dg = -d1 / (2 * (ng - NA))
        r = dphi_p - (-K0 * 2 * dg * (n0 - NA)); return abs((r + math.pi) % (2 * math.pi) - math.pi)
    if glass_id:
        ratio = d2 / d1
        ok = [g for g in E.GLASSES if abs(ratio / (cand[g][2] / (cand[g][1] - NA)) - 1) < 0.35] or list(E.GLASSES)
        glass = min(ok, key=phase_resid) if use_phase else min(ok, key=lambda g: abs(ratio - cand[g][2] / (cand[g][1] - NA)))
    else:
        glass = "N-BK7"
    n0, ng, _ = cand[glass]
    d_um = -d1 / (2 * (ng - NA)); s_d = s_d1 / (2 * (ng - NA))
    if use_phase:
        N = round((-K0 * 2 * d_um * (n0 - NA) - dphi_p) / (2 * math.pi))
        d_um = -(dphi_p + 2 * math.pi * N) / (K0 * 2 * (n0 - NA)); s_d = math.hypot(spp, sp0) / (K0 * 2 * (n0 - NA)) + 2e-4
    env.set_plate(False)
    return dict(step_height_nm=h_nm, sigma_step_nm=math.hypot(s_h, 0.3), plate_glass=glass, plate_thickness_um=d_um,
                sigma_thickness_um=math.hypot(s_d, 0.0003))


def expert(env):
    if find_and_park(env) is None:
        return dict(step_height_nm=0.0, sigma_step_nm=100, plate_glass="N-BK7", plate_thickness_um=100, sigma_thickness_um=50)
    return step_and_plate(env)


def group(env):
    find_and_park(env)
    return step_and_plate(env, use_phase=False, glass_id=False, use_bg=False)


def naive(env):
    best = None
    for z in np.arange(-11.0, 11.01, 2.0):
        env.move_stage(z); a = env.acquire(0.5, 1); r = T.analyze(a["wavelength_nm"], a["counts"], k0=K0)
        if r.get("fringes_found") and (best is None or r["peak_to_noise"] > best[1]):
            best = (z, r["peak_to_noise"])
    if best:
        env.move_stage(best[0])
    env.set_region("A"); a = env.acquire(0.5, 5); ra = T.analyze(a["wavelength_nm"], a["counts"], k0=K0)
    env.set_region("B"); b = env.acquire(0.5, 5); rb = T.analyze(b["wavelength_nm"], b["counts"], k0=K0)
    env.set_region("A"); env.set_plate(True); p = env.acquire(0.5, 5); rp = T.analyze(p["wavelength_nm"], p["counts"], k0=K0)
    _, ng, _ = glass_props("N-BK7")
    return dict(step_height_nm=(rb["opd_fft_um"] - ra["opd_fft_um"]) / 2 * 1e3, sigma_step_nm=20.0, plate_glass="N-BK7",
                plate_thickness_um=abs(rp["opd_fft_um"] - ra["opd_fft_um"]) / (2 * (ng - 1)), sigma_thickness_um=1.0)


def v1_protocol(env):
    """S3 baseline (v2): the v1 expert unchanged — one A/B visit, catalog-limited σ (no melt, no re-seat terms)."""
    if find_and_park(env) is None:
        return dict(step_height_nm=0.0, sigma_step_nm=100, plate_glass="N-BK7", plate_thickness_um=100, sigma_thickness_um=50)
    return step_and_plate_v1(env)
