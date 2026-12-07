"""Physics core and quantitative E-level verification for T15: Laser Resonator Findlay-Clay & Rigrod Characterization.

References:
  - Rigrod, W. W. (1965), "Saturation effects in high-gain lasers", J. Appl. Phys. 36(8), 2487-2490.
  - Findlay, D. & Clay, R. A. (1966), "The measurement of internal losses in 4-level lasers", Phys. Lett. 20(3), 277-278.
  - Caird, J. A. et al. (1988), "Quantum electronic properties of the Na3Ga2Li3F12:Cr3+ laser", IEEE J. Quantum Electron. 24(6), 1077.
  - Siegman, A. E. (1986), Lasers, Ch. 12 (Standing-wave laser oscillation & optimum output coupling).
"""
import json, math, os
import numpy as np

# Standard output coupler (OC) reflectivity inventory
OC_INVENTORY = [0.99, 0.97, 0.95, 0.92, 0.88, 0.82, 0.75]


def threshold_pump_w(R_oc, delta_i, K_per_w, eta_align=1.0):
    """Exact Findlay-Clay (1966) threshold pump power:
       2 g0 L = delta_i - ln(R_oc),  with 2 g0 L = K * eta_align * P_pump.
    """
    return float((delta_i - math.log(R_oc)) / (K_per_w * eta_align))


def rigrod_output_w(P_pump_w, R_oc, delta_i, K_per_w, P_sat_w, eta_align=1.0):
    """Exact Rigrod (1965) CW standing-wave output power (HR mirror with internal round-trip loss delta_i,
    output coupler reflectivity R_oc).
      r1 = exp(-delta_i / 2),  r2 = sqrt(R_oc),  g0*L = 0.5 * K * eta_align * P_pump
      P_out = P_sat * [r1 * (1 - R_oc) / ((r1 + r2) * (1 - r1 * r2))] * (g0*L + ln(r1 * r2))
    """
    if P_pump_w <= 0.0:
        return 0.0
    r1 = math.exp(-0.5 * delta_i)
    r2 = math.sqrt(R_oc)
    g0L = 0.5 * K_per_w * eta_align * P_pump_w
    net_gain = g0L + math.log(r1 * r2)
    if net_gain <= 0.0:
        return 0.0
    factor = (r1 * (1.0 - R_oc)) / ((r1 + r2) * (1.0 - r1 * r2))
    return float(P_sat_w * factor * net_gain)


def slope_efficiency(R_oc, delta_i, K_per_w, P_sat_w, eta_align=1.0):
    """Exact Rigrod slope efficiency dP_out / dP_pump above threshold."""
    r1 = math.exp(-0.5 * delta_i)
    r2 = math.sqrt(R_oc)
    factor = (r1 * (1.0 - R_oc)) / ((r1 + r2) * (1.0 - r1 * r2))
    return float(0.5 * K_per_w * eta_align * P_sat_w * factor)


def run_verification():
    checks = []
    delta_i = 0.045
    K = 0.08
    P_sat = 3.5

    # 1. Exact Findlay-Clay linearity: P_th vs -ln(R_oc) has slope 1/K and x-intercept -delta_i
    x = np.array([-math.log(R) for R in OC_INVENTORY])
    y = np.array([threshold_pump_w(R, delta_i, K) for R in OC_INVENTORY])
    m, b = np.polyfit(x, y, 1)
    k_rec = 1.0 / m
    di_rec = b / m
    checks.append(dict(
        name="findlay_clay_linearity",
        ok=(abs(k_rec - K) < 1e-13 and abs(di_rec - delta_i) < 1e-13),
        err_K=abs(k_rec - K), err_delta_i=abs(di_rec - delta_i),
    ))

    # 2. Exact threshold continuity: P_out = 0 at P_th, positive just above, derivative matches slope_efficiency
    R = 0.92
    pth = threshold_pump_w(R, delta_i, K)
    p0 = rigrod_output_w(pth, R, delta_i, K, P_sat)
    p1 = rigrod_output_w(pth + 1.0, R, delta_i, K, P_sat)
    p2 = rigrod_output_w(pth + 5.0, R, delta_i, K, P_sat)
    se = slope_efficiency(R, delta_i, K, P_sat)
    checks.append(dict(
        name="rigrod_threshold_and_slope",
        ok=(p0 == 0.0 and abs((p2 - p1) / 4.0 - se) < 1e-13),
        p_at_th=p0, slope_err=abs((p2 - p1) / 4.0 - se),
    ))

    # 3. Caird (1988) small-loss inverse slope efficiency limit: 1/eta_s ~ (1/eta_0)*(1 + delta_i/T)
    di_sm = 0.004
    Ts = np.array([0.005, 0.01, 0.02, 0.03, 0.04])
    inv_se = np.array([1.0 / slope_efficiency(1.0 - T, di_sm, K, P_sat) for T in Ts])
    c_slope, c_int = np.polyfit(1.0 / Ts, inv_se, 1)
    di_caird = c_slope / c_int
    rel_caird = abs(di_caird - di_sm) / di_sm
    checks.append(dict(
        name="caird_small_loss_limit",
        ok=rel_caird < 0.015,
        di_true=di_sm, di_caird=round(float(di_caird), 6), rel_err=round(float(rel_caird), 5),
    ))

    # 4. Optimal output coupling analytical limit T_opt = sqrt(G0 * delta_i) - delta_i (small-loss limit)
    di_opt = 0.005
    P_p = 1.5
    G0 = K * P_p  # 0.12
    T_ana = math.sqrt(G0 * di_opt) - di_opt
    T_grid = np.linspace(0.001, 0.08, 4001)
    P_grid = [rigrod_output_w(P_p, 1.0 - t, di_opt, K, P_sat) for t in T_grid]
    T_num = float(T_grid[int(np.argmax(P_grid))])
    checks.append(dict(
        name="optimal_oc_small_loss_limit",
        ok=abs(T_num - T_ana) / T_ana < 0.02,
        T_ana=round(T_ana, 5), T_num=round(T_num, 5),
    ))

    # 5. Zero internal loss limit: delta_i -> 0 gives extraction efficiency -> 1 (P_out -> 0.5*P_sat*(K*P - T) for small T)
    T_tiny = 0.002
    p_lossless = rigrod_output_w(10.0, 1.0 - T_tiny, 0.0, K, P_sat)
    p_ideal = 0.5 * P_sat * (K * 10.0 + math.log(1.0 - T_tiny))
    rel_ll = abs(p_lossless - p_ideal) / p_ideal
    checks.append(dict(name="lossless_extraction_limit", ok=rel_ll < 1e-3, rel_err=round(rel_ll, 6)))

    for c in checks:
        c["ok"] = bool(c["ok"])
    passed = sum(1 for c in checks if c["ok"])
    out = dict(passed=passed, total=len(checks), all_ok=(passed == len(checks)), checks=checks)
    out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_t15.json")
    json.dump(out, open(out_p, "w"), indent=2)
    for c in checks:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: { {k: v for k, v in c.items() if k not in ('name', 'ok')} }")
    print(f"T15 physics verification: {passed}/{len(checks)}")
    return out


if __name__ == "__main__":
    res = run_verification()
    raise SystemExit(0 if res["all_ok"] else 1)
