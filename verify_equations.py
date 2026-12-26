#!/usr/bin/env python3
"""
Numerical & boundary verification of Eqs. (1)-(12) and cluster power arithmetic
for "From Fixed-Depth to Dynamic Looping at Trillion-Parameter MoE Scale".
"""
import math


def C_fix(K_max, T_core, T_comm_fix, T_coda, beta_fix):
    return (K_max * (T_core + T_comm_fix) + T_coda) / (1.0 - beta_fix)


def C_dyn_post(k_bar, T_core, T_comm_dyn, T_coda, T_coda_chk, beta_dyn):
    rem_coda = max(0.0, T_coda - T_coda_chk)
    return (k_bar * (T_core + T_comm_dyn + T_coda_chk) + rem_coda) / (1.0 - beta_dyn)


def k_bar_max_post(K_max, T_core, T_comm_fix, T_comm_dyn, T_coda, T_coda_chk, beta_fix, beta_dyn):
    rem_coda = max(0.0, T_coda - T_coda_chk)
    return (
        ((1.0 - beta_dyn) / (1.0 - beta_fix)) * (K_max * (T_core + T_comm_fix) + T_coda) - rem_coda
    ) / (T_core + T_comm_dyn + T_coda_chk)


def T_comm_ep(B_k, E, alpha_lat, a, d, b_act, BW_eff):
    return alpha_lat / B_k + ((E - 1.0) / E) * (2.0 * a * d * b_act / BW_eff)


def main():
    # 1. Cluster power: 220,000 GB300 GPUs / 72 per NVL72 rack * 124 kW/rack
    racks = 220_000 / 72.0
    total_mw = racks * 124.0 / 1000.0
    assert math.isclose(racks, 3055.5556, rel_tol=1e-4)
    assert math.isclose(total_mw, 378.8889, rel_tol=1e-4)

    # 2. Eqs. (1)-(5) exact break-even identity across partial and full coda checks
    for t_chk in [0.0, 0.15, 0.40]:
        kb = k_bar_max_post(4.0, 1.0, 0.25, 0.35, 0.40, t_chk, 0.05, 0.12)
        assert math.isclose(
            C_dyn_post(kb, 1.0, 0.35, 0.40, t_chk, 0.12),
            C_fix(4.0, 1.0, 0.25, 0.40, 0.05),
            rel_tol=1e-12,
        )
    # Feasibility check when bubble inflation forces RHS <= 1
    assert k_bar_max_post(4.0, 1.0, 0.25, 0.35, 0.40, 0.40, 0.05, 0.85) <= 1.0

    # 3. Eq. (7) EP all-to-all monotonicity and E=1 off-rank boundary
    assert T_comm_ep(100, 64, 1e-5, 8, 7168, 2, 900e9) > T_comm_ep(3000, 64, 1e-5, 8, 7168, 2, 900e9)
    assert math.isclose(T_comm_ep(1000, 1, 0.0, 8, 7168, 2, 900e9), 0.0, abs_tol=1e-15)

    # 4. Eq. (12) RL stochastic decision horizon min(k_t, K_max - 1)
    K_max = 4
    assert [len(range(1, min(k, K_max - 1) + 1)) for k in [1, 2, 3, 4]] == [1, 2, 3, 3]

    print(f"All equation checks passed (cluster power: {racks:.1f} racks = {total_mw:.1f} MW).")


if __name__ == "__main__":
    main()
