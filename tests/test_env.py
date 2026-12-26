"""Kiểm thử toàn diện cho Bước 2 (Tariffs, Safety Projection Layer, Uncertainty, EdgeChargeEnv)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cvxpy as cp
import numpy as np
from gymnasium.utils.env_checker import check_env

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from edgecharge import (
    EdgeChargeEnv,
    EnvConfig,
    SafetyProjectionLayer,
    UncertaintyConfig,
    get_tariff,
    project_euclidean_capped_simplex,
    project_proportional,
)


def test_evn_and_sce_tariffs() -> None:
    evn_lv = get_tariff("evn_low_voltage")
    # Thấp điểm 00:00 - 06:00 hằng ngày (kể cả Chủ nhật)
    assert evn_lv.price_at(0.0, weekday=0) == 1620.0
    assert evn_lv.price_at(5.75, weekday=6) == 1620.0
    # Bình thường: 06:00 - 17:30 và 22:30 - 24:00
    assert evn_lv.price_at(6.0, weekday=0) == 2700.0
    assert evn_lv.price_at(17.25, weekday=2) == 2700.0
    assert evn_lv.price_at(22.5, weekday=4) == 2700.0
    # Cao điểm: 17:30 - 22:30 Thứ 2 (0) .. Thứ 7 (5)
    assert evn_lv.price_at(17.5, weekday=0) == 4212.0
    assert evn_lv.price_at(22.25, weekday=5) == 4212.0
    # Chủ nhật (6) KHÔNG có giờ cao điểm
    assert evn_lv.price_at(19.0, weekday=6) == 2700.0

    # EVN Trung áp
    evn_mv = get_tariff("evn_medium_voltage")
    assert evn_mv.price_at(2.0, 1) == 1534.0
    assert evn_mv.price_at(19.0, 1) == 3758.0

    # SCE TOU-EV (Cross-tariff)
    sce = get_tariff("sce_tou_ev")
    assert sce.price_at(12.0, 2) == 0.15
    assert sce.price_at(18.0, 2) == 0.38
    assert sce.price_at(2.0, 2) == 0.22

    # Kiểm tra độ dài episode curve & lookahead
    curve = evn_lv.episode_price_curve(start_weekday=0, start_hour=6, n_slots=96)
    assert curve.shape == (96,)
    assert np.isclose(curve[0], 2700.0)   # 06:00
    assert np.isclose(curve[46], 4212.0)  # 06:00 + 46*15m = 17:30
    assert np.isclose(curve[72], 1620.0)  # 06:00 + 72*15m = 00:00 hôm sau
    la = evn_lv.lookahead_hourly_prices(start_weekday=0, start_hour=6, current_slot=44, n_future_hours=6)
    assert la.shape == (6,) and np.all((la >= 0.0) & (la <= 1.0 + 1e-6))
    print("[PASS] test_evn_and_sce_tariffs")


def test_safety_projection_vs_cvxpy_and_stress() -> None:
    rng = np.random.default_rng(42)

    # 1. Đối chiếu nghiệm chính xác với bài toán tối ưu lồi CVXPY (50 bài toán ngẫu nhiên)
    max_diff = 0.0
    for _ in range(50):
        n = int(rng.integers(5, 60))
        u = rng.uniform(0.0, 7.2, size=n)
        u[rng.random(n) < 0.3] = 0.0
        p_raw = rng.uniform(-1.0, 9.0, size=n)
        cap = float(rng.uniform(0.0, max(u.sum() * 0.9, 1.0)))

        p_ours = project_euclidean_capped_simplex(p_raw, u, cap)

        p_var = cp.Variable(n)
        prob = cp.Problem(
            cp.Minimize(0.5 * cp.sum_squares(p_var - p_raw)),
            [p_var >= 0.0, p_var <= u, cp.sum(p_var) <= cap],
        )
        prob.solve(
            solver=cp.CLARABEL,
            tol_gap_abs=1e-12,
            tol_gap_rel=1e-12,
            tol_feas=1e-12,
        )
        assert p_var.value is not None
        diff = float(np.max(np.abs(p_ours - p_var.value)))
        max_diff = max(max_diff, diff)

        assert float(p_ours.sum()) <= cap + 1e-5
        assert np.all(p_ours >= -1e-6) and np.all(p_ours <= u + 1e-5)

    assert max_diff < 1e-4, f"Sai lệch với CVXPY quá lớn: {max_diff}"

    # 2. Stress test 1.000 kịch bản ngẫu nhiên + đo tốc độ
    t0 = time.perf_counter()
    for _ in range(1000):
        u = rng.uniform(0.0, 7.2, size=55)
        p_raw = rng.uniform(0.0, 7.2, size=55)
        cap = float(rng.uniform(0.0, 150.0))

        p_euc = project_euclidean_capped_simplex(p_raw, u, cap)
        p_prop = project_proportional(p_raw, u, cap)
        assert float(p_euc.sum()) <= cap + 1e-5
        assert float(p_prop.sum()) <= cap + 1e-5
        assert np.all(p_euc >= -1e-6) and np.all(p_euc <= u + 1e-5)
        assert np.all(p_prop >= -1e-6) and np.all(p_prop <= u + 1e-5)
    ms_per_call = (time.perf_counter() - t0) * 1000.0 / 2000.0

    # 3. Kiểm tra SafetyProjectionLayer wrapper
    layer = SafetyProjectionLayer(mode="euclidean")
    p_safe, l2 = layer.project(np.full(10, 7.2), np.full(10, 7.2), capacity=36.0)
    assert np.isclose(p_safe.sum(), 36.0, atol=1e-4) and l2 > 0.0

    print(
        f"[PASS] test_safety_projection_vs_cvxpy_and_stress "
        f"(max_diff_vs_cvxpy={max_diff:.2e}, avg_time={ms_per_call:.4f} ms/call)"
    )


def test_gymnasium_check_env_and_conservation() -> None:
    caltech_train = ROOT_DIR / "dataset" / "processed" / "caltech_train.csv"
    cfg = EnvConfig(dataset_path=caltech_train, safety_mode="euclidean")
    env = EdgeChargeEnv(cfg)

    # Kiểm tra chuẩn Gymnasium
    check_env(env, skip_render_check=True)

    # Kiểm tra bảo toàn năng lượng (delivered + unmet == requested) và 0% vi phạm trên 20 ngày
    for ep_idx in range(20):
        obs, _ = env.reset(seed=100 + ep_idx, options={"episode_idx": ep_idx})
        done = False
        while not done:
            # Sạc tối đa có thể (ASAP) qua Safety Layer
            action = np.ones(env.n_chargers, dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            assert np.isfinite(reward)
            assert info["excess_kw"] <= 1e-4, f"Vi phạm P_avail dù bật Safety Layer: {info['excess_kw']}"
            done = terminated or truncated

        summary = info["episode_summary"]
        req = summary["total_requested_kwh"]
        deliv = summary["total_delivered_kwh"]
        unmet = summary["total_unmet_kwh"]
        assert abs((deliv + unmet) - req) < 0.05, f"Lệch bảo toàn năng lượng: {deliv}+{unmet} != {req}"
        assert summary["violation_steps"] == 0

    print("[PASS] test_gymnasium_check_env_and_conservation")


def test_real_data_congestion_and_ood_sites() -> None:
    """So sánh nhanh ASAP không an toàn vs có Safety Layer trên Caltech, JPL và Office001."""
    sites = [
        ("caltech_test", ROOT_DIR / "dataset" / "processed" / "caltech_test.csv"),
        ("jpl_ood", ROOT_DIR / "dataset" / "processed" / "jpl_ood.csv"),
        ("office001_ood", ROOT_DIR / "dataset" / "processed" / "office001_ood.csv"),
    ]
    print("\n--- Sanity Rollout (ASAP action=1.0, 20 ngày đầu mỗi site) ---")
    for name, path in sites:
        for mode in ("none", "euclidean"):
            env = EdgeChargeEnv(
                EnvConfig(
                    dataset_path=path,
                    safety_mode=mode,
                    uncertainty=UncertaintyConfig(enable_early_departure=True, enable_background_load=True),
                )
            )
            n_eval = min(20, len(env.episodes))
            viol_steps_total = 0
            peak_excess = 0.0
            sat_list = []
            cost_list = []
            for idx in range(n_eval):
                env.reset(seed=2026 + idx, options={"episode_idx": idx})
                done = False
                while not done:
                    _, _, term, trunc, info = env.step(np.ones(env.n_chargers, dtype=np.float32))
                    done = term or trunc
                s = info["episode_summary"]
                viol_steps_total += s["violation_steps"]
                peak_excess = max(peak_excess, s["peak_excess_kw"])
                sat_list.append(s["satisfaction_pct"])
                cost_list.append(s["total_cost"])

            if mode == "euclidean":
                assert viol_steps_total == 0
            print(
                f"  {name:14s} | N={env.n_chargers:2d} | P_max={env.p_max_kw:6.1f}kW | "
                f"mode={mode:9s} | viol_steps={viol_steps_total:4d} | peak_excess={peak_excess:6.2f}kW | "
                f"sat={np.mean(sat_list):5.1f}% | avg_cost={np.mean(cost_list):9,.0f} VND"
            )
    print("[PASS] test_real_data_congestion_and_ood_sites")


if __name__ == "__main__":
    test_evn_and_sce_tariffs()
    test_safety_projection_vs_cvxpy_and_stress()
    test_gymnasium_check_env_and_conservation()
    test_real_data_congestion_and_ood_sites()
    print("\nALL STEP 2 TESTS PASSED!")
