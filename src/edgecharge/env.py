"""Môi trường Gymnasium (Constrained MDP) cho bài toán điều phối sạc xe điện EdgeCharge-RL.

Đặc điểm thiết kế:
  - Bước thời gian: 15 phút (96 bước / episode 24h, mặc định 06h00 -> 06h00 hôm sau).
  - Không gian trạng thái `Dict` tách biệt đặc trưng toàn trạm (`global`) và đặc trưng từng trụ
    (`chargers` kích thước N x 6 + `mask` kích thước N), sẵn sàng cho kiến trúc policy bất biến
    số lượng trụ sạc (Zero-shot OOD: Caltech 55 trụ -> JPL 52 trụ -> Office001 8 trụ).
  - Tích hợp biểu giá điện EVN 3 khung giờ (QĐ 963 & QĐ 2892), nhiễu xe rút sạc sớm (15–45 phút),
    phụ tải nền tòa nhà biến thiên và lớp chiếu an toàn toán học `SafetyProjectionLayer`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from edgecharge.data_loader import DayEpisode, EVSession, load_daily_episodes
from edgecharge.safety import SafetyProjectionLayer
from edgecharge.tariffs import TariffSchedule, get_tariff
from edgecharge.uncertainty import (
    UncertaintyConfig,
    sample_background_load,
    sample_early_departure_slot,
)


@dataclass
class EnvConfig:
    """Cấu hình toàn diện cho môi trường `EdgeChargeEnv`."""

    dataset_path: str | Path
    tariff_name: str = "evn_low_voltage"
    dt_minutes: int = 15
    episode_start_hour: int = 6
    n_slots: int = 96
    charger_max_kw: float = 7.2
    # Nếu p_max_kw=None -> tự động đặt theo tỷ lệ nghẽn transformer_ratio * n_chargers * charger_max_kw
    # Ví dụ: 55 trụ * 7.2 kW * 0.30 ≈ 118.8 kW (tạo áp lực quá tải thực tế khi >16 xe sạc cùng lúc)
    p_max_kw: Optional[float] = None
    transformer_ratio: float = 0.30
    min_sessions_per_day: int = 3
    n_chargers_override: Optional[int] = None

    # Lớp chiếu an toàn: "euclidean" | "proportional" | "none"
    safety_mode: str = "euclidean"

    # Trọng số hàm thưởng (được chuẩn hóa theo đơn giá cao điểm của tariff)
    unmet_penalty_multiplier: float = 4.0      # Phạt mỗi kWh thiếu = 4x giá cao điểm (ưu tiên đủ pin)
    violation_penalty_multiplier: float = 10.0 # Phạt mỗi kWh vượt P_avail (chỉ xảy ra khi safety_mode="none")
    reward_scale: float = 100.0                # Hệ số chia để reward ổn định cho PPO/SAC

    # Bất định thực tế
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)


class EdgeChargeEnv(gym.Env):
    """Môi trường Gymnasium chuẩn hóa cho Constrained MDP điều phối sạc xe điện tại biên."""

    metadata = {"render_modes": []}

    GLOBAL_DIM = 13   # [sin_t, cos_t, is_sun, price_now, lookahead_6h (6), p_avail_norm, rem_kwh_norm, active_frac]
    CHARGER_DIM = 6   # [occupied, rem_kwh_norm, rem_time_norm, urgency, soc_progress, max_rate_norm]

    def __init__(
        self,
        config: EnvConfig,
        episodes: Optional[List[DayEpisode]] = None,
        n_chargers: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.dt_hours = config.dt_minutes / 60.0
        self.tariff: TariffSchedule = get_tariff(config.tariff_name)
        self.safety_layer = SafetyProjectionLayer(mode=config.safety_mode)

        if episodes is not None:
            self.episodes = episodes
            self.n_chargers = n_chargers if n_chargers is not None else episodes[0].n_chargers
        else:
            self.episodes, self.n_chargers = load_daily_episodes(
                csv_path=config.dataset_path,
                dt_minutes=config.dt_minutes,
                episode_start_hour=config.episode_start_hour,
                n_slots=config.n_slots,
                charger_max_kw=config.charger_max_kw,
                min_sessions_per_day=config.min_sessions_per_day,
                n_chargers_override=config.n_chargers_override,
            )

        if not self.episodes:
            raise ValueError(f"Không có episode hợp lệ nào từ {config.dataset_path}")

        if config.p_max_kw is not None:
            self.p_max_kw = float(config.p_max_kw)
        else:
            self.p_max_kw = round(config.transformer_ratio * self.n_chargers * config.charger_max_kw, 2)

        # Không gian quan sát Dict (hỗ trợ cả SB3 MultiInputPolicy & mạng Set/Attention bất biến số trụ)
        self.observation_space = spaces.Dict(
            {
                "global": spaces.Box(low=-1.0, high=10.0, shape=(self.GLOBAL_DIM,), dtype=np.float32),
                "chargers": spaces.Box(
                    low=0.0,
                    high=10.0,
                    shape=(self.n_chargers, self.CHARGER_DIM),
                    dtype=np.float32,
                ),
                "mask": spaces.Box(low=0.0, high=1.0, shape=(self.n_chargers,), dtype=np.float32),
            }
        )
        # Hành động: tỷ lệ công suất mong muốn a_i in [0, 1] cho từng trụ (0 -> 0 kW, 1 -> p_max trụ)
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.n_chargers,),
            dtype=np.float32,
        )

        # Trạng thái nội bộ của episode hiện tại
        self._ep: DayEpisode = self.episodes[0]
        self._ep_idx: int = 0
        self._t: int = 0
        self._prices: np.ndarray = np.zeros(config.n_slots, dtype=np.float32)
        self._bg_load: np.ndarray = np.zeros(config.n_slots, dtype=np.float32)
        self._arrivals_by_slot: Dict[int, List[Tuple[EVSession, int]]] = {}

        # Trạng thái từng trụ tại bước hiện tại
        self._occupied = np.zeros(self.n_chargers, dtype=bool)
        self._req_kwh = np.zeros(self.n_chargers, dtype=np.float32)
        self._rem_kwh = np.zeros(self.n_chargers, dtype=np.float32)
        self._planned_dep = np.zeros(self.n_chargers, dtype=np.int32)
        self._actual_dep = np.zeros(self.n_chargers, dtype=np.int32)
        self._charger_pmax = np.full(self.n_chargers, config.charger_max_kw, dtype=np.float32)

        # Bộ đếm thống kê episode
        self._reset_metrics()

    def _reset_metrics(self) -> None:
        self._total_cost = 0.0
        self._total_delivered_kwh = 0.0
        self._total_requested_kwh = 0.0
        self._total_unmet_kwh = 0.0
        self._violation_steps = 0
        self._total_violation_kwh = 0.0
        self._peak_excess_kw = 0.0
        self._proj_l2_sum = 0.0
        self._early_departures = 0
        self._departed_sessions = 0
        self._peak_slot_kwh = 0.0
        self._offpeak_slot_kwh = 0.0

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)

        if options and "episode_idx" in options:
            self._ep_idx = int(options["episode_idx"]) % len(self.episodes)
        else:
            self._ep_idx = int(self.np_random.integers(0, len(self.episodes)))

        self._ep = self.episodes[self._ep_idx]
        self._t = 0
        self._reset_metrics()

        # Sinh biểu giá và phụ tải nền cho toàn bộ episode
        self._prices = self.tariff.episode_price_curve(
            start_weekday=self._ep.weekday,
            start_hour=self._ep.start_hour,
            n_slots=self._ep.n_slots,
            dt_minutes=self.config.dt_minutes,
        )
        self._bg_load = sample_background_load(
            n_slots=self._ep.n_slots,
            p_max_kw=self.p_max_kw,
            start_hour=self._ep.start_hour,
            weekday=self._ep.weekday,
            rng=self.np_random,
            cfg=self.config.uncertainty,
            dt_minutes=self.config.dt_minutes,
        )

        # Lập lịch xe đến và lấy mẫu giờ rời thực tế (có thể rút sớm bất ngờ)
        self._arrivals_by_slot = {}
        for sess in self._ep.sessions:
            actual_dep = sample_early_departure_slot(
                arrival_slot=sess.arrival_slot,
                planned_departure_slot=sess.planned_departure_slot,
                rng=self.np_random,
                cfg=self.config.uncertainty,
            )
            if actual_dep < sess.planned_departure_slot:
                self._early_departures += 1
            self._arrivals_by_slot.setdefault(sess.arrival_slot, []).append((sess, actual_dep))
            self._total_requested_kwh += sess.requested_kwh

        # Xóa trạng thái trụ và nạp các xe đến ở slot 0
        self._occupied.fill(False)
        self._req_kwh.fill(0.0)
        self._rem_kwh.fill(0.0)
        self._planned_dep.fill(0)
        self._actual_dep.fill(0)
        self._charger_pmax.fill(self.config.charger_max_kw)
        self._process_arrivals(0)

        obs = self._get_obs()
        info = {
            "episode_idx": self._ep_idx,
            "date": self._ep.date_str,
            "weekday": self._ep.weekday,
            "n_sessions": len(self._ep.sessions),
            "p_max_kw": self.p_max_kw,
        }
        return obs, info

    def _process_arrivals(self, slot: int) -> None:
        for sess, actual_dep in self._arrivals_by_slot.get(slot, []):
            c = sess.charger_idx
            self._occupied[c] = True
            self._req_kwh[c] = sess.requested_kwh
            self._rem_kwh[c] = sess.requested_kwh
            self._planned_dep[c] = sess.planned_departure_slot
            self._actual_dep[c] = actual_dep
            self._charger_pmax[c] = sess.max_power_kw

    def _process_departures(self, slot: int) -> float:
        """Xử lý xe rời bãi tại mốc `slot` và trả về tổng kWh còn thiếu (unmet energy)."""
        step_unmet = 0.0
        leaving = self._occupied & (self._actual_dep <= slot)
        if np.any(leaving):
            step_unmet = float(self._rem_kwh[leaving].sum())
            self._departed_sessions += int(leaving.sum())
            self._occupied[leaving] = False
            self._req_kwh[leaving] = 0.0
            self._rem_kwh[leaving] = 0.0
            self._planned_dep[leaving] = 0
            self._actual_dep[leaving] = 0
        return step_unmet

    @property
    def current_p_avail_kw(self) -> float:
        idx = min(self._t, self._ep.n_slots - 1)
        return max(0.0, self.p_max_kw - float(self._bg_load[idx]))

    @property
    def current_price(self) -> float:
        idx = min(self._t, self._ep.n_slots - 1)
        return float(self._prices[idx])

    def get_charger_upper_bounds(self) -> np.ndarray:
        """Giới hạn công suất vật lý u_i = min(p_max_i, rem_kwh_i / dt) cho từng trụ."""
        active = self._occupied & (self._rem_kwh > 1e-5)
        u = np.where(active, np.minimum(self._charger_pmax, self._rem_kwh / self.dt_hours), 0.0)
        return u.astype(np.float32)

    def _get_obs(self) -> Dict[str, np.ndarray]:
        t = min(self._t, self._ep.n_slots - 1)
        total_hours = self._ep.start_hour + t * self.dt_hours
        hour_in_day = total_hours % 24.0
        wd = (self._ep.weekday + int(total_hours // 24)) % 7

        angle = 2.0 * np.pi * hour_in_day / 24.0
        p_avail = self.current_p_avail_kw
        price_now = self.current_price
        lookahead = self.tariff.lookahead_hourly_prices(
            start_weekday=self._ep.weekday,
            start_hour=self._ep.start_hour,
            current_slot=t,
            n_future_hours=6,
            dt_minutes=self.config.dt_minutes,
        )

        active = self._occupied & (self._rem_kwh > 1e-5)
        total_rem_kwh = float(self._rem_kwh[active].sum())
        max_station_kwh_ref = max(self.p_max_kw * 4.0, 1.0)

        global_feat = np.array(
            [
                np.sin(angle),
                np.cos(angle),
                1.0 if wd == 6 else 0.0,
                price_now / self.tariff.max_price,
                *lookahead.tolist(),
                np.clip(p_avail / max(self.p_max_kw, 1e-6), 0.0, 1.0),
                np.clip(total_rem_kwh / max_station_kwh_ref, 0.0, 10.0),
                float(active.sum()) / max(self.n_chargers, 1),
            ],
            dtype=np.float32,
        )

        # Đặc trưng từng trụ (chuẩn hóa, bất biến theo thứ tự trụ)
        chargers_feat = np.zeros((self.n_chargers, self.CHARGER_DIM), dtype=np.float32)
        if np.any(active):
            idx = np.where(active)[0]
            rem_e = self._rem_kwh[idx]
            req_e = np.maximum(self._req_kwh[idx], 1e-5)
            # Agent chỉ được quan sát giờ rời DỰ KIẾN (planned_dep), KHÔNG biết trước việc rút sớm!
            rem_slots = np.maximum(self._planned_dep[idx] - self._t, 1).astype(np.float32)
            rem_hours = rem_slots * self.dt_hours
            max_deliverable = np.maximum(rem_hours * self._charger_pmax[idx], 1e-5)
            urgency = np.clip(rem_e / max_deliverable, 0.0, 5.0)
            soc_prog = np.clip(1.0 - rem_e / req_e, 0.0, 1.0)

            chargers_feat[idx, 0] = 1.0
            chargers_feat[idx, 1] = np.clip(rem_e / 50.0, 0.0, 5.0)
            chargers_feat[idx, 2] = np.clip(rem_hours / 12.0, 0.0, 4.0)
            chargers_feat[idx, 3] = urgency
            chargers_feat[idx, 4] = soc_prog
            chargers_feat[idx, 5] = np.clip(self._charger_pmax[idx] / 22.0, 0.0, 1.0)

        mask = active.astype(np.float32)
        return {
            "global": global_feat,
            "chargers": chargers_feat,
            "mask": mask,
        }

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(self.n_chargers), 0.0, 1.0)

        upper_bounds = self.get_charger_upper_bounds()
        p_raw = act * self._charger_pmax
        p_avail = self.current_p_avail_kw
        price_now = self.current_price

        # Đi qua lớp chiếu an toàn (hoặc không chiếu nếu safety_mode == "none")
        p_safe, proj_l2 = self.safety_layer.project(p_raw, upper_bounds, p_avail)

        # Kiểm tra ràng buộc máy biến áp (để đo cost cho CMDP & Unsafe RL)
        total_power_kw = float(p_safe.sum())
        excess_kw = max(0.0, total_power_kw - p_avail)
        if excess_kw > 1e-4:
            self._violation_steps += 1
            self._total_violation_kwh += excess_kw * self.dt_hours
            self._peak_excess_kw = max(self._peak_excess_kw, excess_kw)

        # Cập nhật năng lượng đã sạc & tiền điện
        delivered_vec = p_safe * self.dt_hours
        step_delivered_kwh = float(delivered_vec.sum())
        step_cost = step_delivered_kwh * price_now

        self._rem_kwh = np.maximum(0.0, self._rem_kwh - delivered_vec)
        self._total_delivered_kwh += step_delivered_kwh
        self._total_cost += step_cost
        self._proj_l2_sum += proj_l2

        # Theo dõi sản lượng sạc trong khung cao điểm / thấp điểm
        total_h = self._ep.start_hour + self._t * self.dt_hours
        tier = self.tariff.tier_at(total_h % 24.0, (self._ep.weekday + int(total_h // 24)) % 7)
        if tier == "peak":
            self._peak_slot_kwh += step_delivered_kwh
        elif tier == "off_peak":
            self._offpeak_slot_kwh += step_delivered_kwh

        # Chuyển sang bước t + 1: xử lý xe rời bãi (ghi nhận unmet) và xe mới đến
        self._t += 1
        step_unmet_kwh = self._process_departures(self._t)
        self._total_unmet_kwh += step_unmet_kwh

        terminated = self._t >= self._ep.n_slots
        if terminated:
            # Đảm bảo tính cả unmet cho các xe rời đúng mốc cuối episode
            extra_unmet = self._process_departures(self._ep.n_slots + 1)
            step_unmet_kwh += extra_unmet
            self._total_unmet_kwh += extra_unmet
        else:
            self._process_arrivals(self._t)

        # Hàm thưởng chuẩn hóa theo max_price để nhất quán giữa VND (EVN) và USD (SCE)
        p_ref = max(self.tariff.max_price, 1e-6)
        energy_term = step_cost / p_ref
        unmet_term = self.config.unmet_penalty_multiplier * step_unmet_kwh
        viol_term = self.config.violation_penalty_multiplier * (excess_kw * self.dt_hours)
        reward = float(-(energy_term + unmet_term + viol_term) / self.config.reward_scale)

        info: Dict[str, Any] = {
            "step": self._t,
            "total_power_kw": total_power_kw,
            "p_avail_kw": p_avail,
            "excess_kw": excess_kw,
            "cost_violation": excess_kw,  # Tín hiệu Cost c_t cho Constrained MDP
            "step_cost": step_cost,
            "step_delivered_kwh": step_delivered_kwh,
            "step_unmet_kwh": step_unmet_kwh,
            "proj_l2": proj_l2,
        }

        if terminated:
            req = max(self._total_requested_kwh, 1e-6)
            sat_pct = 100.0 * max(0.0, 1.0 - self._total_unmet_kwh / req)
            deliv = max(self._total_delivered_kwh, 1e-6)
            info["episode_summary"] = {
                "date": self._ep.date_str,
                "n_sessions": len(self._ep.sessions),
                "early_departures": self._early_departures,
                "total_cost": round(self._total_cost, 2),
                "currency": self.tariff.currency,
                "total_requested_kwh": round(self._total_requested_kwh, 3),
                "total_delivered_kwh": round(self._total_delivered_kwh, 3),
                "total_unmet_kwh": round(self._total_unmet_kwh, 3),
                "satisfaction_pct": round(sat_pct, 2),
                "violation_steps": self._violation_steps,
                "violation_rate_pct": round(100.0 * self._violation_steps / self._ep.n_slots, 2),
                "total_violation_kwh": round(self._total_violation_kwh, 4),
                "peak_excess_kw": round(self._peak_excess_kw, 4),
                "peak_energy_share_pct": round(100.0 * self._peak_slot_kwh / deliv, 2),
                "offpeak_energy_share_pct": round(100.0 * self._offpeak_slot_kwh / deliv, 2),
                "mean_proj_l2": round(self._proj_l2_sum / self._ep.n_slots, 4),
            }

        obs = self._get_obs()
        return obs, reward, terminated, False, info

