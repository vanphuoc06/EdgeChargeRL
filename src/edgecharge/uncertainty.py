"""Mô hình hóa bất định thực tế cho EdgeCharge-RL:
1. Xe rút sạc sớm bất ngờ (Early Departure: 15–45 phút trước giờ rời dự kiến).
2. Phụ tải nền tòa nhà/kho biến thiên theo thời gian trong ngày + nhiễu AR(1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class UncertaintyConfig:
    """Cấu hình các nguồn nhiễu thực tế trong môi trường mô phỏng."""

    # Nhiễu rút sạc sớm (1–3 slot = 15–45 phút với dt=15 phút)
    enable_early_departure: bool = True
    early_departure_prob: float = 0.25
    early_departure_min_slots: int = 1
    early_departure_max_slots: int = 3

    # Phụ tải nền tòa nhà chiếm một phần công suất máy biến áp P_max
    enable_background_load: bool = True
    bg_load_base_frac: float = 0.10       # Tải nền tối thiểu ban đêm (~10% P_max)
    bg_load_peak_frac: float = 0.25       # Tăng thêm vào giờ hành chính/chiều tối (~25% P_max)
    bg_load_noise_std_frac: float = 0.04  # Biên độ nhiễu đột biến AR(1)
    bg_load_ar_coef: float = 0.70         # Tự tương quan theo thời gian
    bg_load_max_frac: float = 0.55        # Giới hạn trên để bãi sạc luôn còn tối thiểu 45% P_max


def sample_early_departure_slot(
    arrival_slot: int,
    planned_departure_slot: int,
    rng: np.random.Generator,
    cfg: UncertaintyConfig,
) -> int:
    """Lấy mẫu giờ rời thực tế (có thể rút sớm 15–45 phút so với dự kiến)."""
    if not cfg.enable_early_departure or cfg.early_departure_prob <= 0.0:
        return planned_departure_slot

    stay_slots = planned_departure_slot - arrival_slot
    if stay_slots <= 1:
        return planned_departure_slot

    if rng.random() >= cfg.early_departure_prob:
        return planned_departure_slot

    shift = int(rng.integers(cfg.early_departure_min_slots, cfg.early_departure_max_slots + 1))
    return max(arrival_slot + 1, planned_departure_slot - shift)


def sample_background_load(
    n_slots: int,
    p_max_kw: float,
    start_hour: int,
    weekday: int,
    rng: np.random.Generator,
    cfg: UncertaintyConfig,
    dt_minutes: int = 15,
) -> np.ndarray:
    """Sinh chuỗi phụ tải nền P_bg(t) (kW) cho 1 episode (độ dài `n_slots`).

    Đường cong nền phản ánh tải tòa nhà/kho thực tế:
      - Thấp vào đêm khuya (00h–06h)
      - Tăng dần trong giờ làm việc (08h–17h) và có đỉnh phụ chiều tối (18h–21h)
      - Giảm nhẹ vào cuối tuần (Thứ 7 / Chủ nhật)
      - Cộng thêm nhiễu tự tương quan AR(1) mô phỏng tải đột biến (điều hòa, thang máy, thiết bị kho).
    """
    if not cfg.enable_background_load or p_max_kw <= 0.0:
        return np.zeros(n_slots, dtype=np.float32)

    base_curve = np.empty(n_slots, dtype=np.float64)
    for t in range(n_slots):
        total_h = start_hour + (t * dt_minutes) / 60.0
        h = total_h % 24.0
        wd = (weekday + int(total_h // 24)) % 7
        weekend_scale = 0.65 if wd >= 5 else 1.0

        # Hai đỉnh mềm: giờ làm việc (13h30) và cao điểm sinh hoạt chiều tối (19h30)
        day_bump = np.exp(-0.5 * ((h - 13.5) / 3.5) ** 2)
        eve_bump = 0.75 * np.exp(-0.5 * ((h - 19.5) / 2.2) ** 2)
        profile = np.clip(day_bump + eve_bump, 0.0, 1.2)
        base_curve[t] = (cfg.bg_load_base_frac + cfg.bg_load_peak_frac * weekend_scale * profile) * p_max_kw

    # Nhiễu AR(1)
    noise = np.zeros(n_slots, dtype=np.float64)
    sigma = cfg.bg_load_noise_std_frac * p_max_kw
    innov_std = sigma * np.sqrt(max(1.0 - cfg.bg_load_ar_coef ** 2, 1e-6))
    for t in range(n_slots):
        prev = noise[t - 1] if t > 0 else 0.0
        noise[t] = cfg.bg_load_ar_coef * prev + rng.normal(0.0, innov_std)

    load = np.clip(base_curve + noise, 0.0, cfg.bg_load_max_frac * p_max_kw)
    return load.astype(np.float32)

