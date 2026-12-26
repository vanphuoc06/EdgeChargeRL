"""Biểu giá điện theo khung giờ (Tariff Config) cho EdgeCharge-RL.

Mặc định: Biểu giá bán lẻ điện riêng cho sạc xe điện tại Việt Nam (EVN, áp dụng từ 01/11/2026)
theo QĐ 963/QĐ-BCT (khung giờ) và QĐ 2892/QĐ-BCT (đơn giá chưa VAT):
  - Thấp điểm  (00h00–06h00 hằng ngày):             1.620 đ/kWh (hạ áp) | 1.534 đ/kWh (trung áp+)
  - Bình thường (06h00–17h30, 22h30–24h00 T2–T7;
                 06h00–24h00 Chủ nhật):             2.700 đ/kWh (hạ áp) | 2.549 đ/kWh (trung áp+)
  - Cao điểm   (17h30–22h30 T2–T7; CN không có):    4.212 đ/kWh (hạ áp) | 3.758 đ/kWh (trung áp+)

Hỗ trợ mở rộng: SCE TOU-EV (California) cho Cross-tariff Benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class TariffSchedule:
    """Cấu hình biểu giá điện theo khung giờ với độ phân giải 15 phút (96 slot/ngày)."""

    name: str
    currency: str
    off_peak_price: float
    normal_price: float
    peak_price: float
    kind: str = "evn"  # "evn" hoặc "sce_tou_ev"

    @property
    def max_price(self) -> float:
        return max(self.off_peak_price, self.normal_price, self.peak_price)

    @property
    def min_price(self) -> float:
        return min(self.off_peak_price, self.normal_price, self.peak_price)

    def price_at(self, hour_float: float, weekday: int) -> float:
        """Trả về đơn giá điện (currency/kWh) tại giờ `hour_float` in [0, 24) và `weekday` (0=T2..6=CN)."""
        h = hour_float % 24.0
        wd = weekday % 7

        if self.kind == "evn":
            # Thấp điểm: 00:00 – 06:00 hằng ngày
            if h < 6.0:
                return self.off_peak_price
            # Cao điểm: 17:30 – 22:30 từ Thứ 2 (0) đến Thứ 7 (5); Chủ nhật (6) không có cao điểm
            if wd < 6 and 17.5 <= h < 22.5:
                return self.peak_price
            return self.normal_price

        if self.kind == "sce_tou_ev":
            # SCE Commercial EV TOU-EV (California):
            # Cao điểm: 16:00 – 21:00; Siêu thấp điểm ban ngày (điện mặt trời): 08:00 – 16:00;
            # Thấp điểm/bình thường: các giờ còn lại.
            if 16.0 <= h < 21.0:
                return self.peak_price
            if 8.0 <= h < 16.0:
                return self.off_peak_price
            return self.normal_price

        raise ValueError(f"Unsupported tariff kind: {self.kind}")

    def tier_at(self, hour_float: float, weekday: int) -> str:
        """Trả về nhãn khung giờ: 'off_peak', 'normal', hoặc 'peak'."""
        p = self.price_at(hour_float, weekday)
        if np.isclose(p, self.peak_price):
            return "peak"
        if np.isclose(p, self.off_peak_price):
            return "off_peak"
        return "normal"

    def episode_price_curve(
        self,
        start_weekday: int,
        start_hour: int = 6,
        n_slots: int = 96,
        dt_minutes: int = 15,
    ) -> np.ndarray:
        """Sinh mảng giá điện dài `n_slots` cho một episode bắt đầu từ `(start_weekday, start_hour)`."""
        prices = np.empty(n_slots, dtype=np.float32)
        for t in range(n_slots):
            total_hours = start_hour + (t * dt_minutes) / 60.0
            day_offset = int(total_hours // 24)
            hour_in_day = total_hours % 24.0
            wd = (start_weekday + day_offset) % 7
            prices[t] = self.price_at(hour_in_day, wd)
        return prices

    def lookahead_hourly_prices(
        self,
        start_weekday: int,
        start_hour: int,
        current_slot: int,
        n_future_hours: int = 6,
        dt_minutes: int = 15,
    ) -> np.ndarray:
        """Trả về vector giá trung bình từng giờ trong `n_future_hours` giờ tiếp theo (đã chuẩn hóa [0, 1])."""
        slots_per_hour = max(1, 60 // dt_minutes)
        out = np.empty(n_future_hours, dtype=np.float32)
        for h_idx in range(n_future_hours):
            acc = 0.0
            for s in range(slots_per_hour):
                slot = current_slot + h_idx * slots_per_hour + s
                total_hours = start_hour + (slot * dt_minutes) / 60.0
                day_offset = int(total_hours // 24)
                wd = (start_weekday + day_offset) % 7
                acc += self.price_at(total_hours % 24.0, wd)
            out[h_idx] = (acc / slots_per_hour) / self.max_price
        return out


TARIFF_REGISTRY: Dict[str, TariffSchedule] = {
    # Biểu giá sạc EV riêng của EVN (01/11/2026) — Hạ áp (≤ 1 kV), đơn vị VND/kWh
    "evn_low_voltage": TariffSchedule(
        name="evn_low_voltage",
        currency="VND",
        off_peak_price=1620.0,
        normal_price=2700.0,
        peak_price=4212.0,
        kind="evn",
    ),
    # Biểu giá sạc EV riêng của EVN (01/11/2026) — Trung áp trở lên (> 1 kV), đơn vị VND/kWh
    "evn_medium_voltage": TariffSchedule(
        name="evn_medium_voltage",
        currency="VND",
        off_peak_price=1534.0,
        normal_price=2549.0,
        peak_price=3758.0,
        kind="evn",
    ),
    # Cross-tariff Benchmark: SCE Commercial EV TOU-EV (California), đơn vị USD/kWh
    "sce_tou_ev": TariffSchedule(
        name="sce_tou_ev",
        currency="USD",
        off_peak_price=0.15,
        normal_price=0.22,
        peak_price=0.38,
        kind="sce_tou_ev",
    ),
}


def get_tariff(name: str = "evn_low_voltage") -> TariffSchedule:
    """Lấy đối tượng TariffSchedule theo tên đã đăng ký."""
    if name not in TARIFF_REGISTRY:
        available = ", ".join(sorted(TARIFF_REGISTRY.keys()))
        raise KeyError(f"Unknown tariff '{name}'. Available: {available}")
    return TARIFF_REGISTRY[name]

