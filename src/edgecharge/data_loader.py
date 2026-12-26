"""Nạp dữ liệu ACN-Data đã làm sạch (`dataset/processed/*.csv`) thành các tập episode theo ngày.

Mỗi episode dài `n_slots` bước 15 phút (mặc định 96 bước = 24 giờ), bắt đầu từ
`episode_start_hour = 6` (06h00 ngày D -> 06h00 ngày D+1) để các phiên sạc tối/qua đêm
đi liền mạch qua khung cao điểm EVN (17h30–22h30) và thấp điểm đêm (00h00–06h00).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

LOCAL_TZ = "America/Los_Angeles"


@dataclass(frozen=True)
class EVSession:
    """Một phiên sạc xe điện đã lượng tử hóa theo slot 15 phút trong phạm vi 1 episode."""

    session_id: str
    charger_idx: int
    arrival_slot: int            # in [0, n_slots - 1]
    planned_departure_slot: int  # in [arrival_slot + 1, n_slots]
    requested_kwh: float         # Năng lượng mục tiêu cần nạp trong episode (> 0)
    max_power_kw: float          # Giới hạn công suất riêng của trụ (kW)


@dataclass(frozen=True)
class DayEpisode:
    """Tập hợp toàn bộ phiên sạc trong một ngày (episode 24h)."""

    date_str: str                # YYYY-MM-DD (theo ngày bắt đầu episode)
    weekday: int                 # 0=Thứ 2 .. 6=Chủ nhật
    start_hour: int              # Giờ bắt đầu episode (mặc định 6 -> 06:00)
    n_slots: int                 # Số bước 15 phút (mặc định 96)
    n_chargers: int              # Tổng số trụ của bãi sạc
    sessions: Tuple[EVSession, ...]


def load_daily_episodes(
    csv_path: str | Path,
    dt_minutes: int = 15,
    episode_start_hour: int = 6,
    n_slots: int = 96,
    charger_max_kw: float = 7.2,
    min_sessions_per_day: int = 3,
    n_chargers_override: int | None = None,
) -> Tuple[List[DayEpisode], int]:
    """Đọc file CSV đã xử lý và nhóm thành danh sách `DayEpisode` theo thứ tự thời gian.

    Trả về `(episodes, n_chargers)`.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {path}")

    df = pd.read_csv(path)
    if df.empty:
        return [], n_chargers_override or 1

    # Parse timestamp giữ nguyên giờ địa phương (America/Los_Angeles)
    conn = pd.to_datetime(df["conn_local"], utc=True).dt.tz_convert(LOCAL_TZ)
    disc = pd.to_datetime(df["disc_local"], utc=True).dt.tz_convert(LOCAL_TZ)
    kwh = pd.to_numeric(df["kWhDelivered"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    # Ánh xạ stationID cố định sang chỉ số trụ 0..N-1 (sắp xếp theo tên để tái lập)
    station_ids = sorted(df["stationID"].astype(str).unique().tolist())
    station_to_idx: Dict[str, int] = {sid: idx for idx, sid in enumerate(station_ids)}
    n_chargers = n_chargers_override if n_chargers_override is not None else max(len(station_ids), 1)

    dt_hours = dt_minutes / 60.0
    # Dịch thời gian lùi `episode_start_hour` giờ để gom nhóm đúng theo ngày vận hành (06:00 -> 06:00+1d)
    shifted_conn = conn - pd.Timedelta(hours=episode_start_hour)
    op_dates = shifted_conn.dt.date

    df_work = pd.DataFrame(
        {
            "session_id": df["sessionID"].astype(str),
            "station_idx": df["stationID"].astype(str).map(station_to_idx).astype(int) % n_chargers,
            "conn": conn,
            "disc": disc,
            "kwh": kwh,
            "op_date": op_dates,
        }
    ).sort_values("conn")

    episodes: List[DayEpisode] = []

    for op_date, group in df_work.groupby("op_date", sort=True):
        # Mốc bắt đầu episode theo giờ địa phương (dùng UTC làm chuẩn để an toàn khi đổi giờ DST)
        ep_start_local = pd.Timestamp(
            year=op_date.year,
            month=op_date.month,
            day=op_date.day,
            hour=episode_start_hour,
            tz=LOCAL_TZ,
        )
        ep_start_utc = ep_start_local.tz_convert("UTC")

        # Theo dõi lịch chiếm dụng từng trụ để xử lý chồng lấn làm tròn 15 phút (nếu có)
        charger_busy_until = np.zeros(n_chargers, dtype=np.int32)
        day_sessions: List[EVSession] = []

        for row in group.itertuples(index=False):
            arr_min = (row.conn.tz_convert("UTC") - ep_start_utc).total_seconds() / 60.0
            dep_min = (row.disc.tz_convert("UTC") - ep_start_utc).total_seconds() / 60.0

            arr_slot = int(np.floor(arr_min / dt_minutes))
            dep_slot_raw = int(np.ceil(dep_min / dt_minutes))

            if arr_slot < 0:
                arr_slot = 0
            if arr_slot >= n_slots:
                continue

            dep_slot = min(max(dep_slot_raw, arr_slot + 1), n_slots)
            stay_slots = dep_slot - arr_slot
            full_stay_slots = max(dep_slot_raw - arr_slot, 1)

            # Nếu phiên bị cắt ở ranh giới cuối episode (06:00 hôm sau), quy đổi kWh theo tỷ lệ thời gian trong episode
            frac_in_ep = min(1.0, stay_slots / full_stay_slots)
            req_kwh = float(row.kwh) * frac_in_ep

            # Đảm bảo tính khả thi vật lý: không vượt công suất tối đa trụ trong suốt thời gian đỗ
            max_feasible_kwh = charger_max_kw * stay_slots * dt_hours
            req_kwh = min(req_kwh, max_feasible_kwh)
            if req_kwh <= 1e-3:
                continue

            # Chọn trụ vật lý gốc nếu rảnh; nếu bị chồng lấn do làm tròn 15p thì tìm trụ rảnh gần nhất
            c_idx = int(row.station_idx)
            if charger_busy_until[c_idx] > arr_slot:
                free_chargers = np.where(charger_busy_until <= arr_slot)[0]
                if len(free_chargers) == 0:
                    continue
                c_idx = int(free_chargers[0])

            charger_busy_until[c_idx] = dep_slot
            day_sessions.append(
                EVSession(
                    session_id=row.session_id,
                    charger_idx=c_idx,
                    arrival_slot=arr_slot,
                    planned_departure_slot=dep_slot,
                    requested_kwh=round(req_kwh, 4),
                    max_power_kw=charger_max_kw,
                )
            )

        if len(day_sessions) >= min_sessions_per_day:
            episodes.append(
                DayEpisode(
                    date_str=str(op_date),
                    weekday=int(ep_start_local.weekday()),
                    start_hour=episode_start_hour,
                    n_slots=n_slots,
                    n_chargers=n_chargers,
                    sessions=tuple(day_sessions),
                )
            )

    return episodes, n_chargers

