"""Trích xuất dữ liệu cấp phiên sạc (session-level) từ ACN-Data-Static (.csv.gz).

Đọc trực tiếp các file time-series `.csv.gz` trong `dataset/ACN-Data-Static/time series data/`
bằng đa tiến trình (multiprocessing) và xuất bảng phiên sạc chuẩn ra `dataset/extracted/`.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

NOMINAL_VOLTAGE_KV = 0.208  # 208V chuẩn Level-2 thương mại (ACN-Data / acnportal)

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_ROOT = ROOT_DIR / "dataset" / "ACN-Data-Static" / "time series data"
OUT_DIR = ROOT_DIR / "dataset" / "extracted"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 3 bãi sạc chính tương ứng với Caltech, JPL và Office001 trong ACN-Data
DEFAULT_GARAGES: Dict[str, Tuple[str, str]] = {
    "caltech": ("caltech", "California_Garage_01"),
    "jpl": ("jpl", "Arroyo_Garage_01"),
    "office001": ("office_01", "Parking_Lot_01"),
}

STATION_RE = re.compile(r"^(.*?)-\d{4}-\d{2}-\d{2}T")


def parse_single_gz(file_path_str: str) -> Optional[Dict]:
    """Đọc nhanh 1 file .csv.gz mà không cần pandas để tối ưu tốc độ trên hàng chục nghìn file."""
    path = Path(file_path_str)
    name = path.name
    m = STATION_RE.match(name)
    station_id = m.group(1) if m else name.split(".")[0]
    session_id = name[:-7] if name.endswith(".csv.gz") else path.stem

    first_ts = ""
    last_ts = ""
    done_ts = ""
    max_kwh = 0.0
    max_current = 0.0
    max_power = 0.0
    n_rows = 0

    # Tích phân hình thang dòng điện (Ah) để khôi phục kWh khi cột Energy Delivered bị trống (JPL trước 06/2020)
    prev_epoch: Optional[float] = None
    prev_cur: Optional[float] = None
    integrated_ah = 0.0

    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            header = f.readline()
            if not header:
                return None

            for line in f:
                if not line or line[0] == "\n":
                    continue
                parts = line.rstrip("\r\n").split(",")
                if len(parts) < 6:
                    continue

                ts = parts[0]
                if not ts:
                    continue

                if not first_ts:
                    first_ts = ts
                last_ts = ts
                n_rows += 1

                # Cột 1: Charging Current (A)
                cur_str = parts[1]
                if cur_str:
                    try:
                        cur = float(cur_str)
                        if cur > max_current:
                            max_current = cur
                        if cur > 0.5:
                            done_ts = ts
                        cur_epoch = datetime.datetime.fromisoformat(ts).timestamp()
                        if prev_epoch is not None and prev_cur is not None:
                            dt_h = (cur_epoch - prev_epoch) / 3600.0
                            if 0.0 < dt_h < 1.0:  # bỏ qua khoảng trống mất log quá dài (>1h)
                                integrated_ah += 0.5 * (prev_cur + cur) * dt_h
                        prev_epoch = cur_epoch
                        prev_cur = cur
                    except ValueError:
                        pass

                # Cột 5: Energy Delivered (kWh) — lấy max vì dòng UNPLUGGED cuối cùng có thể về 0.0
                kwh_str = parts[5]
                if kwh_str:
                    try:
                        kwh = float(kwh_str)
                        if kwh > max_kwh:
                            max_kwh = kwh
                    except ValueError:
                        pass

                # Cột 6: Power (kW) (nếu có)
                if len(parts) > 6 and parts[6]:
                    try:
                        pw = float(parts[6])
                        if pw > max_power:
                            max_power = pw
                    except ValueError:
                        pass
    except Exception:
        return None

    if not first_ts or not last_ts:
        return None

    if max_kwh > 0.0:
        final_kwh = max_kwh
        kwh_source = "measured"
    else:
        final_kwh = integrated_ah * NOMINAL_VOLTAGE_KV
        kwh_source = "integrated_208V"

    return {
        "sessionID": session_id,
        "stationID": station_id,
        "connectionTime": first_ts,
        "disconnectTime": last_ts,
        "doneChargingTime": done_ts or last_ts,
        "kWhDelivered": round(final_kwh, 4),
        "kwhSource": kwh_source,
        "maxCurrentA": round(max_current, 2),
        "maxPowerKW": round(max_power, 3) if max_power > 0 else None,
        "nSamples": n_rows,
    }


def extract_site(site_key: str, site_folder: str, garage_folder: str, workers: int) -> Path:
    src_dir = STATIC_ROOT / site_folder / garage_folder
    if not src_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {src_dir}")

    files = sorted(str(p) for p in src_dir.glob("*.csv.gz"))
    print(f"\n[{site_key}] Đang trích xuất {len(files):,} file từ {site_folder}/{garage_folder} (workers={workers})...")
    t0 = time.perf_counter()

    records: List[Dict] = []
    chunksize = max(1, min(200, len(files) // (workers * 4) if workers > 0 else 50))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, rec in enumerate(ex.map(parse_single_gz, files, chunksize=chunksize), 1):
            if rec is not None:
                rec["siteID"] = site_key
                rec["garage"] = garage_folder
                records.append(rec)
            if i % 5000 == 0 or i == len(files):
                elapsed = time.perf_counter() - t0
                print(f"  [{site_key}] {i:,} / {len(files):,} file ({elapsed:.1f}s)")

    df = pd.DataFrame(records)
    out_path = OUT_DIR / f"{site_key}.csv"
    df.to_csv(out_path, index=False)
    elapsed = time.perf_counter() - t0
    print(f"  -> Xong! Lưu {len(df):,} phiên vào {out_path} trong {elapsed:.1f}s")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Trích xuất session-level CSV từ ACN-Data-Static.")
    parser.add_argument(
        "--sites",
        nargs="+",
        default=list(DEFAULT_GARAGES.keys()),
        choices=list(DEFAULT_GARAGES.keys()),
        help="Danh sách site cần trích xuất (mặc định: caltech jpl office001).",
    )
    parser.add_argument("--workers", type=int, default=8, help="Số tiến trình song song.")
    args = parser.parse_args()

    for site_key in args.sites:
        site_folder, garage_folder = DEFAULT_GARAGES[site_key]
        extract_site(site_key, site_folder, garage_folder, workers=args.workers)


if __name__ == "__main__":
    main()

