"""EDA & Chronological Split cho ACN-Data (EdgeCharge-RL).

Chức năng:
1. Kiểm tra schema, giá trị thiếu và bất thường cho các file JSON trong dataset/.
2. Chuyển đổi thời gian từ GMT sang giờ địa phương (America/Los_Angeles).
3. Phân tích phân bố giờ đến–đi, thời lượng đỗ, độ linh hoạt (laxity), công suất,
   số xe cắm đồng thời tối đa và tỷ lệ rơi vào các khung giờ biểu giá điện EVN
   (QĐ 963/QĐ-BCT & QĐ 2892/QĐ-BCT: Cao điểm 17h30–22h30 T2–T7, Thấp điểm 00h00–06h00).
4. Chia tập Caltech theo thứ tự thời gian (chronological split theo mốc ngày: 70/15/15)
   và xuất dữ liệu sạch ra dataset/processed/ + biểu đồ ra reports/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "dataset"
EXTRACTED_DIR = DATA_DIR / "extracted"
PROCESSED_DIR = DATA_DIR / "processed"
FIG_DIR = ROOT_DIR / "reports" / "figures"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SITES = ["caltech", "jpl", "office001"]
LOCAL_TZ = "America/Los_Angeles"
COVID_CUTOFF = "2020-03-16"  # California bắt đầu phong tỏa COVID-19 (giữ giai đoạn sau làm tập low-demand riêng)


def classify_evn_tier(ts: pd.Timestamp) -> str:
    """Phân loại khung giờ biểu giá sạc EV của EVN (QĐ 963/QĐ-BCT).

    - Thấp điểm: 00:00–06:00 hằng ngày.
    - Cao điểm: 17:30–22:30 từ Thứ 2 đến Thứ 7 (weekday 0..5). Chủ nhật không có cao điểm.
    - Bình thường: các khung giờ còn lại.
    """
    hour_float = ts.hour + ts.minute / 60.0
    if hour_float < 6.0:
        return "off_peak"
    if ts.weekday() < 6 and 17.5 <= hour_float < 22.5:
        return "peak"
    return "normal"


def compute_slot_overlaps(df: pd.DataFrame) -> Dict[str, float]:
    """Tính tỷ lệ phiên và tỷ lệ tổng thời gian đỗ (theo slot 15 phút) rơi vào từng khung EVN."""
    tier_slots = {"off_peak": 0, "normal": 0, "peak": 0}
    sessions_touch_peak = 0
    sessions_touch_offpeak = 0
    sessions_overnight = 0

    for conn, disc in zip(df["conn_local"], df["disc_local"]):
        if disc <= conn:
            continue
        # Lấy mẫu theo từng bước 15 phút trong UTC (tránh lỗi đổi giờ DST) rồi chuyển sang giờ địa phương
        start_utc = conn.tz_convert("UTC").floor("15min")
        end_utc = disc.tz_convert("UTC").ceil("15min")
        slots = pd.date_range(start_utc, end_utc, freq="15min", inclusive="left").tz_convert(LOCAL_TZ)
        if len(slots) == 0:
            slots = pd.DatetimeIndex([start_utc]).tz_convert(LOCAL_TZ)

        tiers = [classify_evn_tier(s) for s in slots]
        has_peak = False
        has_offpeak = False
        for t in tiers:
            tier_slots[t] += 1
            if t == "peak":
                has_peak = True
            elif t == "off_peak":
                has_offpeak = True

        if has_peak:
            sessions_touch_peak += 1
        if has_offpeak:
            sessions_touch_offpeak += 1
        if disc.date() > conn.date():
            sessions_overnight += 1

    total_slots = max(sum(tier_slots.values()), 1)
    n = max(len(df), 1)
    return {
        "pct_sessions_touch_peak": 100.0 * sessions_touch_peak / n,
        "pct_sessions_touch_offpeak": 100.0 * sessions_touch_offpeak / n,
        "pct_sessions_overnight": 100.0 * sessions_overnight / n,
        "pct_parking_time_offpeak": 100.0 * tier_slots["off_peak"] / total_slots,
        "pct_parking_time_normal": 100.0 * tier_slots["normal"] / total_slots,
        "pct_parking_time_peak": 100.0 * tier_slots["peak"] / total_slots,
    }


def compute_max_concurrent_evs(df: pd.DataFrame) -> Tuple[int, float]:
    """Tính số xe cắm đồng thời tối đa và phân vị 95% (theo sự kiện đến/đi)."""
    events: List[Tuple[pd.Timestamp, int]] = []
    for conn, disc in zip(df["conn_local"], df["disc_local"]):
        events.append((conn, 1))
        events.append((disc, -1))
    if not events:
        return 0, 0.0
    events.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    counts = []
    for _, delta in events:
        cur += delta
        counts.append(cur)
    arr = np.array(counts)
    return int(arr.max()), float(np.percentile(arr, 95))


def load_and_clean_site(site: str) -> Tuple[pd.DataFrame, Dict]:
    """Đọc dữ liệu phiên sạc (ưu tiên CSV trích từ ACN-Data-Static, dự phòng JSON API)."""
    csv_path = EXTRACTED_DIR / f"{site}.csv"
    json_path = DATA_DIR / f"{site}.json"
    if csv_path.exists():
        df_raw = pd.read_csv(csv_path)
        source_file = str(csv_path.relative_to(ROOT_DIR))
        use_iso = True
    elif json_path.exists():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        df_raw = pd.DataFrame(raw)
        source_file = str(json_path.relative_to(ROOT_DIR))
        use_iso = False
    else:
        raise FileNotFoundError(f"Không tìm thấy dữ liệu cho site {site}")

    stats: Dict = {
        "site": site,
        "source": source_file,
        "raw_rows": len(df_raw),
        "columns": list(df_raw.columns),
        "missing_counts": {col: int(df_raw[col].isna().sum()) for col in df_raw.columns},
    }

    # Parse timestamp (UTC) và chuyển sang giờ địa phương (America/Los_Angeles)
    for src, dst in [
        ("connectionTime", "conn_local"),
        ("disconnectTime", "disc_local"),
        ("doneChargingTime", "done_local"),
    ]:
        if use_iso:
            dt_utc = pd.to_datetime(df_raw[src], format="ISO8601", utc=True, errors="coerce")
        else:
            dt_utc = pd.to_datetime(df_raw[src], format="%a, %d %b %Y %H:%M:%S %Z", utc=True, errors="coerce")
        df_raw[dst] = dt_utc.dt.tz_convert(LOCAL_TZ)

    df_raw["kWhDelivered"] = pd.to_numeric(df_raw["kWhDelivered"], errors="coerce")
    df_raw["duration_h"] = (df_raw["disc_local"] - df_raw["conn_local"]).dt.total_seconds() / 3600.0
    df_raw["charging_h"] = (df_raw["done_local"] - df_raw["conn_local"]).dt.total_seconds() / 3600.0
    df_raw["laxity_h"] = (df_raw["disc_local"] - df_raw["done_local"]).dt.total_seconds() / 3600.0

    # Đếm các trường hợp bất thường trước khi lọc
    invalid_time = df_raw["conn_local"].isna() | df_raw["disc_local"].isna() | (df_raw["duration_h"] <= 0)
    non_pos_kwh = df_raw["kWhDelivered"].isna() | (df_raw["kWhDelivered"] <= 0)
    too_short = df_raw["duration_h"] < (5.0 / 60.0)  # < 5 phút
    too_long = df_raw["duration_h"] > 48.0  # > 48 giờ

    stats["anomalies"] = {
        "invalid_time_or_nonpos_duration": int(invalid_time.sum()),
        "non_positive_kwh": int(non_pos_kwh.sum()),
        "duration_lt_5min": int(too_short.sum()),
        "duration_gt_48h": int(too_long.sum()),
    }

    valid_mask = (~invalid_time) & (~non_pos_kwh) & (~too_short) & (~too_long)
    df = df_raw.loc[valid_mask].copy().sort_values("conn_local").reset_index(drop=True)

    # Phân loại khung giờ EVN theo giờ đến và giờ đi
    df["arr_hour"] = df["conn_local"].dt.hour + df["conn_local"].dt.minute / 60.0
    df["dep_hour"] = df["disc_local"].dt.hour + df["disc_local"].dt.minute / 60.0
    df["arr_tier"] = df["conn_local"].apply(classify_evn_tier)
    df["dep_tier"] = df["disc_local"].apply(classify_evn_tier)
    df["avg_power_kw"] = np.where(
        df["charging_h"] > 0.05,
        df["kWhDelivered"] / df["charging_h"],
        df["kWhDelivered"] / df["duration_h"],
    )

    stats["clean_rows"] = len(df)
    stats["date_min"] = str(df["conn_local"].min())
    stats["date_max"] = str(df["conn_local"].max())
    stats["unique_spaces"] = int(df["spaceID"].nunique()) if "spaceID" in df else 0
    stats["unique_stations"] = int(df["stationID"].nunique()) if "stationID" in df else 0
    stats["unique_users"] = int(df["userID"].dropna().nunique()) if "userID" in df else 0

    max_conc, p95_conc = compute_max_concurrent_evs(df)
    stats["max_concurrent_evs"] = max_conc
    stats["p95_concurrent_evs"] = round(p95_conc, 1)

    stats["kwh_summary"] = {
        "mean": round(float(df["kWhDelivered"].mean()), 2),
        "median": round(float(df["kWhDelivered"].median()), 2),
        "p90": round(float(df["kWhDelivered"].quantile(0.90)), 2),
        "max": round(float(df["kWhDelivered"].max()), 2),
    }
    stats["duration_h_summary"] = {
        "mean": round(float(df["duration_h"].mean()), 2),
        "median": round(float(df["duration_h"].median()), 2),
        "p90": round(float(df["duration_h"].quantile(0.90)), 2),
    }
    valid_laxity = df["laxity_h"].dropna()
    valid_laxity = valid_laxity[valid_laxity >= 0]
    stats["laxity_h_summary"] = {
        "mean": round(float(valid_laxity.mean()), 2) if len(valid_laxity) else None,
        "median": round(float(valid_laxity.median()), 2) if len(valid_laxity) else None,
        "pct_has_slack_gt_1h": round(float(100.0 * (valid_laxity > 1.0).mean()), 1) if len(valid_laxity) else None,
    }

    for col, key in [("arr_tier", "arrival_tier_pct"), ("dep_tier", "departure_tier_pct")]:
        vc = df[col].value_counts(normalize=True) * 100.0
        stats[key] = {
            "off_peak (00:00-06:00)": round(float(vc.get("off_peak", 0.0)), 2),
            "normal": round(float(vc.get("normal", 0.0)), 2),
            "peak (17:30-22:30 T2-T7)": round(float(vc.get("peak", 0.0)), 2),
        }

    stats["evn_overlap"] = {k: round(v, 2) for k, v in compute_slot_overlaps(df).items()}
    return df, stats


def plot_site_eda(df: pd.DataFrame, site: str) -> Path:
    """Vẽ biểu đồ phân bố giờ đến/đi (kèm vùng EVN), kWh và thời lượng đỗ."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"ACN-Data EDA — Site: {site} (n={len(df):,} phiên sạch, giờ địa phương)", fontsize=13)

    # 1. Giờ đến & giờ đi
    ax = axes[0, 0]
    bins = np.linspace(0, 24, 49)
    ax.hist(df["arr_hour"], bins=bins, alpha=0.65, label="Giờ cắm (Arrival)", color="#2563eb")
    ax.hist(df["dep_hour"], bins=bins, alpha=0.55, label="Giờ rút (Departure)", color="#f97316")
    ax.axvspan(0, 6, color="#22c55e", alpha=0.14, label="Thấp điểm EVN (00h–06h)")
    ax.axvspan(17.5, 22.5, color="#ef4444", alpha=0.14, label="Cao điểm EVN (17h30–22h30)")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Giờ trong ngày (giờ địa phương)")
    ax.set_ylabel("Số phiên")
    ax.set_title("Phân bố giờ đến – giờ đi vs Khung giờ EVN")
    ax.legend(fontsize=8)

    # 2. Năng lượng kWhDelivered
    ax = axes[0, 1]
    p99_kwh = float(df["kWhDelivered"].quantile(0.99))
    ax.hist(df["kWhDelivered"].clip(upper=p99_kwh), bins=40, color="#0ea5e9", edgecolor="white")
    ax.set_xlabel("Năng lượng sạc (kWh)")
    ax.set_ylabel("Số phiên")
    ax.set_title(f"Phân bố kWhDelivered (median={df['kWhDelivered'].median():.1f} kWh)")

    # 3. Thời lượng đỗ (duration_h)
    ax = axes[1, 0]
    ax.hist(df["duration_h"].clip(upper=24), bins=48, color="#8b5cf6", edgecolor="white")
    ax.set_xlabel("Thời lượng đỗ (giờ)")
    ax.set_ylabel("Số phiên")
    ax.set_title(f"Thời lượng đỗ (median={df['duration_h'].median():.1f}h)")

    # 4. Độ linh hoạt (laxity = disconnect - doneCharging)
    ax = axes[1, 1]
    lax = df["laxity_h"].dropna()
    lax = lax[(lax >= 0) & (lax <= 16)]
    ax.hist(lax, bins=32, color="#10b981", edgecolor="white")
    ax.set_xlabel("Thời gian rảnh sau khi sạc xong — Laxity (giờ)")
    ax.set_ylabel("Số phiên")
    ax.set_title(f"Độ linh hoạt dịch chuyển tải (median={lax.median():.1f}h)" if len(lax) else "Laxity")

    plt.tight_layout()
    out_fig = FIG_DIR / f"{site}_eda.png"
    plt.savefig(out_fig, dpi=150)
    plt.close(fig)
    return out_fig


def chronological_split_caltech(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    covid_cutoff: str = COVID_CUTOFF,
) -> Dict:
    """Chia tập Caltech theo thứ tự thời gian trên giai đoạn trước COVID (70/15/15 theo mốc ngày).

    Giai đoạn phong tỏa COVID (>= covid_cutoff) KHÔNG bị xóa mà tách riêng thành
    `caltech_covid_low_demand.csv` để đánh giá kịch bản phụ (low-demand regime shift).
    """
    df = df.sort_values("conn_local").copy()
    cutoff_ts = pd.Timestamp(covid_cutoff, tz=LOCAL_TZ)
    df_pre = df[df["conn_local"] < cutoff_ts].copy()
    df_covid = df[df["conn_local"] >= cutoff_ts].copy()

    df_pre["date"] = df_pre["conn_local"].dt.date
    unique_days = sorted(df_pre["date"].unique())

    n_days = len(unique_days)
    train_end_idx = int(n_days * train_ratio)
    val_end_idx = int(n_days * (train_ratio + val_ratio))

    train_days = set(unique_days[:train_end_idx])
    val_days = set(unique_days[train_end_idx:val_end_idx])
    test_days = set(unique_days[val_end_idx:])

    splits = {
        "train": df_pre[df_pre["date"].isin(train_days)].drop(columns=["date"]),
        "val": df_pre[df_pre["date"].isin(val_days)].drop(columns=["date"]),
        "test": df_pre[df_pre["date"].isin(test_days)].drop(columns=["date"]),
        "covid_low_demand": df_covid,
    }

    keep_cols = [
        "sessionID",
        "stationID",
        "spaceID",
        "siteID",
        "userID",
        "conn_local",
        "disc_local",
        "done_local",
        "kWhDelivered",
        "kwhSource",
        "duration_h",
        "charging_h",
        "laxity_h",
        "arr_tier",
        "dep_tier",
    ]
    split_meta = {}
    for name, part in splits.items():
        cols = [c for c in keep_cols if c in part.columns]
        out_csv = PROCESSED_DIR / f"caltech_{name}.csv"
        part[cols].to_csv(out_csv, index=False)
        n_d = int(part["conn_local"].dt.date.nunique()) if len(part) else 0
        split_meta[name] = {
            "rows": len(part),
            "days": n_d,
            "avg_sessions_per_day": round(len(part) / max(n_d, 1), 1),
            "start": str(part["conn_local"].min()) if len(part) else None,
            "end": str(part["conn_local"].max()) if len(part) else None,
            "file": str(out_csv.relative_to(ROOT_DIR)),
        }

    return split_meta


def print_site_report(stats: Dict) -> None:
    print(f"\n{'=' * 70}")
    print(f"SITE: {stats['site'].upper()}")
    print(f"{'=' * 70}")
    print(f"Tổng bản ghi gốc : {stats['raw_rows']:,} | Sau làm sạch: {stats['clean_rows']:,}")
    print(f"Khoảng thời gian : {stats['date_min']}  ->  {stats['date_max']}")
    print(
        f"Quy mô bãi sạc   : {stats['unique_spaces']} trụ (spaceID) | "
        f"{stats['unique_stations']} stationID | {stats['unique_users']} userID"
    )
    print(
        f"Xe đồng thời     : Max = {stats['max_concurrent_evs']} xe | "
        f"P95 = {stats['p95_concurrent_evs']} xe"
    )
    print(f"Bất thường đã lọc: {stats['anomalies']}")
    print(
        f"Năng lượng (kWh) : mean={stats['kwh_summary']['mean']} | "
        f"median={stats['kwh_summary']['median']} | p90={stats['kwh_summary']['p90']} | max={stats['kwh_summary']['max']}"
    )
    print(
        f"Thời lượng đỗ (h): mean={stats['duration_h_summary']['mean']} | "
        f"median={stats['duration_h_summary']['median']} | p90={stats['duration_h_summary']['p90']}"
    )
    print(f"Độ linh hoạt (h) : {stats['laxity_h_summary']}")
    print(f"Giờ đến (EVN)    : {stats['arrival_tier_pct']}")
    print(f"Giờ đi  (EVN)    : {stats['departure_tier_pct']}")
    print(f"Chồng lấn EVN    : {stats['evn_overlap']}")


def main() -> None:
    summary_all: Dict = {}
    found_any = False

    for site in SITES:
        if not (EXTRACTED_DIR / f"{site}.csv").exists() and not (DATA_DIR / f"{site}.json").exists():
            print(f"[BỎ QUA] Chưa có dữ liệu cho {site}.")
            continue

        found_any = True
        df, stats = load_and_clean_site(site)
        fig_path = plot_site_eda(df, site)
        stats["figure"] = str(fig_path.relative_to(ROOT_DIR))
        print_site_report(stats)

        if site == "caltech":
            split_meta = chronological_split_caltech(df)
            stats["chronological_split"] = split_meta
            print("\n  -> Chronological Split (Caltech pre-COVID 70/15/15 theo ngày + tách riêng COVID):")
            for k, v in split_meta.items():
                print(
                    f"     {k:16s}: {v['rows']:6,} phiên | {v['days']:3d} ngày "
                    f"(~{v['avg_sessions_per_day']:4.1f} phiên/ngày) | {str(v['start'])[:10]} -> {str(v['end'])[:10]}"
                )
        else:
            keep_cols = [
                c for c in [
                    "sessionID", "stationID", "spaceID", "siteID", "userID",
                    "conn_local", "disc_local", "done_local", "kWhDelivered", "kwhSource",
                    "duration_h", "charging_h", "laxity_h", "arr_tier", "dep_tier",
                ]
                if c in df.columns
            ]
            out_csv = PROCESSED_DIR / f"{site}_ood.csv"
            df[keep_cols].to_csv(out_csv, index=False)
            stats["ood_file"] = str(out_csv.relative_to(ROOT_DIR))

        summary_all[site] = stats

    if not found_any:
        print("Không tìm thấy file JSON nào trong dataset/.")
        return

    summary_path = ROOT_DIR / "reports" / "eda_summary.json"
    summary_path.write_text(json.dumps(summary_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu báo cáo JSON tổng hợp tại: {summary_path}")


if __name__ == "__main__":
    main()

