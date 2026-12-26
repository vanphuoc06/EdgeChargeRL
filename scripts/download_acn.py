import argparse
import json
import os
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT_DIR = Path(__file__).resolve().parent.parent
BASE_URL = "https://ev.caltech.edu/api/v1/"
SITES = ["caltech", "jpl", "office001"]
OUT_DIR = ROOT_DIR / "dataset"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_api_token() -> str:
    """Đọc ACN_API_TOKEN từ biến môi trường hoặc file .env ở thư mục gốc."""
    token = os.environ.get("ACN_API_TOKEN", "").strip()
    if token:
        return token

    env_path = ROOT_DIR / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "ACN_API_TOKEN":
                return value.strip().strip('"').strip("'")

    raise ValueError(
        "Chưa cấu hình ACN_API_TOKEN. Hãy đặt biến môi trường ACN_API_TOKEN "
        "hoặc thêm ACN_API_TOKEN=... vào file .env."
    )


def build_session() -> requests.Session:
    """Tạo Session có retry tự động khi gặp timeout hoặc lỗi mạng/5xx."""
    session = requests.Session()
    retry = Retry(
        total=6,
        connect=5,
        read=5,
        status=5,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def fetch_site_sessions(
    site_id: str,
    token: str,
    session: requests.Session,
    max_results: int = 500,
    force: bool = False,
) -> Path:
    out_path = OUT_DIR / f"{site_id}.json"
    part_path = OUT_DIR / f"{site_id}.part.jsonl"
    state_path = OUT_DIR / f"{site_id}.state.json"

    if out_path.exists() and not force:
        print(f"  -> Đã có {out_path.name}, bỏ qua (dùng --force để tải lại).")
        return out_path

    if force:
        part_path.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)

    # Khôi phục từ checkpoint nếu lần trước bị ngắt giữa chừng
    if state_path.exists() and part_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        url = state.get("next_url")
        page = state.get("page", 1)
        count = state.get("count", 0)
        print(f"  -> Tiếp tục {site_id} từ trang {page} ({count:,} phiên đã lưu)")
    else:
        url = f"{BASE_URL}sessions/{site_id}?max_results={max_results}"
        page = 1
        count = 0
        part_path.unlink(missing_ok=True)

    with part_path.open("a", encoding="utf-8") as part_file:
        while url:
            resp = session.get(url, auth=(token, ""), timeout=(10, 60))
            resp.raise_for_status()
            data = resp.json()

            items = data.get("_items", [])
            for item in items:
                part_file.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += len(items)

            meta = data.get("_meta", {})
            total = meta.get("total", "?")
            if page == 1 or page % 10 == 0:
                print(f"  [{site_id}] trang {page} | đã tải {count:,} / {total}")

            next_link = data.get("_links", {}).get("next", {}).get("href")
            next_url = f"{BASE_URL}{next_link.lstrip('/')}" if next_link else None

            # Lưu checkpoint mỗi 5 trang
            if page % 5 == 0 or next_url is None:
                part_file.flush()
                state_path.write_text(
                    json.dumps({"next_url": next_url, "page": page + 1, "count": count}),
                    encoding="utf-8",
                )

            url = next_url
            page += 1
            if url:
                time.sleep(0.05)

    # Gộp file .jsonl thành mảng JSON chuẩn và dọn file tạm
    all_items = [
        json.loads(line)
        for line in part_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out_path.write_text(json.dumps(all_items, ensure_ascii=False), encoding="utf-8")
    part_path.unlink(missing_ok=True)
    state_path.unlink(missing_ok=True)
    print(f"  -> Xong! Đã lưu {len(all_items):,} phiên vào {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Tải dữ liệu phiên sạc ACN-Data.")
    parser.add_argument("--force", action="store_true", help="Tải lại cả các site đã có sẵn.")
    parser.add_argument("--max-results", type=int, default=500, help="Số phiên mỗi trang (mặc định: 500).")
    args = parser.parse_args()

    token = load_api_token()
    with build_session() as s:
        for site in SITES:
            print(f"\nĐang tải site: {site} ...")
            try:
                fetch_site_sessions(site, token, s, max_results=args.max_results, force=args.force)
            except requests.HTTPError as e:
                print(f"  -> Lỗi HTTP khi tải {site}: {e} (kiểm tra lại token hoặc site_id)")
            except Exception as e:
                print(f"  -> Lỗi khi tải {site}: {e} (chạy lại script để tiếp tục từ checkpoint)")


if __name__ == "__main__":
    main()
