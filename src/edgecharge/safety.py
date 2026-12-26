"""Lớp chiếu an toàn toán học (Safety Projection Layer) cho EdgeCharge-RL.

Đảm bảo tập ràng buộc cứng ở mỗi bước 15 phút:
    0 <= p_i <= u_i           (giới hạn công suất trụ & năng lượng còn thiếu của xe)
    sum_i p_i <= P_avail(t)   (không bao giờ vượt công suất khả dụng của máy biến áp)

Cài đặt 2 cơ chế chiếu để so sánh (Ablation Study):
  1. `euclidean` (mặc định): Giải chính xác bài toán tối ưu lồi QP (Capped Simplex Projection)
         min_p  0.5 * ||p - p_raw||_2^2
         s.t.   0 <= p_i <= u_i,  sum_i p_i <= capacity
     trong thời gian O(N log N) không cần solver ngoài (< 0.1 ms trên CPU).
  2. `proportional`: Co đều công suất theo tỷ lệ capacity / sum(clip(p_raw, 0, u)).
  3. `none`: Không chiếu tổng trạm (chỉ kẹp theo giới hạn từng trụ u_i), dùng cho Unsafe RL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


def _enforce_float32_cap(p: np.ndarray, u: np.ndarray, cap: float) -> np.ndarray:
    """Đảm bảo tổng phần tử ở độ chính xác float32 không bao giờ vượt quá `cap` do làm tròn."""
    p32 = np.clip(p, 0.0, u).astype(np.float32)
    u32 = u.astype(np.float32)
    cap64 = max(float(cap), 0.0)
    if cap64 <= 0.0:
        return np.zeros_like(p32)
    # Lặp tối đa vài bước thu nhỏ nhẹ nếu làm tròn float32 khiến tổng vượt cap
    for _ in range(5):
        s = max(float(p32.sum()), float(p32.sum(dtype=np.float64)))
        if s <= cap64:
            break
        scale = (cap64 / s) * (1.0 - 1e-6)
        p32 = np.minimum((p32.astype(np.float64) * scale).astype(np.float32), u32)
    return np.maximum(p32, 0.0)


def project_proportional(
    p_raw: np.ndarray,
    upper_bounds: np.ndarray,
    capacity: float,
) -> np.ndarray:
    """Chiếu theo tỷ lệ đều: đơn giản nhưng làm biến dạng phân bổ ưu tiên hơn QP."""
    u = np.maximum(np.asarray(upper_bounds, dtype=np.float64), 0.0)
    p = np.clip(np.asarray(p_raw, dtype=np.float64), 0.0, u)
    cap = max(float(capacity), 0.0)

    total = float(p.sum())
    if total > cap and total > 1e-12:
        p = p * (cap / total)
    return _enforce_float32_cap(p, u, cap)


def project_euclidean_capped_simplex(
    p_raw: np.ndarray,
    upper_bounds: np.ndarray,
    capacity: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Giải chính xác bài toán chiếu Euclidean lên tập hộp có ràng buộc tổng (Capped Simplex).

    Nghiệm KKT có dạng:
        p_i(lambda) = clip(p_raw_i - lambda, 0, u_i)
    với lambda >= 0 duy nhất sao cho sum_i p_i(lambda) = capacity (khi sum clip(p_raw, 0, u) > capacity).
    Hàm g(lambda) = sum_i clip(p_raw_i - lambda, 0, u_i) là hàm liên tục, giảm đơn điệu,
    tuyến tính từng khúc tại các mốc {p_raw_i - u_i, p_raw_i}.
    """
    raw = np.asarray(p_raw, dtype=np.float64)
    u = np.maximum(np.asarray(upper_bounds, dtype=np.float64), 0.0)
    cap = max(float(capacity), 0.0)

    if raw.size == 0 or cap <= eps:
        return np.zeros_like(raw, dtype=np.float32)

    # Nếu nghiệm kẹp theo hộp đã thỏa ràng buộc tổng -> tối ưu toàn cục (lambda = 0)
    q = np.clip(raw, 0.0, u)
    if float(q.sum()) <= cap + eps:
        return _enforce_float32_cap(q, u, cap)

    # Nếu tổng trần u_i <= cap thì mọi biến trong hộp đều thỏa ràng buộc tổng (đã xử lý ở trên)
    # Tìm lambda* > 0 chính xác bằng duyệt các mốc tuyến tính từng khúc O(N log N)
    active_mask = u > eps
    if not np.any(active_mask):
        return np.zeros_like(raw, dtype=np.float32)

    r_act = raw[active_mask]
    u_act = u[active_mask]

    # Các điểm gãy của g(lambda) trong vùng lambda >= 0
    bp_low = r_act - u_act  # tại đây biến bắt đầu rời khỏi cận trên u_i (độ dốc tăng từ 0 -> -1)
    bp_high = r_act         # tại đây biến chạm cận dưới 0 (độ dốc giảm từ -1 -> 0)

    breakpoints = np.concatenate([bp_low, bp_high, np.array([0.0])])
    breakpoints = np.unique(breakpoints[breakpoints >= 0.0])

    # Tìm đoạn [lam_lo, lam_hi] chứa nghiệm bằng binary search trên mảng điểm gãy (O(N log N))
    lo_idx = 0
    hi_idx = len(breakpoints) - 1

    # Kiểm tra nhanh giá trị tại mốc lớn nhất (thường = 0)
    while hi_idx - lo_idx > 1:
        mid = (lo_idx + hi_idx) // 2
        lam_mid = breakpoints[mid]
        val_mid = float(np.clip(r_act - lam_mid, 0.0, u_act).sum())
        if val_mid > cap:
            lo_idx = mid
        else:
            hi_idx = mid

    lam_lo = breakpoints[lo_idx]
    lam_hi = breakpoints[hi_idx]
    val_lo = float(np.clip(r_act - lam_lo, 0.0, u_act).sum())
    val_hi = float(np.clip(r_act - lam_hi, 0.0, u_act).sum())

    if abs(val_lo - val_hi) <= eps:
        lam_star = lam_lo
    else:
        # Nội suy tuyến tính chính xác trên đoạn tuyến tính [lam_lo, lam_hi]
        lam_star = lam_lo + (val_lo - cap) * (lam_hi - lam_lo) / (val_lo - val_hi)

    p_proj = np.clip(raw - lam_star, 0.0, u)
    p_proj[~active_mask] = 0.0
    return _enforce_float32_cap(p_proj, u, cap)


@dataclass
class SafetyProjectionLayer:
    """Lớp chiếu an toàn gắn trực tiếp sau đầu ra policy."""

    mode: str = "euclidean"  # "euclidean" | "proportional" | "none"

    def __post_init__(self) -> None:
        valid = {"euclidean", "proportional", "none"}
        if self.mode not in valid:
            raise ValueError(f"Invalid safety projection mode '{self.mode}'. Expected one of {valid}")

    def project(
        self,
        p_raw: np.ndarray,
        upper_bounds: np.ndarray,
        capacity: float,
    ) -> Tuple[np.ndarray, float]:
        """Trả về `(p_safe, l2_shift)` trong đó `l2_shift = ||p_safe - p_clipped_raw||_2`."""
        u = np.maximum(np.asarray(upper_bounds, dtype=np.float32), 0.0)
        p_box = np.clip(np.asarray(p_raw, dtype=np.float32), 0.0, u)

        if self.mode == "none":
            return p_box, 0.0
        if self.mode == "proportional":
            p_safe = project_proportional(p_box, u, capacity)
        else:
            p_safe = project_euclidean_capped_simplex(p_box, u, capacity)

        l2_shift = float(np.linalg.norm(p_safe - p_box))
        return p_safe, l2_shift
