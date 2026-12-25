# EdgeCharge-RL

**Hệ thống điều phối sạc xe điện an toàn bằng Học tăng cường (Safe RL) chạy tại biên**

`EdgeCharge-RL` là bộ điều phối thông minh chạy tại biên (*edge gateway*) cho bãi sạc xe điện, tự động quyết định công suất sạc cho từng trụ theo chu kỳ **15 phút**. Hệ thống sử dụng **Safe Reinforcement Learning (Constrained MDP)** kết hợp một **lớp chiếu an toàn toán học (Safety Projection Layer)** để tối ưu chi phí vận hành mà vẫn đảm bảo an toàn tuyệt đối cho lưới điện nội bộ.

## Giải quyết vấn đề gì?

Ở các bãi sạc thực tế dùng chung một máy biến áp, nếu xe cắm vào là sạc tối đa ngay lập tức sẽ gây ra 3 vấn đề lớn:

1. **Chi phí tiền điện cao:** Xe sạc dồn vào các khung giờ cao điểm theo biểu giá điện theo thời gian sử dụng (*Time-of-Use — TOU*) khiến hóa đơn điện tăng vọt.
2. **Quá tải máy biến áp:** Nhiều xe cùng sạc công suất lớn đồng thời dễ vượt công suất trần ($P_{\max}$), gây nhảy aptomat hoặc mất ổn định lưới điện nội bộ.
3. **Bất định thực tế:** Giờ rời bãi thực tế của chủ xe thường lệch so với dự kiến (rút sạc sớm) và phụ tải nền của tòa nhà/kho có thể biến thiên đột ngột.

**Cách `EdgeCharge-RL` xử lý:** Cứ mỗi 15 phút, Agent RL quan sát lượng điện còn thiếu, thời gian còn lại tới giờ xuất bến của từng xe, biểu giá điện hiện tại/sắp tới và công suất dư của trạm để phân bổ kW cho từng trụ:
- Ưu tiên sạc mạnh cho xe sắp rời bãi để giảm thiểu thiếu hụt năng lượng (*unmet energy*).
- Dịch chuyển tải sạc của các xe đỗ lâu khỏi khung giờ cao điểm sang khung giờ bình thường hoặc thấp điểm giá rẻ.
- Luôn đi qua **Safety Projection Layer** ở đầu ra để ép tổng công suất toàn trạm không bao giờ vượt giới hạn $P_{\max}$ (*zero constraint violation*).
- Thiết kế kiến trúc policy **bất biến theo số lượng trụ sạc** (*permutation-invariant / shared per-charger representation*) giúp mô hình tổng quát hóa sang các bãi sạc khác quy mô.

## Dữ liệu & Môi trường mô phỏng

- **Dữ liệu phiên sạc thực tế:** **ACN-Data** (Caltech, Mỹ) — bộ dữ liệu mở chuẩn học thuật gồm hàng chục nghìn phiên sạc thực tế tại bãi sạc công sở/khuôn viên (giờ cắm, thời lượng đỗ, công suất và năng lượng tiêu thụ kWh).
  - **Huấn luyện & Đánh giá chính (Train / Validation / Test):** Sử dụng site **`Caltech`**, chia tập theo đúng thứ tự thời gian (*chronological split*) để tránh rò rỉ dữ liệu theo mùa.
  - **Kiểm thử tổng quát hóa (Zero-shot OOD Test):** Đánh giá trực tiếp trên site **`JPL`** (khác quy mô và thói quen sạc) mà không huấn luyện lại.
- **Môi trường mô phỏng:** **`EV2Gym`** — môi trường chuẩn Gymnasium cho bài toán điều phối sạc xe điện và ràng buộc lưới điện.
- **Biểu giá điện (Tariff Config linh hoạt):** Do ACN-Data chỉ ghi nhận hành vi phiên sạc (không kèm giá điện), việc ghép tập phiên sạc chuẩn này với đường cong giá điện của thị trường mục tiêu là cách tiếp cận phổ biến trong nghiên cứu điều khiển sạc thông minh. Hệ thống tách riêng cấu hình giá điện để dễ dàng thử nghiệm đa kịch bản:
  - **Mặc định — Biểu giá bán lẻ điện riêng cho sạc xe điện tại Việt Nam (EVN, áp dụng từ 01/11/2026):**
    Theo **QĐ 963/QĐ-BCT** (khung giờ) và **QĐ 2892/QĐ-BCT** (đơn giá chưa gồm VAT), trạm sạc được áp dụng 3 khung giờ:

    | Khung giờ | Thời gian áp dụng | Hạ áp (≤ 1 kV) | Trung áp trở lên (> 1 kV) |
    | --- | --- | :---: | :---: |
    | **Thấp điểm** | `00h00–06h00` hằng ngày | `1.620 đ/kWh` | `1.534 đ/kWh` |
    | **Bình thường** | `06h00–17h30` & `22h30–24h00` (T2–T7); `06h00–24h00` (Chủ nhật) | `2.700 đ/kWh` | `2.549 đ/kWh` |
    | **Cao điểm** | `17h30–22h30` (T2–T7); *Chủ nhật không có giờ cao điểm* | `4.212 đ/kWh` | `3.758 đ/kWh` |

    Ở cấp hạ áp (phổ biến cho bãi sạc AC), giá giờ cao điểm gấp **2,6×** giờ thấp điểm — tạo động lực trực tiếp để `EdgeCharge-RL` dịch chuyển tải sạc khỏi khung `17h30–22h30` sang `00h00–06h00` (hoặc khung bình thường).
  - **Mở rộng (Cross-tariff Benchmark):** Hỗ trợ chuyển đổi sang biểu giá **SCE TOU-EV (California)** hoặc giá điện động (*Day-Ahead Market*) có sẵn trong `EV2Gym` để kiểm chứng khả năng thích nghi với nhiều cấu trúc giá khác nhau.
- **Kịch bản nhiễu thực tế:** Mô phỏng xe rút sạc sớm bất ngờ (15–45 phút) và phụ tải nền tòa nhà biến thiên.

## Kế hoạch đánh giá & Baselines

Để chứng minh hiệu quả cả về tối ưu chi phí, độ an toàn và khả năng xử lý bất định, `EdgeCharge-RL` sẽ được đối chiếu với 4 nhóm baseline:

1. **Rule-based Heuristics:** Sạc tối đa ngay (ASAP / Uncontrolled), Chia đều công suất (Equal Sharing), Ưu tiên xe sắp đi (EDF — Earliest Deadline First).
2. **Optimization:** **MPC** (*Model Predictive Control* dùng tối ưu lồi) và **Oracle MPC** (biết trước hoàn hảo tương lai làm cận trên lý thuyết).
3. **Unsafe RL:** PPO / SAC thuần (chỉ phạt vượt $P_{\max}$ qua hàm thưởng, không có lớp chiếu an toàn).
4. **EdgeCharge-RL (Đề xuất):** Safe RL + Safety Projection Layer.

**Chỉ số đánh giá (Metrics):**
- Tổng chi phí tiền điện và mức tiết kiệm (%) so với ASAP / EDF.
- Tỷ lệ và mức độ vi phạm công suất trần máy biến áp ($P_{\max}$ violation rate & peak excess kW).
- Tỷ lệ đáp ứng nhu cầu năng lượng khi xe rời bãi (*User Satisfaction / Unmet Energy %*), đặc biệt dưới kịch bản rút sạc sớm.
- Hiệu năng triển khai tại biên (*Edge Benchmark*): Export mô hình sang **ONNX** (FP32 / INT8), đo độ trễ suy luận (*latency*), mức tiêu thụ RAM/CPU và cơ chế dự phòng (*safe fallback*) khi hoạt động độc lập không phụ thuộc cloud.
