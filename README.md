# EdgeCharge-RL

**Hệ thống điều phối sạc xe điện an toàn bằng Học tăng cường (Safe RL)**

`EdgeCharge-RL` là bộ điều phối thông minh chạy tại biên (edge gateway) cho bãi sạc xe điện, tự động quyết định công suất sạc cho từng trụ theo chu kỳ **15 phút**. Hệ thống sử dụng **Safe Reinforcement Learning (Constrained MDP)** kết hợp một **lớp chiếu an toàn toán học (Safety Projection Layer)** để tối ưu chi phí vận hành mà vẫn đảm bảo an toàn tuyệt đối cho lưới điện.

## Giải quyết vấn đề gì?

Ở các trạm sạc thực tế dùng chung một máy biến áp, nếu xe cắm vào là sạc tối đa ngay lập tức sẽ gây ra 3 vấn đề lớn:

1. **Chi phí tiền điện cao:** Xe sạc dồn vào khung giờ cao điểm (17h30–22h30) theo biểu giá điện 3 khung giờ ở Việt Nam khiến hóa đơn điện tăng vọt.
2. **Quá tải máy biến áp:** Nhiều xe cùng sạc công suất lớn đồng thời dễ vượt công suất trần ($P_{\max}$), gây nhảy aptomat hoặc mất ổn định lưới điện nội bộ.
3. **Bất định thực tế:** Giờ rời bãi thực tế của chủ xe thường lệch so với dự kiến (rút sớm) và phụ tải nền của tòa nhà/kho có thể tăng đột biến.

**Cách `EdgeCharge-RL` xử lý:** Cứ mỗi 15 phút, Agent RL quan sát lượng pin còn thiếu, thời gian còn lại tới giờ xuất bến của từng xe, giá điện hiện tại/sắp tới và công suất dư của trạm để phân bổ kW cho từng trụ:
- Ưu tiên sạc mạnh cho xe sắp rời bãi.
- Tạm hoãn sạc cho xe đỗ lâu/qua đêm để dồn sang khung giờ thấp điểm giá rẻ (00h00–06h00).
- Luôn đi qua **Safety Projection Layer** ở đầu ra để ép tổng công suất toàn trạm không bao giờ vượt giới hạn $P_{\max}$.

## Dữ liệu sử dụng (Dataset)

- **Dữ liệu phiên sạc thực tế:** **ACN-Data** (Caltech) — gồm hàng chục nghìn phiên sạc xe điện ngoài đời thực với thông tin giờ cắm, thời lượng đỗ, công suất và năng lượng tiêu thụ (kWh).
  - **Dữ liệu chính (Train / Validation / Test):** Sử dụng site **`Caltech`**, chia tập theo đúng thứ tự thời gian (*chronological split*) để tránh rò rỉ dữ liệu theo mùa.
  - **Kiểm thử tổng quát hóa (OOD Test):** Đánh giá trực tiếp trên site **`JPL`** (quy mô và thói quen sạc khác) mà không huấn luyện lại.
- **Môi trường mô phỏng:** **`EV2Gym`** (môi trường chuẩn Gymnasium cho bài toán sạc xe điện và ràng buộc lưới).
- **Biểu giá điện áp dụng:** Biểu giá điện 3 khung giờ Việt Nam (Cao điểm: 17h30–22h30, Thấp điểm: 00h00–06h00, Bình thường: các giờ còn lại; Chủ nhật không có giờ cao điểm), kèm kịch bản nhiễu thực tế (xe rút sớm 15–45 phút và phụ tải nền biến thiên).