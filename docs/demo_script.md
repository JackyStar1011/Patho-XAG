# Kịch bản Demo & Danh sách Ca mẫu (Việc 34)

Thời lượng dự kiến: **3–5 phút** (dùng cho video dự phòng ở việc 37 và buổi bảo vệ TLCN).

## 1. Danh sách 5 ca mẫu đại diện (từ `tests/regression/expected_final.json`)

| STT | Nhóm | `roi_id` | Đường dẫn CAMEL | Kết quả kỳ vọng | Ý nghĩa khi trình bày |
|---:|---|---|---|---|---|
| 1 | Adenoma được chấp nhận (có bằng chứng kiểm chứng) | `image_000136_17920_1280` | `patches-4/image_000136_17920_1280.png` | `adenoma`, `P=0.9015`, `accept`, `n_verified=1` | Ca dương tính chuẩn: heatmap tập trung vùng tuyến bất thường, có ít nhất 1 patch đạt `Δp_blur ≥ τ` |
| 2 | Adenoma được chấp nhận (advisory warning) | `image_000082_10240_12800` | `patches-2/image_000082_10240_12800.png` | `adenoma`, `P=0.9975`, `accept`, `n_verified=0` | Minh họa cơ chế **advisory**: vẫn `accept` và gắn cảnh báo `no_verified_evidence` để bác sĩ xem lại |
| 3 | Normal được chấp nhận | `image_000038_37120_40960` | `patches-1/image_000038_37120_40960.png` | `normal`, `P=0.0530`, `accept`, `n_verified=1` | Ca âm tính rõ ràng, xác suất adenoma rất thấp |
| 4 | Từ chối do bất định (`uncertain`) | `image_000140_52480_38400` | `patches-4/image_000140_52480_38400.png` | `adenoma`, `P=0.7611`, `abstain (uncertain)` | Ca nằm trong vùng biên bất định (`margin_logit < delta_logit`), hệ thống chủ động từ chối |
| 5 | Từ chối do thiếu mô (`insufficient_tissue`) | `image_000120_12800_2560` | `patches-3/image_000120_12800_2560.png` | `adenoma`, `P=0.8793`, `abstain (insufficient_tissue)` | Ca chủ yếu là nền trắng (`tissue < 0.05`), bị cổng mô chặn dù xác suất thô cao |

> **Lưu ý:** Ảnh CAMEL và kết quả tính sẵn lưu tại `demo_samples/` (không commit lên GitHub; ở Phần I việc 37 chạy Engine trên GPU để xuất sẵn JSON + heatmap + crops vào `demo_samples/`).

## 2. Kịch bản trình bày (4 phút)

1. **Khởi động một lệnh (0:00 – 0:30):**
   - Giới thiệu kiến trúc Docker Compose (`api` FastAPI cổng `8000` + `demo` Gradio cổng `7860`).
   - Mở `http://localhost:8000/health` và `http://localhost:7860`.
2. **Ca 1 — Adenoma chuẩn có bằng chứng kiểm chứng (0:30 – 1:45):**
   - Chọn hoặc tải `image_000136_17920_1280.png`.
   - Chỉ ra nhãn `ADENOMA`, `ACCEPT`, xác suất đã hiệu chỉnh (`0.9015`), tỉ lệ mô.
   - Kéo **thanh trượt độ trong suốt (alpha)** trên heatmap phân cấp để đối chiếu mô gốc và vùng nóng.
   - Xem **lưới 25 patch**, **thư viện bằng chứng (E1–E5)** kèm `Δp_blur` và nhãn **Đã kiểm chứng**, và **đường Deletion** (`deletion_auc` thấp hơn `random_deletion_auc`).
3. **Ca 2 — Cơ chế Advisory & Ca 3 — Normal (1:45 – 2:45):**
   - Mở `image_000082_10240_12800.png`: giải thích vì sao chế độ `advisory` giữ `accept` nhưng gắn cảnh báo `no_verified_evidence`.
   - Mở `image_000038_37120_40960.png`: minh họa ca `NORMAL` (`P=0.0530`).
4. **Ca 4 & Ca 5 — Từ chối an toàn (2:45 – 3:30):**
   - Mở `image_000140_52480_38400.png` (`abstain: uncertain`) và `image_000120_12800_2560.png` (`abstain: insufficient_tissue`).
5. **Xuất Evidence Contract v1 cho KLTN (3:30 – 4:00):**
   - Bấm tải file `.json` trên giao diện Gradio (hoặc gọi `POST /v1/analyze`), chỉ ra các khối chuẩn hóa (`prediction`, `decision_rule`, `evidence`, `faithfulness`, `provenance`) mà hệ thống KLTN sẽ đọc.
