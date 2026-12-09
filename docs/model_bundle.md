# Model bundle `models/pathoxag-v1`

Thư mục nhỏ (khoảng 70 MB) chứa đúng những gì mô hình cuối cần để chạy, để Engine, Docker và
máy GPU thuê không phải mang theo cả kết quả RQ3 (khoảng 10 GB). Thư mục `models/` nằm trong
`.gitignore`: bundle **không** lên GitHub; bản lưu trữ là file zip trên Drive.

| File | Nội dung |
|---|---|
| `checkpoints/transmil_s42.pt` … `transmil_s46.pt` | 5 checkpoint TransMIL của RQ3 (`runs/virchow2_s*/best.pt`), chép nguyên byte |
| `final_model.json`, `calibration.json`, `thresholds.json`, `tissue_gate.json`, `decision_rule.json` | Kết quả Phần B, chép từ `docs/reports/final` (từ bản 1.1.0: quy tắc có cổng bằng chứng, làm lại ở Phần G) |
| `rq4_tau.json`, `rq4_config.json` | Chỉ có từ bản 1.1.0: τ, phương pháp thắng, top-k, ngưỡng mô của patch (từ `docs/reports/rq4/summary/tau.json`) và giao thức RQ4 đã đóng băng (`experiments/rq4/config.json`); Engine dùng để kiểm chứng bằng chứng |
| `README.md` | Mô tả ngắn, cách kiểm tra, giấy phép |
| `bundle.json` | Manifest: SHA256 và kích thước mọi file; revision và hash của Virchow2; seed; phiên bản quy tắc quyết định; hash manifest và split dữ liệu; từ bản 1.1.0 thêm khối `evidence` (τ, phương pháp, top-k, giao thức, hash cấu hình RQ4) |

| Bản | Có từ | Khác biệt |
|---|---|---|
| 1.0.0 | việc 18 (Phần D), file `pathoxag-v1.zip` trên Drive | Quy tắc chỉ có cổng mô và vùng bất định |
| 1.1.0 | việc 28 (Phần G), file `pathoxag-v1-1.1.0.zip` trên Drive | Quy tắc làm lại với kết quả RQ4, cổng bằng chứng ở chế độ tư vấn (`evidence_mode` = `advisory`: gắn cờ, không từ chối); thêm `rq4_tau.json`, `rq4_config.json`. Quyết định giống hệt bản 1.0.0. Checkpoint không đổi |

Hai bản cùng tên thư mục `models/pathoxag-v1`; `python -m pathoxag verify-bundle` in số phiên bản.

**Không có trọng số Virchow2** (CC-BY-NC-ND-4.0, cần quyền truy cập riêng). `bundle.json` chỉ ghi
revision `3158645804b69e3f3bc4439d4116edddf0840a72`, SHA256 của `config.json` và `model.safetensors`,
hash của state dict và transform. `python -m pathoxag fetch-encoder` tải đúng revision đó vào bộ
nhớ đệm Hugging Face (`HF_HOME`) bằng tài khoản của người chạy rồi kiểm tra cả ba. Máy không có mạng
(hoặc Docker) có thể trỏ biến môi trường `PATHOXAG_VIRCHOW2_DIR` tới thư mục chứa hai file đó.

## Lệnh

```bash
python scripts/build_bundle.py               # tạo models/pathoxag-v1 (dừng nếu đã có; --force để tạo lại)
python -m pathoxag verify-bundle             # kiểm tra SHA256 từng file với bundle.json
python -m pathoxag fetch-encoder             # tải và kiểm tra Virchow2 (2,5 GB, một lần)
python scripts/check_package_images.py       # 4 ROI test: từ ảnh tới contract, so với RQ3 và Phần B
python scripts/build_bundle.py pack          # nén thành outputs/bundle/pathoxag-v1-<phiên bản>.zip + .sha256 (không ghi đè zip đã có)
python -m pathoxag predict ẢNH.png --out-dir THƯ_MỤC   # contract chỉ có dự đoán cho ảnh bất kỳ 1280×1280
```

`build_bundle.py` dừng lại nếu một checkpoint không có đúng SHA256 đã ghi trong `final_model.json`.
`pathoxag.bundle.load()` kiểm tra lại mọi file trước khi dùng, nên một file bị hỏng hay bị sửa trên
đường chép sẽ không bao giờ được nạp.

## Khi nào tạo lại

- Phần G đưa kết quả RQ4 vào quy tắc (chế độ ghi ở `experiments/final/config.json`, `evidence_gate.mode`):
  commit kết quả RQ4 (`docs/reports/rq4`), chạy lại Phần B bước 5, 7, 8 với `--evidence-dir`, commit `docs/reports/final`, đổi tên thư mục bundle cũ (giữ lại, không xóa), rồi
  `python scripts/build_bundle.py` (tự lấy bản 1.1.0 và kiểm tra `evidence_summary_*.csv` trong
  `docs/reports/rq4/summary` đúng là file đã dùng để làm quy tắc) và `pack`; đưa zip mới lên Drive
  bên cạnh zip cũ. Checkpoint không đổi.
- Không bao giờ sửa tay file trong bundle: SHA256 sẽ không khớp và bundle bị từ chối.

## Dùng trên máy khác (máy GPU thuê, Docker)

1. Tải zip mới nhất từ Drive (`pathoxag-v1-1.1.0.zip` sau Phần G), so SHA256 với file `.sha256` đi kèm.
2. Giải nén vào `models/` của repo (tạo ra `models/pathoxag-v1/`).
3. `python -m pathoxag verify-bundle` rồi `python -m pathoxag fetch-encoder`.
4. Trước khi trả máy thuê: xóa `models/`, bộ nhớ đệm Hugging Face và token.
