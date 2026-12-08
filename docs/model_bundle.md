# Model bundle `models/pathoxag-v1`

Thư mục nhỏ (khoảng 70 MB) chứa đúng những gì mô hình cuối cần để chạy, để Engine, Docker và
máy GPU thuê không phải mang theo cả kết quả RQ3 (khoảng 10 GB). Thư mục `models/` nằm trong
`.gitignore`: bundle **không** lên GitHub; bản lưu trữ là file zip trên Drive.

| File | Nội dung |
|---|---|
| `checkpoints/transmil_s42.pt` … `transmil_s46.pt` | 5 checkpoint TransMIL của RQ3 (`runs/virchow2_s*/best.pt`), chép nguyên byte |
| `final_model.json`, `calibration.json`, `thresholds.json`, `tissue_gate.json`, `decision_rule.json` | Kết quả Phần B, chép từ `docs/reports/final` |
| `README.md` | Mô tả ngắn, cách kiểm tra, giấy phép |
| `bundle.json` | Manifest: SHA256 và kích thước mọi file; revision và hash của Virchow2; seed; phiên bản quy tắc quyết định; hash manifest và split dữ liệu |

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
python scripts/build_bundle.py pack          # nén thành outputs/bundle/pathoxag-v1.zip + .sha256 để đưa lên Drive
python -m pathoxag predict ẢNH.png --out-dir THƯ_MỤC   # contract chỉ có dự đoán cho ảnh bất kỳ 1280×1280
```

`build_bundle.py` dừng lại nếu một checkpoint không có đúng SHA256 đã ghi trong `final_model.json`.
`pathoxag.bundle.load()` kiểm tra lại mọi file trước khi dùng, nên một file bị hỏng hay bị sửa trên
đường chép sẽ không bao giờ được nạp.

## Khi nào tạo lại

- Phần G bật cổng bằng chứng (thêm τ, `decision_rule.json` mới): chạy lại Phần B bước 5–8, commit
  `docs/reports/final`, rồi `python scripts/build_bundle.py --force --model-version 1.1.0` và đưa zip
  mới lên Drive. Checkpoint không đổi.
- Không bao giờ sửa tay file trong bundle: SHA256 sẽ không khớp và bundle bị từ chối.

## Dùng trên máy khác (máy GPU thuê, Docker)

1. Tải `pathoxag-v1.zip` từ Drive, so SHA256 với file `pathoxag-v1.zip.sha256`.
2. Giải nén vào `models/` của repo (tạo ra `models/pathoxag-v1/`).
3. `python -m pathoxag verify-bundle` rồi `python -m pathoxag fetch-encoder`.
4. Trước khi trả máy thuê: xóa `models/`, bộ nhớ đệm Hugging Face và token.
