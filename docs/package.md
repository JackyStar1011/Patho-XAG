# Package `pathoxag` (src/pathoxag)

Một bản code dùng chung cho RQ4, Evidence Engine, API và web demo. Trước đây phần này nằm rải
trong `experiments/rq1–rq3` và `experiments/final`; mỗi nơi tự chép một bản thì kết quả sẽ lệch
nhau. Package không thay đổi cách tính nào so với RQ3: `scripts/check_package_features.py`
chứng minh điều này trên đúng checkpoint và đặc trưng của RQ3.

## Cài đặt

```bash
python -m pip install -r requirements/final.txt   # phiên bản đã dùng trong thực nghiệm
python -m pip install -e .                         # cài package từ thư mục src/
```

`-e` (editable) nghĩa là Python dùng thẳng thư mục `src/pathoxag` trong repo: sửa code không cần
cài lại. Docker (Phần H) dùng `pip install .`. Nhóm phụ thuộc `encoder` (torchvision, timm,
huggingface-hub, safetensors) chỉ cần khi đọc ảnh bằng Virchow2; nhóm `evidence` (matplotlib) chỉ cần
để vẽ bản đồ nhiệt; requirements/final.txt đã có sẵn cả hai. Từ phiên bản 0.2.0 (Phần E) có thêm module
`evidence`: sau khi kéo code mới phải chạy lại `pip install -e .` để Python thấy số phiên bản mới.
Phiên bản 0.2.1 (Phần G): `bundle.evidence` đọc thiết lập RQ4 (τ, phương pháp thắng, top-k, giao thức)
trong bundle 1.1.0; contract chỉ có dự đoán không bao giờ áp cổng bằng chứng (xem
`docs/evidence_contract_v1.md`).

## Các module

| Module | Nội dung | Nguồn gốc |
|---|---|---|
| `grid` | ROI 1280×1280 → lưới 5×5 patch 256 px, đánh số theo hàng (`patch_index = row*5 + col`), toạ độ `[x1, y1, x2, y2]` | `experiments/rq3/code/encode.py` |
| `tissue` | Tỉ lệ mô từng patch: Otsu trên kênh saturation HSV, không morphology | bản sao `experiments/final/code/tissue.py` |
| `encoder` | Virchow2 đóng băng, revision cố định, đặc trưng = [CLS, trung bình patch token] (2560 chiều); kiểm tra SHA256 file, hash state dict và transform | `experiments/rq3/code/encoders.py` |
| `nystrom`, `transmil` | TransMIL đã sửa (pinv chuẩn hóa theo từng bag) | `experiments/rq3/code/` |
| `ensemble` | Nạp checkpoint (kiểm tra SHA256), logit adenoma − normal, trung bình 5 seed | `experiments/final/code/fcommon.py` |
| `decision` | Quy tắc quyết định decision-v1: hiệu chỉnh, ngưỡng, vùng bất định, cổng mô, cổng bằng chứng | bản sao `experiments/final/code/decision.py` |
| `contract` | Evidence Contract v1: JSON Schema, `validate()` (cấu trúc + nhất quán), `assemble()` | việc 17, xem `docs/evidence_contract_v1.md` |
| `bundle` | Đọc model bundle, kiểm tra SHA256 từng file trước khi dùng | việc 18, xem `docs/model_bundle.md` |
| `predictor` | Ảnh ROI → contract chỉ có dự đoán (nửa phân loại của Engine; phần bằng chứng thêm ở Phần H) | việc 18 |
| `evidence` | Bằng chứng theo patch (RQ4): X1 attention, X2 Grad-CAM, X3 tích hai cái, X4 làm mờ từng patch; đường deletion/insertion, AUC, AOPC so với thứ tự ngẫu nhiên; ngưỡng τ, cổng kiểm chứng, evidence score; Grad-CAM trong patch qua Virchow2; khối `evidence`/`maps`/`faithfulness` cho contract | việc 21, giao thức ở `experiments/rq4/README.md` |
| `__main__` | Dòng lệnh `python -m pathoxag info / verify-bundle / fetch-encoder / predict / validate` | việc 18 |

`tissue.py` và `decision.py` tồn tại hai bản (trong package và trong `experiments/final/code`).
`tests/test_package.py` kiểm tra hai bản cho kết quả giống hệt; sửa một bản thì phải sửa bản kia.

Trọng số Virchow2 (CC-BY-NC-ND-4.0, cần quyền truy cập riêng) không bao giờ nằm trong repo
hay trong model bundle: `encoder.download()` tải về bộ nhớ đệm Hugging Face (`HF_HOME`) bằng
tài khoản của người chạy.

## Kiểm tra

```bash
python -m unittest discover -s tests              # test tự động, không cần ảnh hay GPU
python scripts/check_package_features.py          # so với RQ3 trên đặc trưng đã lưu (cần kết quả RQ3)
python scripts/check_package_images.py            # từ ảnh tới contract trên 4 ROI test (cần bundle, ảnh, Virchow2)
```

## Liên quan

- `docs/evidence_contract_v1.md`: chuẩn JSON mà Engine xuất ra cho mỗi ROI (việc 17).
- `docs/model_bundle.md`: thư mục mô hình `models/pathoxag-v1` (việc 18).
