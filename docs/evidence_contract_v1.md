# Evidence Contract v1

Evidence Contract là file JSON mà Evidence Engine bắt buộc xuất ra cho **mỗi ROI**. KLTN chỉ đọc
contract, không đọc mô hình hay tensor (proposal mục 8). Vì vậy contract là đầu ra bắt buộc của
TLCN và là đầu vào của KLTN; RQ4 và Engine phải xuất đúng các trường dưới đây.

| Thứ | Ở đâu |
|---|---|
| JSON Schema (draft 2020-12) | `src/pathoxag/schemas/evidence_contract_v1.json` (đi kèm package khi `pip install`) |
| Ba contract mẫu hợp lệ | `src/pathoxag/schemas/examples/` |
| Kiểm tra bằng code | `pathoxag.contract.validate(contract)` (báo lỗi `ContractError`, thuộc tính `.problems`) |
| Kiểm tra bằng dòng lệnh | `python -m pathoxag.contract file1.json file2.json ...` (không có tên file: kiểm tra ba file mẫu) |
| Test tự động | `tests/test_contract.py` |

## Kiểm tra hai lớp

1. **Cấu trúc** theo JSON Schema: đủ trường bắt buộc, đúng kiểu, đúng miền giá trị, không có trường lạ.
2. **Nhất quán** giữa các trường (điều JSON Schema không diễn đạt được), làm trong `validate()`:
   - `logit_ensemble` = trung bình `logits_per_seed`; các seed khớp `model.ensemble.seeds` và `model.checkpoints_sha256`;
   - `prob_raw` = sigmoid(`logit_ensemble`); `prob_calibrated` = sigmoid(`logit_ensemble` / `temperature`);
     `uncertainty` = entropy nhị phân (bit) của `prob_calibrated`; `margin_logit` = |`logit_ensemble`/T − logit(`threshold`)|;
   - `label` = adenoma khi và chỉ khi `prob_calibrated` ≥ `threshold`;
   - `quality.tissue_fraction` = trung bình 25 giá trị `patch_tissue`;
   - `decision` và `abstain_reason` đúng như `pathoxag.decision` tính lại từ logit, lượng mô, quy tắc và số bằng chứng đã kiểm chứng;
   - bằng chứng: `evidence_id` = E1, E2, … theo `rank`; `importance` không tăng theo `rank`; không trùng patch;
     `grid` và `bbox` đúng với `patch_index`; `verified` = (`delta_p_blur` ≥ `faithfulness.tau`);
     `importance` = `maps.patch_scores[patch_index]` khi cùng phương pháp;
   - `evidence_status` = `not_computed` thì `evidence` rỗng, `faithfulness` = null, `maps` không có điểm;
     cổng bằng chứng đang bật thì bắt buộc `computed`.

Sai số cho phép khi so số thực: 1e-6.

## Bảng trường

Kiểu `sha256`: chuỗi 64 ký tự hex thường. `[0,1]`: số thực trong đoạn 0–1. Mọi trường trong bảng
đều bắt buộc, trừ khi ghi "không bắt buộc".

| Trường | Kiểu | Ý nghĩa | KLTN dùng |
|---|---|---|---|
| `contract_version` | `"1.N"` | Phiên bản định dạng. Bản đầu: `"1.0"` | mọi thành phần: chọn cách đọc |
| `case_id` | chuỗi `[A-Za-z0-9_.-]`, ≤128 | Mã ROI (CAMEL: `roi_id`) | nhật ký, giao diện |
| `image.width`, `image.height` | 1280 | Engine v1 chỉ nhận ROI 1280×1280 | |
| `image.mode` | `"RGB"` | Ảnh được đổi sang RGB trước khi phân tích | |
| `image.sha256` | sha256 | Hash các byte của file ảnh nhận được | truy vết |
| `image.mpp` | số > 0 hoặc null | µm/pixel; CAMEL không cho nên null | |
| `image.stain_norm` | `"none"` | v1 không chuẩn hóa màu (S1 chỉ là ablation ngoại tuyến) | |
| `image.source_name` | chuỗi hoặc null, không bắt buộc | Tên file gốc, không kèm thư mục | giao diện |
| `model.name`, `model.version` | `pathoxag-v1`, `1.0.0` | Tên và phiên bản model bundle | Verifier |
| `model.bundle_sha256` | sha256 | Hash của `bundle.json` đã sinh ra contract này | Verifier: gọi lại đúng mô hình |
| `model.encoder` | object | `name` virchow2, `repo`, `revision` (commit HF 40 ký tự), `weights_sha256` (model.safetensors), `frozen` true, `dim` 2560 | Verifier |
| `model.aggregator` | object | `name` transmil, `variant` (bản TransMIL đã sửa ở RQ3) | |
| `model.ensemble` | object | `method` mean_logit_difference, `seeds` [42…46] | |
| `model.checkpoints_sha256` | {seed: sha256} | Hash từng checkpoint TransMIL | Verifier |
| `quality.method` | `"hsv_saturation_otsu"` | Cách đo lượng mô | |
| `quality.tissue_fraction` | [0,1] | Trung bình tỉ lệ mô 25 patch; so với `tissue_min` | Agent: lý do từ chối |
| `quality.patch_tissue` | 25 × [0,1] | Tỉ lệ mô từng patch theo `patch_index` | kiểm tra đường tắt |
| `quality.otsu_threshold` | 0–255 | Ngưỡng Otsu của ROI | |
| `prediction.label` | adenoma / normal | Nhãn theo ngưỡng; vẫn ghi khi từ chối | Agent, Report Generator: không được viết trái nhãn |
| `prediction.prob_raw` | [0,1] | P(adenoma) chưa hiệu chỉnh | |
| `prediction.prob_calibrated` | [0,1] | P(adenoma) đã hiệu chỉnh | Report Generator |
| `prediction.uncertainty` | [0,1] | Entropy nhị phân (bit) của `prob_calibrated` | |
| `prediction.decision` | accept / abstain | Chấp nhận hay từ chối | Agent: abstain → chỉ ghi "cần bác sĩ xem lại" |
| `prediction.abstain_reason` | null / insufficient_tissue / uncertain / no_verified_evidence | Lý do từ chối; null khi accept | Agent |
| `prediction.margin_logit` | ≥ 0 | Khoảng cách tới ngưỡng trên thang logit; < `delta_logit` là bất định | |
| `prediction.logit_ensemble` | số | Trung bình (logit adenoma − logit normal) của các seed | Verifier |
| `prediction.logits_per_seed` | {seed: số} | Logit từng seed | |
| `decision_rule` | object | `version` (decision-v1), `temperature`, `threshold`, `delta_logit`, `tissue_min`, `evidence_gate` {`enabled`, `apply_to`, `min_verified`} | Verifier, kiểm toán |
| `evidence_status` | computed / not_computed | Bước giải thích và kiểm chứng có chạy không | Agent |
| `evidence` | mảng ≤25 | Các patch bằng chứng, tốt nhất trước | |
| `evidence[].evidence_id` | `E1`, `E2`, … | Mã trích dẫn | Report Generator: [E1] trong câu |
| `evidence[].rank` | ≥1 | Thứ hạng theo `importance` | |
| `evidence[].patch_index`, `grid`, `bbox` | 0–24, [hàng, cột], [x1, y1, x2, y2] | Vị trí patch trong ROI (pixel, cạnh phải và dưới không tính) | giao diện: nhảy tới vùng ảnh |
| `evidence[].importance` | số | Điểm của phương pháp giải thích | |
| `evidence[].method` | attention / gradcam / attention_x_gradcam / perturbation | X1–X4 của RQ4 | |
| `evidence[].delta_p_blur` | [−1,1] | Mức giảm xác suất (đã hiệu chỉnh) của lớp được dự đoán khi chỉ làm mờ Gauss patch này | Verifier |
| `evidence[].verified` | true / false | `delta_p_blur` ≥ τ | VLM chỉ mô tả patch verified |
| `evidence[].evidence_score` | [0,1] | Mức đóng góp vào quyết định; **không** phải xác suất bệnh | |
| `evidence[].crop_uri` | đường dẫn tương đối / URL, hoặc null | Ảnh cắt của patch | VLM Visual Describer |
| `maps.method` | như `evidence[].method`, hoặc null | Phương pháp của bản đồ | |
| `maps.patch_scores` | 25 số, hoặc null | Điểm từng patch | giao diện: lưới 25 ô |
| `maps.heatmap_uri` | đường dẫn tương đối / URL, hoặc null | Heatmap phân cấp 1280×1280 | giao diện |
| `faithfulness` | object hoặc null | `tau`, `deletion_auc`, `random_deletion_auc` (hoặc null), `deletion_curve` (không bắt buộc) | Verifier dùng `tau` |
| `provenance.created_at` | thời điểm ISO 8601 có múi giờ | Lúc tạo contract | kiểm toán |
| `provenance.package_version` | `0.1.0`… | Phiên bản package `pathoxag` | kiểm toán |
| `provenance.preprocessing_version` | `1.0.0` | ROI 1280, lưới 5×5 patch 256, transform Virchow2, Otsu | kiểm toán |
| `provenance.manifest_sha256`, `split_sha256` | sha256 | Dữ liệu và split đã dùng để huấn luyện | truy ngược tới dữ liệu |
| `provenance.device`, `seconds` | cpu / cuda, ≥0 | Thiết bị và thời gian xử lý ROI | báo cáo thời gian |
| `warnings` | mảng chuỗi, không bắt buộc | Ghi chú cho người đọc | |

Đường dẫn (`crop_uri`, `heatmap_uri`) phải là đường dẫn tương đối hoặc URL http(s), không bao giờ
là đường dẫn tuyệt đối trên máy (`C:\...`, `/home/...`).

## evidence_status

- `computed`: bước giải thích và kiểm chứng của RQ4 đã chạy. Danh sách `evidence` có thể rỗng
  (không patch nào có điểm). Khi có bằng chứng thì phải có `faithfulness.tau`.
- `not_computed`: chỉ có dự đoán (trước khi có RQ4, hoặc chạy hàng loạt chế độ nhanh). Khi đó
  `evidence` = [], `faithfulness` = null, `maps` toàn null. Không dùng được khi cổng bằng chứng đang bật.

Khối `decision_rule` của contract ghi đúng quy tắc **đã áp dụng** cho contract đó. Phần G (RQ4 rq4-v1) cho
thấy chỉ khoảng 11% dự đoán adenoma có bằng chứng qua τ; cổng cứng sẽ từ chối 1.058 trong 1.104 ca adenoma được chấp nhận trên test
(độ phủ test 0,307 thay vì 0,791). Vì vậy
quy tắc decision-v1 dùng cổng bằng chứng ở **chế độ tư vấn** (`evidence_mode` = `advisory` trong
`decision_rule.json` của bundle 1.1.0): `evidence_gate.enabled` = false trong mọi contract, không ca nào bị từ
chối vì thiếu bằng chứng. Engine đầy đủ (Phần H) vẫn tính bằng chứng (`evidence_status` = `computed`, từng mục
có `verified`) và, với dự đoán adenoma được chấp nhận mà không mục nào `verified`, thêm vào `warnings` một dòng
bắt đầu bằng `no_verified_evidence:` để người đọc xem lại. Contract chỉ có dự đoán (`python -m pathoxag
predict`, `evidence_status` = `not_computed`) có một dòng `warnings` nói rằng bằng chứng chưa được tính.

## Quy tắc phiên bản

- `contract_version` có dạng `MAJOR.MINOR`. Schema `evidence_contract_v1.json` dùng cho mọi bản `1.x`
  và luôn là bản 1.x mới nhất.
- **Thêm trường không bắt buộc** (hoặc thêm giá trị mới vào một danh sách cho phép mà người đọc cũ
  bỏ qua được): tăng số phụ, ví dụ 1.0 → 1.1. Contract 1.0 cũ vẫn hợp lệ với schema 1.1.
- **Đổi tên, xóa, đổi kiểu hay đổi ý nghĩa một trường, hoặc thêm trường bắt buộc**: tăng số chính
  (1.x → 2.0), tạo file schema mới `evidence_contract_v2.json`, giữ nguyên file v1.
- KLTN dự kiến phát hành v2: thêm `subtype` (NORM, HP, TA, TVA), `dysplasia_grade` (LG, HG) và bằng
  chứng riêng cho từng đầu ra.
- Mỗi lần đổi schema: cập nhật ba file mẫu, bảng trên và `tests/test_contract.py`; test phải chạy OK
  trước khi commit. Engine gọi `validate()` trước khi trả contract nên không thể xuất contract sai schema.
- Phiên bản của contract độc lập với phiên bản model (`model.version`), package
  (`provenance.package_version`) và tiền xử lý (`provenance.preprocessing_version`); cả bốn đều được
  ghi trong mỗi contract.

## Khác với bản rút gọn trong proposal (mục 8.1)

| Proposal 8.1 | v1 | Lý do |
|---|---|---|
| `model.encoder: "UNI"`, `aggregator: "ABMIL"` | `encoder` là object Virchow2 (repo, revision, hash); `aggregator` transmil | Kết quả RQ2, RQ3 |
| `model.checkpoint_sha256` (một giá trị) | `model.checkpoints_sha256` theo seed + `bundle_sha256` | Mô hình cuối gộp 5 seed |
| không có | `quality` | Cổng lượng mô là một lý do từ chối; KLTN cần biết vì sao từ chối |
| `prediction` 5 trường | thêm `abstain_reason`, `margin_logit`, `logit_ensemble`, `logits_per_seed` | Agent cần lý do từ chối; Verifier cần logit để kiểm chứng |
| không có | `decision_rule` | Contract tự chứa đủ tham số để kiểm tra lại quyết định |
| không có | `evidence_status` | Phân biệt "chưa chạy giải thích" với "chạy rồi nhưng không có bằng chứng" |
| `evidence[]` | thêm `rank` | Thứ tự trích dẫn E1, E2 cố định |
| `provenance` 3 trường | thêm `package_version`, `manifest_sha256`, `device`, `seconds` | Truy vết đầy đủ và đo thời gian xử lý |

## Ba contract mẫu

Cả ba dùng giá trị thật của mô hình cuối trên ROI test của CAMEL (ảnh, lượng mô, logit, quyết
định). `bundle_sha256` là số 0 giữ chỗ; `seconds` chưa đo. Trường `warnings` của mỗi file ghi rõ điều này.

| File | ROI | Quyết định | Ghi chú |
|---|---|---|---|
| `accept_adenoma.json` | image_000009_2560_34560 | accept, adenoma, P = 0,920 | Có 5 bằng chứng; **giá trị bằng chứng chỉ để minh họa** (RQ4 chưa chạy) |
| `abstain_uncertain.json` | image_000009_2560_38400 | abstain, uncertain, P = 0,573 | Chỉ có dự đoán |
| `abstain_insufficient_tissue.json` | image_000015_12800_35840 | abstain, insufficient_tissue (mô 0,049 < 0,05) | P = 0,976 nhưng bị từ chối vì thiếu mô |
