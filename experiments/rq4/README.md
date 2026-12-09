# RQ4 – Độ trung thực của bằng chứng (Phần E–F)

**Câu hỏi:** bốn cách chỉ ra patch quan trọng (X1 attention, X2 Grad-CAM, X3 attention × Grad-CAM, X4 làm mờ từng patch)
có thật sự chỉ đúng những patch mà mô hình cuối (Virchow2 đóng băng + TransMIL, 5 seed) dựa vào để quyết định không,
và có thể biến chúng thành bằng chứng **đã kiểm chứng** cho Evidence Contract v1 hay không.

Giao thức được chốt ở việc 20 **trước khi** xem bất kỳ kết quả RQ4 nào, trong `config.json` (phiên bản `rq4-v1`).
Code tính toán nằm trong package (`src/pathoxag/evidence.py`), nên Evidence Engine dùng đúng cách tính của RQ4.
Đổi một giá trị sau khi đã chạy đầy đủ thì phải nâng phiên bản và chạy lại toàn bộ.

## 1. Giao thức (các lựa chọn đã chốt)

| # | Mục | Lựa chọn | Lý do |
|---|---|---|---|
| 1 | Xác suất được theo dõi | P(lớp được dự đoán) đã hiệu chỉnh: p = sigmoid(trung bình logit 5 seed / T); lớp dự đoán theo ngưỡng của decision rule | Đúng con số mà quy tắc quyết định và contract dùng |
| 2 | Cách "xóa" một patch | Làm mờ Gaussian σ = 10 px (truncate 3, phản xạ ở biên) trên từng patch 256 px, rồi mã hóa lại bằng Virchow2 | Góp ý GVHD: perturbation bằng làm mờ; giữ màu và bố cục, xóa chi tiết nhân/tuyến |
| 3 | Độ nhạy theo σ | σ = 5 và 20 trên 100 ROI val (chỉ báo cáo, không đổi σ chính) | Cho thấy kết luận không phụ thuộc một giá trị σ |
| 4 | X1 attention | Lớp TransMIL thứ 2 (lớp cuối), hàng của token CLS → 25 patch, trung bình các head | Lớp cuối gần quyết định nhất |
| 5 | X2 Grad-CAM | Trên 25 token patch sau `_fc1` (512 kênh), mục tiêu = logit lớp dự đoán | Mức patch của TransMIL; trọng số không nhận gradient |
| 6 | X3 | Tích X1 × X2 đã chuẩn hóa | Kết hợp "mô hình nhìn vào đâu" và "điều gì đẩy quyết định" |
| 7 | X4 perturbation | Δp khi chỉ làm mờ đúng patch đó | Đo trực tiếp, đắt nhất |
| 8 | Chuẩn hóa | Mỗi seed: cắt ở 0, chia tổng 25 patch; điểm ensemble = trung bình seed (X4: Δp của ensemble) | So sánh được giữa các phương pháp |
| 9 | Deletion / insertion | 25 bước (làm mờ dần theo thứ tự điểm; insertion bắt đầu từ ROI mờ hết), AUC hình thang trên [0, 1], AOPC 5 bước đầu | Chuẩn trong tài liệu XAI |
| 10 | Mốc so sánh | 10 thứ tự ngẫu nhiên mỗi ROI, seed cố định theo `roi_id` | Phương pháp phải tốt hơn ngẫu nhiên mới có nghĩa |
| 11 | Phương pháp thắng | Deletion AUC trung bình thấp nhất trên **val**; chênh ≤ 0,01 coi là hòa, khi hòa chọn cách rẻ hơn (X1 < X2 < X3 < X4) | Chọn trên val, báo cáo trên test |
| 12 | Ngưỡng τ | Phân vị 95 của Δp khi làm mờ **một patch mô ngẫu nhiên** (tỉ lệ mô ≥ 0,10), 20 lượt rút mỗi ROI val | "Đã kiểm chứng" = tác động lớn hơn 95% patch mô bất kỳ |
| 13 | Cổng kiểm chứng | Xét top-5 patch có tỉ lệ mô ≥ 0,10 của phương pháp thắng; patch đạt khi Δp ≥ τ; `n_verified` = số patch đạt | Patch nền không bao giờ được tính là bằng chứng |
| 14 | Ca Normal | Vẫn giải thích (mục tiêu = lớp normal) nhưng cổng không áp dụng | Decision rule chỉ đòi bằng chứng cho dự đoán adenoma |
| 15 | Evidence score | 0,5 · s_i / max_j s_j + 0,5 · clip(Δp_i / max(max Δp top-5, τ), 0, 1) | Gộp xếp hạng và tác động thật, trong [0, 1]; không phải xác suất bệnh |
| 16 | Độ ổn định | Cả **5 seed** (proposal ghi 3): Spearman trên 25 điểm và IoU top-5, trung bình 10 cặp seed | Đã có đủ 5 checkpoint |
| 17 | Tập đánh giá | Toàn bộ val 2.165 và test 2.185 ROI; chỉ số bỏ các ROI bị từ chối vì thiếu mô; `evidence_summary_*.csv` có đủ mọi ROI | Đủ cỡ mẫu, khớp quy tắc quyết định |
| 18 | Grad-CAM trong patch | Virchow2 `blocks[-1]`, lưới 16 × 16, chỉ cho 6 ca minh họa + 200 ROI test ngẫu nhiên | Đắt (lan truyền ngược qua ViT-H); chỉ cần cho hình và kiểm tra đường tắt |
| 19 | Định vị (pointing game, IoU) | Không làm: CAMEL chỉ có nhãn mức ảnh (việc 19, `docs/reports/rq4/camel_mask_survey.json`) | Ghi vào phần hạn chế |
| 20 | Khoảng tin cậy | Bootstrap theo WSI, 2.000 mẫu, seed 20261117 | ROI cùng WSI không độc lập |
| 21 | Kiểm tra tái lập | Logit từ cache đặc trưng RQ3 phải khớp Phần B (≤ 1e-4); mã hóa lại 20 ROI gốc, cosine ≥ 0,9999 | Bảo đảm RQ4 giải thích đúng mô hình đã chốt |

Mô hình luôn đóng băng: gradient chỉ lấy theo đầu vào và activation, không tham số nào nhận gradient, tính bằng FP32
(tắt TF32 trên GPU).

## 2. Chạy

```powershell
python experiments/rq4/code/check_masks.py --camel-root "G:/My Drive/capstone_project/Dataset/CAMEL"   # việc 19
python experiments/rq4/code/run_all.py --smoke --device cpu      # việc 21: 4 ROI trên laptop, khoảng 10 phút
python experiments/rq4/code/run_all.py --device cuda             # Phần F: toàn bộ trên GPU thuê, khoảng 1–3 giờ
```

`run_all.py` chạy lần lượt:

| Bước | Script | Làm gì | Kết quả trong `outputs/rq4/<run>/` |
|---|---|---|---|
| check | `check.py` | Kiểm tra đầu vào: package ≥ 0.2.0, bundle, trọng số Virchow2 trong cache, đặc trưng RQ3, kết quả Phần B, ảnh, GPU, ổ đĩa | `check.json` |
| compute | `compute.py` | Mỗi ROI: lấy đặc trưng gốc từ cache RQ3, so logit với Phần B, làm mờ + mã hóa 25 patch, chạy X1–X4 và các đường cong; thêm σ phụ, Grad-CAM trong patch, kiểm tra mã hóa lại | `rois/`, `sigma/`, `pixel/`, `encode_check.json` |
| summarize | `summarize.py` | τ, phương pháp thắng, chỉ số + CI, cổng kiểm chứng, độ ổn định, đường tắt, độ nhạy σ | `summary/` |
| figures | `figures.py` | Đường deletion/insertion, độ ổn định, ca minh họa, contact sheet 50 patch | `figures/` |
| report | `report.py` | Báo cáo tiếng Việt | `summary/RQ4_REPORT.md` |

Chạy lại đúng lệnh cũ khi bị ngắt: ROI đã xong (file `.npz` kèm mã băm của `config.json`) được bỏ qua.
Mỗi file `rois/<split>/<roi>.npz` lưu cả 25 đặc trưng Virchow2 của các patch đã làm mờ (`blurred`, khoảng 0,25 MB),
nên mọi phân tích lại sau lần chạy GPU (Phần G) chỉ cần TransMIL trên CPU. Trên máy thuê, ảnh val + test được chép
từ Drive bằng `rclone copy --files-from` với danh sách do `list_images.py` tạo (4.350 ảnh, khoảng 10 GB).
`--stages summarize figures report` chạy lại một vài bước. Đường dẫn lấy từ `experiments/final/local_paths.json`
(`rq3_output`, `data`) hoặc `--rq3-output`, `--data`; thư mục kết quả `--output-root` (mặc định `outputs/rq4`,
không vào Git). Trọng số Virchow2 chỉ được đọc từ bộ nhớ đệm Hugging Face (tải bằng `python -m pathoxag fetch-encoder`)
hoặc thư mục trong biến `PATHOXAG_VIRCHOW2_DIR`; không bao giờ ghi token vào code hay log.

## 3. Đầu ra dùng ở phần sau

- `summary/evidence_summary_val.csv`, `evidence_summary_test.csv` (`roi_id`, `n_verified`) → `step5_decision.py
  --evidence-dir` bật cổng bằng chứng (Phần G).
- `summary/tau.json` (τ, phương pháp thắng, k, ngưỡng mô) → model bundle 1.1.0 (`rq4_tau.json`, việc 28) →
  Evidence Engine (Phần H) qua `bundle.evidence` và `evidence.contract_blocks()`.
- `figures/contact_sheet_labels.csv` → gán nhãn bằng mắt (cột `nhan`: `mo`, `nen`, `muc`, `artifact`, `khac`) ở Phần G.
- `code/collect_for_git.py` chép kết quả vào `docs/reports/rq4/` để commit (mục 4).

## 4. Phần G: đưa kết quả vào repo và bật cổng bằng chứng

```powershell
python experiments/rq4/code/collect_for_git.py --labels-only                     # việc 25: kiểm 50 nhãn, in bảng đường tắt
python experiments/rq4/code/collect_for_git.py --archive-sha256 <mã của rq4_full.tar>   # chép vào docs/reports/rq4
python experiments/final/code/step5_decision.py --evidence-dir outputs/rq4/full/summary  # việc 26 (chế độ tư vấn)
python experiments/final/code/step7_regression.py                                  # việc 27: 20 ROI hồi quy
python experiments/final/code/step8_model_card.py                                  # việc 27: model card có mục RQ4
python experiments/final/code/collect_for_git.py                                   # docs/reports/final, docs/MODEL_CARD.md, tests/regression
python scripts/build_bundle.py; python scripts/build_bundle.py pack                # việc 28: bundle 1.1.0
```

`collect_for_git.py` dừng khi đó là lần chạy thử, khi `rq4_results.json` có cờ cảnh báo, khi `config.json` khác
cấu hình của lần chạy (so `config_sha256`), khi thiếu ROI, hoặc khi còn nhãn trống/sai chính tả. Nó chép `summary/`,
hình (`*.png`, `contact_sheet_evidence.jpg`, file nhãn đã gán, `cases/`), các file kiểm tra và hai nhật ký (đổi đuôi
thành `.txt` vì `*.log` bị `.gitignore` chặn) vào `docs/reports/rq4/{summary,figures,run}`, ghi thêm
`shortcut_labels.json` (đếm nhãn, tỉ lệ đường tắt nền + mực + artifact với khoảng tin cậy Wilson 95%) và `SOURCE.json`
(mã SHA256 của `rq4_full.tar` trên Drive, danh sách file). Không bao giờ chép `rois/`, `sigma/`, `pixel/` (file
`.npz`, nằm trong `rq4_full.tar`); dừng nếu `docs/reports/rq4/summary` đã có (chỉ commit một lần).

**Cổng bằng chứng ở chế độ tư vấn (quyết định ngày 09/12/2026, sau khi xem kết quả rq4-v1).** Chỉ 10,2% (val) và
11,6% (test) dự đoán adenoma có patch qua τ = 0,0516: Δp đo trên thang xác suất bão hòa ở các ca mô hình tự tin, và
đặc điểm adenoma rải trên nhiều patch nên làm mờ một patch gần như không đổi quyết định. Cổng cứng sẽ từ chối 1.058 trong
1.104 ca adenoma được chấp nhận trên test, đưa độ phủ test từ 0,791 xuống 0,307 (val: 1.027 trong 1.075, độ phủ 0,832
xuống 0,358). Vì vậy `experiments/final/config.json` đặt `evidence_gate.mode` = `advisory`: bước 5 đọc
bằng chứng RQ4, gắn cờ `evidence_flag` = `no_verified_evidence` cho ca adenoma được chấp nhận mà không có bằng chứng,
không từ chối ca nào vì thiếu bằng chứng, và ghi kết quả giả định của cổng cứng (`hard_gate_counterfactual`) vào
`decision_rule.json` để báo cáo. τ và giao thức rq4-v1 giữ nguyên. Kiểm chứng trên thang logit hoặc làm mờ cả nhóm
top-k patch là hướng cho KLTN.

**Quyết định dùng trong RQ4.** RQ4 rq4-v1 chạy với quy tắc quyết định bản 1 của Phần B (chưa có cổng bằng chứng):
lớp dự đoán, nhóm ca minh họa, danh sách ROI đều lấy từ đó. Từ Phần G, `docs/reports/final/decisions` có cổng bằng
chứng; `rcommon.decisions()` trả lại đúng bảng bản 1 (cổng bằng chứng là bước cuối và chỉ đổi ca adenoma được chấp
nhận thành `no_verified_evidence`, nên chỉ cần đổi các dòng đó về `accept`). `tests/test_phan_g.py` kiểm tra
danh sách ROI tính lại vẫn trùng `docs/reports/rq4/run/roi_lists.json` của lần chạy GPU.

## 5. Kiểm tra

```powershell
python -m unittest discover -s tests     # test_evidence.py, test_rq4.py, test_phan_g.py cùng các test cũ; CPU, không cần ảnh
```
