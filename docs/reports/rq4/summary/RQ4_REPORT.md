# Báo cáo RQ4 – độ trung thực của bằng chứng (full)

## 1. Thiết lập

- Cấu hình `experiments/rq4/config.json` rq4-v1, sha256 `0ded1818a0f1242e…`.
- Mô hình: bundle `models/pathoxag-v1` (sha256 `f4782b8c5ab7f1b8…`), 5 seed [42, 43, 44, 45, 46], xác suất đã hiệu chỉnh của lớp được dự đoán.
- Làm mờ Gaussian σ = 10 px trên từng patch 256 px, mã hóa lại bằng Virchow2 (revision `3158645804b6…`).
- ROI: val 2165, test 2185; tính chỉ số trên val 1984, test 1992 ROI (bỏ ROI bị từ chối vì thiếu mô: True).
- Khoảng tin cậy 95%: bootstrap theo WSI, 2000 mẫu.
- Máy: cuda NVIDIA GeForce RTX 3090; torch 2.4.1+cu121; commit `9bddc83126`.

## 2. Ngưỡng τ và phương pháp thắng (chọn trên val)

- τ = **0.0516**: phân vị 95 của Δp khi làm mờ một patch mô ngẫu nhiên (42900 lượt rút trên val).
- Phương pháp thắng: **X4 (perturbation)**. Deletion AUC trên val: X1 0.7557, X2 0.8080, X3 0.7745, X4 0.7320; hòa trong biên 0.01: ['X4'].

## 3. Độ trung thực trên test

| Phương pháp | Deletion AUC ↓ | Insertion AUC ↑ | AOPC ↑ | Lợi thế deletion so với ngẫu nhiên |
|---|---|---|---|---|
| X1 attention | 0.773 [0.702; 0.833] | 0.894 [0.859; 0.926] | 0.040 [0.036; 0.051] | 0.081 [0.062; 0.107] |
| X2 gradcam | 0.798 [0.736; 0.848] | 0.876 [0.833; 0.916] | 0.035 [0.031; 0.047] | 0.056 [0.047; 0.076] |
| X3 attention_x_gradcam | 0.777 [0.704; 0.833] | 0.898 [0.865; 0.929] | 0.046 [0.040; 0.064] | 0.077 [0.062; 0.106] |
| X4 perturbation | 0.743 [0.655; 0.818] | 0.927 [0.903; 0.949] | 0.058 [0.049; 0.078] | 0.111 [0.078; 0.152] |
| ngẫu nhiên (10 thứ tự) | 0.854 [0.805; 0.897] | 0.854 [0.805; 0.896] | 0.007 [0.005; 0.010] | 0 |

Val (dùng để chọn):

| Phương pháp | Deletion AUC ↓ | Insertion AUC ↑ | AOPC ↑ | Lợi thế deletion so với ngẫu nhiên |
|---|---|---|---|---|
| X1 attention | 0.756 [0.647; 0.841] | 0.906 [0.868; 0.935] | 0.043 [0.034; 0.058] | 0.100 [0.065; 0.142] |
| X2 gradcam | 0.808 [0.743; 0.858] | 0.868 [0.795; 0.926] | 0.030 [0.023; 0.041] | 0.047 [0.031; 0.072] |
| X3 attention_x_gradcam | 0.774 [0.691; 0.839] | 0.904 [0.859; 0.939] | 0.047 [0.035; 0.063] | 0.081 [0.062; 0.106] |
| X4 perturbation | 0.732 [0.618; 0.824] | 0.932 [0.900; 0.956] | 0.060 [0.045; 0.081] | 0.123 [0.081; 0.174] |
| ngẫu nhiên (10 thứ tự) | 0.855 [0.789; 0.906] | 0.855 [0.790; 0.906] | 0.007 [0.004; 0.011] | 0 |

## 4. Cổng kiểm chứng

| Tập | Tỉ lệ patch top-5 đạt Δp ≥ τ (phương pháp thắng) | Số patch kiểm chứng trung bình | Dự đoán adenoma có ≥ 1 bằng chứng |
|---|---|---|---|
| val | 0.040 | 0.20 | 0.102 (1187 dự đoán) |
| test | 0.049 | 0.24 | 0.116 (1246 dự đoán) |

Tỉ lệ top-5 đạt τ theo từng phương pháp (test): X1 0.035, X2 0.031, X3 0.037, X4 0.049

`summary/evidence_summary_val.csv` và `evidence_summary_test.csv` (cột roi_id, n_verified) là đầu vào của `step5_decision.py --evidence-dir` ở Phần G.

## 5. Độ ổn định giữa các seed

| Phương pháp | Spearman (test) | IoU top-5 (test) |
|---|---|---|
| X1 | 0.576 | 0.421 |
| X2 | 0.722 | 0.514 |
| X3 | 0.677 | 0.473 |
| X4 | 0.376 | 0.292 |

## 6. Kiểm tra đường tắt

| Phương pháp | Tỉ lệ patch nền trong top-5 (chưa lọc) | Tỉ lệ patch nền của ROI |
|---|---|---|
| X1 | 0.028 | 0.200 |
| X2 | 0.125 | 0.200 |
| X3 | 0.081 | 0.200 |
| X4 | 0.090 | 0.200 |

Grad-CAM trong patch (206 ROI, 1018 patch top-5): trung bình 0.354 khối lượng bản đồ nằm trên điểm ảnh nền.

Contact sheet 50 patch bằng chứng: `figures/contact_sheet_evidence.jpg`; gán nhãn trong `figures/contact_sheet_labels.csv` (cột nhan: mo, nen, muc, artifact, khac) ở Phần G.

## 7. Độ nhạy theo σ (val, chỉ báo cáo)

| σ (px) | ROI | τ | P sau khi mờ hết | Deletion AUC X1 | Deletion AUC X2 | Deletion AUC X3 | Deletion AUC X4 | Ngẫu nhiên |
|---|---|---|---|---|---|---|---|---|
| 5 | 100 | 0.0222 | 0.785 | 0.848 | 0.862 | 0.850 | 0.820 | 0.903 |
| 10 | 100 | 0.0371 | 0.710 | 0.797 | 0.822 | 0.801 | 0.776 | 0.874 |
| 20 | 100 | 0.0192 | 0.338 | 0.713 | 0.742 | 0.730 | 0.793 | 0.894 |

## 8. Kiểm tra tái lập

- Mã hóa lại 20 ROI gốc: cosine nhỏ nhất 1.000000, chênh lệch lớn nhất 2.4e-04 → khớp cache RQ3.
- Logit ensemble từ cache khớp Phần B (≤ 0.0001).

## 9. Cờ cảnh báo

- không có

## 10. Tệp kết quả

- `summary/`: rq4_results.json, faithfulness.csv, faithfulness_by_predicted_class.csv, per_roi_faithfulness.csv, evidence_details.csv, evidence_summary_{val,test}.csv, tau.json, stability_per_roi.csv, sigma_sensitivity.csv
- `figures/`: deletion_insertion_{val,test}.png, stability.png, cases/*.png, contact_sheet_evidence.jpg, contact_sheet_labels.csv
- `progress.log`, `provenance_compute.json`, `check.json`, `roi_lists.json`
