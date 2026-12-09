# Model card: Patho-XAG Evidence Engine v1, mô hình phân loại

## 1. Thông tin mô hình
- **Tên:** pathoxag-mil final-v1. Bộ trích đặc trưng Virchow2 (đóng băng) + TransMIL (bản sửa Nyström theo từng bag), gộp 5 seed (42, 43, 44, 45, 46) bằng trung bình hiệu logit.
- **Đầu vào:** một ROI H&E 1280×1280, cắt thành 25 patch 256×256 theo thứ tự hàng; mỗi patch đi qua transform native của Virchow2.
- **Đầu ra:** P(adenoma) đã hiệu chỉnh, nhãn normal/adenoma, quyết định chấp nhận/từ chối và lý do (Evidence Contract v1).
- **Nhóm phát triển:** nhóm TLCN Patho-XAG. Đây là nguyên mẫu nghiên cứu.

## 2. Mục đích sử dụng
- **Dùng cho:** nghiên cứu và đào tạo; hỗ trợ nhận dạng mô u tuyến đại trực tràng trên ảnh ROI và chỉ ra vùng bằng chứng; làm đầu vào cho giai đoạn KLTN.
- **Không dùng cho:** chẩn đoán lâm sàng; thay thế bác sĩ giải phẫu bệnh; phân loại loại polyp hay độ loạn sản; ảnh không phải H&E hoặc không phải ROI đại trực tràng.

## 3. Dữ liệu
- CAMEL (ICCV 2019): 15.403 ROI, sau khi loại trùng theo hash pixel còn 14.401 ROI thuộc 173 WSI. Chia 70/15/15 theo WSI: 10.051 / 2.165 / 2.185 ROI.
- Nhãn cấp ROI có nhiễu: 107 ROI có cả 25 patch dưới 10% mô (gần như kính trống), trong đó một số mang nhãn adenoma (xem data_checks/blank_rois.csv).
- Không có mã bệnh nhân; mã WSI suy ra từ tên file.

## 4. Kết quả trên tập test (2.185 ROI)
- AUROC từng seed: trung bình 0,9774 ± 0,0017.
- AUROC của mô hình gộp 5 seed: 0,9802 (CI95 0,9583–0,9891). CI theo bootstrap cụm WSI, 2.000 mẫu.
- Mức sàn chỉ dùng lượng mô: AUROC 0,7435 (CI95 0,6343–0,8366).

| Lượng mô tối thiểu | Số ROI | AUROC mô hình gộp |
|---|---|---|
| Tất cả | 2185 | 0,9802 (CI95 0,9583–0,9891) |
| ≥ 0,02 | 2086 | 0,9819 (CI95 0,9587–0,9907) |
| ≥ 0,05 | 1992 | 0,9836 (CI95 0,9604–0,9915) |
| ≥ 0,1 | 1896 | 0,9847 (CI95 0,9588–0,9927) |

## 5. Hiệu chỉnh xác suất
- Temperature scaling fit trên val: T = 1,0184.
- ECE (15 bin, top-label) trên test: 0,0212 → 0,0245; Brier: 0,0543 → 0,0542.

## 6. Quy tắc quyết định (decision-v1)
1. Lượng mô trung bình < 0,05 → từ chối, lý do `insufficient_tissue`.
2. P(adenoma) đã hiệu chỉnh nằm trong [0,0807; 0,8389) → từ chối, lý do `uncertain` (độ phủ mục tiêu trên val 90,0%).
3. Cổng bằng chứng ở chế độ tư vấn: dự đoán adenoma không có bằng chứng nào qua cổng kiểm chứng vẫn được chấp nhận nhưng gắn cờ `no_verified_evidence` để người đọc xem lại (xem mục 7). Trên test có 1058/1104 ca adenoma được chấp nhận mang cờ này (95,8%).
4. Ngưỡng adenoma: P ≥ 0,4034, chọn trên val để độ nhạy ≥ 0,95 (ngưỡng Youden để so sánh: 0,5401).

Trên test: độ phủ 79,1%; số ca từ chối: không đủ mô 193, bất định 264, thiếu bằng chứng 0; trên các ca được chấp nhận: độ nhạy 0,9837, độ đặc hiệu 0,9681, độ chính xác 0,9780; bỏ sót 18 ROI adenoma.

## 7. Bằng chứng (RQ4, rq4-v1)
- Cách chỉ ra patch quan trọng: X4 (làm mờ từng patch), chọn trên val theo deletion AUC thấp nhất (chênh ≤ 0,01 coi là hòa, khi hòa chọn cách rẻ hơn). Deletion AUC trên val: X1 0,7557, X2 0,8080, X3 0,7745, X4 0,7320.
- Bằng chứng đã kiểm chứng: trong 5 patch xếp đầu có tỉ lệ mô ≥ 0,1, patch nào khi làm mờ riêng (Gauss σ = 10 px) làm xác suất của lớp dự đoán giảm ít nhất τ = 0,0516; τ là phân vị 95 của mức giảm khi làm mờ một patch mô ngẫu nhiên trên val.
- Độ trung thực trên test (1992 ROI đủ mô): deletion AUC 0,7432 (CI95 0,6553–0,8176), thứ tự ngẫu nhiên 0,8541; lợi thế so với ngẫu nhiên 0,1110 (CI95 0,0785–0,1515). Insertion AUC 0,9268, ngẫu nhiên 0,8537.
- Dự đoán adenoma có ít nhất một bằng chứng đã kiểm chứng: val 10,2%, test 11,6% (1246 dự đoán adenoma đủ mô trên test). Vì tỉ lệ này thấp, cổng chỉ dùng để tư vấn: nếu từ chối mọi dự đoán adenoma không có bằng chứng thì độ phủ trên test chỉ còn 30,7% (thay vì 79,1%) và độ nhạy trên các ca được chấp nhận là 0,6949 (thay vì 0,9837).
- Độ ổn định giữa 5 seed trên test: Spearman 0,3760, IoU top-5 0,2925.
- Kiểm tra 50 patch bằng chứng chọn ngẫu nhiên trên test: mô 35, nền 11, mực 0, artifact 0, khác 4; tỉ lệ rơi vào nền, mực hoặc artifact 22,0% (CI95 Wilson 12,8%–35,2%). Nhãn do mô hình AI (Claude) gán khi xem ảnh ghép các patch, không ẩn mức giảm Δp, dấu kiểm chứng và tỉ lệ mô; chưa được bác sĩ giải phẫu bệnh xem lại. Chi tiết: docs/reports/rq4/NHAN_XET.md.
- Bằng chứng cho biết vùng ảnh ảnh hưởng tới quyết định của mô hình, không phải vùng tổn thương đã được bác sĩ xác nhận; CAMEL không có mặt nạ pixel nên chưa đo được định vị.

## 8. Giới hạn
- Chỉ huấn luyện và đánh giá trên CAMEL; chưa kiểm chứng ngoài bộ dữ liệu này, chưa độc lập theo bệnh nhân.
- Lượng mô tự nó đã dự đoán nhãn khá tốt (mục 4), vì vậy bằng chứng cần được kiểm tra không chỉ là "nhiều mô".
- "Bằng chứng đã kiểm chứng" nghĩa là vùng ảnh ảnh hưởng đến quyết định của mô hình, không có nghĩa là vùng đó đúng về mặt bệnh học.
- ECE và ngưỡng được chọn trên val; tập test chỉ dùng để báo cáo.

## 9. Giấy phép và phát hành
- Virchow2 được phát hành theo CC-BY-NC-ND 4.0, chỉ dùng cho nghiên cứu học thuật phi thương mại; không phân phối lại trọng số. Mô hình huấn luyện trên đầu ra của Virchow2 được coi là sản phẩm phái sinh, không dùng thương mại.
- Repo và Docker image không chứa trọng số Virchow2; người dùng tự xin quyền truy cập trên Hugging Face và tải bằng token của mình.

## 10. Truy vết
| Seed | Checkpoint | SHA256 | Epoch |
|---|---|---|---|
| 42 | `runs\virchow2_s42\best.pt` | `c11ba49254b774f0…` | 2 |
| 43 | `runs\virchow2_s43\best.pt` | `8aef571ab6f192e5…` | 1 |
| 44 | `runs\virchow2_s44\best.pt` | `b8697ea09d94c2f7…` | 2 |
| 45 | `runs\virchow2_s45\best.pt` | `a7f92e1f7924c397…` | 1 |
| 46 | `runs\virchow2_s46\best.pt` | `3638d16ac4a3aa60…` | 3 |

- Cấu hình đặc trưng: `b7405194c69fc7c6…`; manifest `fb2d86a8c6862d21…`; split `30d4f659771a1c26…`.
- Quy tắc quyết định: decision_rule.json, nguồn calibration `b55e4baf3d74…`, thresholds `19f3b2aa771d…`, tissue_gate `44b8324244b5…`.
