# Nhận xét bằng mắt kết quả RQ4

Lần chạy đầy đủ rq4-v1 trên GPU RTX 3090 (đêm 08–09/12/2026), `config_sha256` `0ded1818a0f1…`, không có cờ cảnh báo.
Nhận xét hình thái trong file này là nhận xét không chuyên, chưa được bác sĩ giải phẫu bệnh xác nhận.

## 1. Các con số chính (từ RQ4_REPORT.md)

- τ = 0,0516 (42.900 lượt làm mờ một patch mô ngẫu nhiên trên val); phương pháp thắng X4 (perturbation); deletion AUC trên val: X1 0,7557, X2 0,8080, X3 0,7745, X4 0,7320.
- Test, phương pháp thắng: deletion AUC 0,743 so với ngẫu nhiên 0,854; lợi thế 0,111 (CI95 0,078–0,152).
- Dự đoán adenoma có ít nhất 1 bằng chứng: val 10,2% (1.187 dự đoán), test 11,6% (1.246 dự đoán).
- Độ ổn định trên test: Spearman 0,376, IoU top-5 0,292 (thấp nhất trong bốn phương pháp).
- Đường tắt tự động: patch nền trong top-5 9,0% so với tỉ lệ nền của ROI 20,0%; Grad-CAM trong patch rơi vào nền 35,4% (206 ROI, 1.018 patch).
- Ở σ 5 và 20, phương pháp thắng vẫn có deletion AUC thấp nhất: không. Ở σ 5 có (X4 0,820); ở σ 20 không (X1 0,713 thấp nhất, X4 0,793).
- Cờ cảnh báo: không có.

## 2. Sáu ca minh họa (figures/cases)

| Ảnh | Nhóm | Bằng chứng nằm trên | Đưa vào báo cáo |
|---|---|---|---|
| `image_000082_10240_12800` | đúng adenoma (P = 0,998) | mô tuyến; mọi Δp làm tròn thành 0,00, không patch nào đạt τ | có |
| `image_000164_15360_10240` | đúng adenoma (P = 0,990) | mô tuyến; Δp lớn nhất 0,001, không patch nào đạt τ | không |
| `image_000151_19200_25600` | đúng normal (P = 0,008) | mô đệm và mạch máu; Δp từng patch ≤ 0,004, không đạt τ | có |
| `image_000094_2560_2560` | bất định (nhãn adenoma, P = 0,655) | mô tuyến; 1 patch đạt τ (patch 20, Δp 0,118) | có |
| `image_000164_29440_17920` | sai nhưng chấp nhận (nhãn adenoma, P = 0,035) | mô đệm sợi; Δp top-5 khoảng 0,025, không đạt τ | có |
| `image_000038_39680_38400` | thiếu mô (nhãn normal, P = 0,066) | mẩu mô ở mép, còn lại là nền; 2 patch mô đạt τ (Δp 0,183 và 0,053) | không |

Ca chọn cho báo cáo: `image_000082_10240_12800`, `image_000151_19200_25600`, `image_000094_2560_2560`, `image_000164_29440_17920`.
Lý do: có đủ ca đúng, ca bị từ chối và ca sai; và cho thấy hai hiện tượng chính của RQ4. Một là ở ca tự tin, xác suất bão hòa nên làm mờ một patch gần như không đổi xác suất (ca 000082). Hai là bằng chứng rải trên nhiều patch: từng patch Δp rất nhỏ nhưng làm mờ nhiều patch hạ xác suất từ gần 1,0 xuống khoảng 0,36 (ca 000151).
Hai ca `image_000094_2560_2560` (phần lớn ROI trông giống niêm mạc bình thường) và `image_000164_29440_17920` (chủ yếu mô đệm sợi, không thấy tuyến) có thể là nhiễu nhãn; cần bác sĩ xem lại trước khi trình bày như lỗi của mô hình.

## 3. Gán nhãn 50 patch bằng chứng

Người gán: Claude (mô hình AI của Anthropic), theo yêu cầu của Quỳnh Như ngày 09/12/2026, từ `figures/contact_sheet_evidence.jpg` phóng to từng hàng. Không gán mù: khi gán vẫn thấy Δp, dấu V và tỉ lệ mô. Chưa có bác sĩ giải phẫu bệnh xem lại; nhãn trong repo trùng đúng file Claude gán, không nhãn nào bị sửa.

mo 35, nen 11, muc 0, artifact 0, khac 4; tỉ lệ đường tắt (nen + muc + artifact) 11/50 = 22,0% (CI95 Wilson 12,8%–35,2%).

Nhận xét: không patch đường tắt nào được đánh dấu V. Patch duy nhất có V (stt 33, Δp 0,14) là mô. Loại đường tắt hay gặp nhất là nền: cả 11 patch nền (stt 3, 5, 8, 16, 22, 25, 26, 34, 35, 40, 41) có tỉ lệ mô 0,14–0,36, tức qua được ngưỡng 0,10 nhưng nền chiếm phần lớn diện tích. Không gặp mực hay artifact. Bốn patch "khac" là máu hoặc xuất huyết (stt 11, 31, 44) và một vùng bắt màu hồng đồng nhất (stt 37).

## 4. Kết luận

RQ4 dùng được cho báo cáo và cho Engine: không có cờ, cả bốn phương pháp tốt hơn thứ tự ngẫu nhiên, tái lập khớp RQ3 và Phần B. Bằng chứng đã kiểm chứng không rơi vào nền hay mực trong mẫu 50 patch.

Các hạn chế cần ghi:

- Rất ít bằng chứng vượt τ (11,6% dự đoán adenoma trên test), do Δp đo trên thang xác suất đã bão hòa ở ca tự tin và làm mờ σ = 10 px khá yếu. Vì vậy cổng bằng chứng dùng ở chế độ tư vấn (gắn cờ `no_verified_evidence`, không từ chối); nếu dùng cổng cứng thì độ phủ test còn 0,307.
- X4 kém ổn định nhất giữa 5 seed; thứ hạng phương pháp đổi theo σ.
- 22% patch bằng chứng trong mẫu chủ yếu là nền; Grad-CAM trong patch đặt 35,4% khối lượng lên nền, nên heatmap trong patch cần đọc thận trọng.
- Nhãn 50 patch do AI gán, không mù, chưa có chuyên gia xem lại.
- CAMEL không có mặt nạ pixel nên chưa đo được định vị (pointing game, IoU).
