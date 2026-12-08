# Nhận xét khi xem ảnh ghép

Nguồn: outputs/final/data_checks/ (step6_data_checks.py), đối chiếu thêm với data/metadata/v2. Ô trong ảnh ghép đánh số từ trái sang phải, từ trên xuống dưới.

## 1. blank_adenoma.jpg: 35 ROI gần trống mang nhãn Adenoma

Số liệu:
- 107 ROI gần trống (cả 25 patch có dưới 10% mô); 35 ROI mang nhãn Adenoma, 72 ROI nhãn Normal.
- 35 ROI Adenoma gần trống theo split: train 27, val 4, test 4; đến từ 23 WSI khác nhau.
- Lượng mô trung bình của 35 ROI: 0,0010–0,0077 (trung vị 0,0032).
- Cả 107 ROI gần trống có lượng mô dưới 0,0084 < tissue_min = 0,05, nên mọi ROI gần trống ở val/test đều bị từ chối (insufficient_tissue).

Quan sát bằng mắt:
- Không có mô: 7 ô. Kính trắng hoàn toàn: ô 11, 19. Chỉ có bọt khí hoặc bụi mờ do lệch tiêu cự: ô 2, 7, 22, 23, 24.
- Chỉ có mẩu mô nhỏ ở mép hoặc góc, hoặc mảnh vụn và hồng cầu: 28 ô.
- Có mô rõ: 0 ô → khảo sát Otsu không bỏ sót mô thật ở nhóm này.
- 8 ROI val/test có xác suất đã hiệu chỉnh 0,05–0,91; hai ROI cao nhất (ô 15, P = 0,91; ô 21, P = 0,89) có một mẩu mô tím ở góc. Cả 8 đều bị cổng mô chặn.

Kết luận: nhãn được gán theo vùng khoanh trên WSI, không theo nội dung từng ROI; ROI cắt ở mép vùng khoanh có thể gần như không có mô nhưng vẫn mang nhãn Adenoma. Đây là nhiễu nhãn của bộ dữ liệu. Cổng lượng mô loại các ROI này trước khi mô hình kết luận.

## 2. nearest_pairs.jpg: 30 cặp val/test – train giống nhau nhất

- Cặp 1–10 (cosine 0,9942–0,9991): ROI test của WSI 000123 và ROI train của WSI 000092 có cùng tọa độ, và hai ảnh trông giống hệt nhau (cùng hình dạng tuyến, vết rách, mảng hồng cầu) → cùng một mô. Đối chiếu metadata: cả 12/12 ROI của WSI 000123 (test) trùng tọa độ với WSI 000092 (train), tỉ lệ mô từng patch lệch < 0,03 → nhiều khả năng cùng một lam kính mang hai mã WSI.
- 4/12 ROI có nhãn mâu thuẫn trên cùng vùng mô (test Adenoma, train Normal). Dự đoán của mô hình:
  - 21760_3840: P = 0,232 → từ chối (uncertain)
  - 21760_5120: P = 0,830 → từ chối (uncertain)
  - 21760_6400: P = 0,219 → từ chối (uncertain)
  - 23040_5120: P = 0,038 → nhận, dự đoán Normal (tính là bỏ sót Adenoma; khớp nhãn bên train)
  → 3/4 ROI mâu thuẫn nhãn rơi vào vùng bất định; ít nhất 1 trong 18 ca bỏ sót Adenoma trên test có thể là lỗi nhãn.
- 8 ROI Normal còn lại của WSI 000123: được nhận, dự đoán đúng (P = 0,003–0,024).
- Ảnh hưởng: 12 ROI test (0,55%) trùng mô với train. AUROC test khi bỏ WSI 000123: 0,9804 (giữ tất cả 0,9802); bỏ 9 ROI cosine ≥ 0,995: 0,9802; bỏ 11 ROI cosine ≥ 0,99: 0,9803 → rò rỉ không làm kết quả cao lên. Không đổi split (đã đóng băng); nêu ở phần hạn chế.
- Cặp val 000158 – train 000050 (cặp 12–15, 18–20, 22–23, 27; cosine 0,989–0,993, khác tọa độ): không có mô, chỉ có nền kính với vệt mép lam/mép lamen → giống nhau vì cùng kiểu nhiễu nền, không phải ảnh trùng. Tuy vậy khảo sát Otsu tính các ROI này có 10–58% mô (ngưỡng Otsu chỉ 10–18), nên chúng lọt qua cổng mô (0,05). Đây là hạn chế của cách đo lượng mô bằng Otsu theo từng ROI: ảnh không có mô nhưng có vệt nhiễu và nền ngả vàng có thể bị đếm là mô. Các ROI này đều mang nhãn Normal.
- Các cặp còn lại (11, 16, 17, 21, 24–26, 28–30; cosine 0,989–0,993): phần lớn là nền kính với mẩu mô ở mép, mẩu mô hai bên khác nhau → chỉ giống vì nhiều nền, không trùng.
- Quét toàn bộ metadata theo tọa độ và tỉ lệ mô từng patch: ngoài cặp 000123/000092, không có ROI val/test nào khác trùng một ROI train.

## 3. Ghi vào phần hạn chế của báo cáo
- Nhiễu nhãn: 35 ROI gần như không có mô mang nhãn Adenoma; 4 ROI cùng vùng mô nhưng nhãn khác nhau giữa WSI 000123 và 000092.
- Rò rỉ nhỏ giữa split: WSI test 000123 trùng mô với WSI train 000092 (12 ROI); không ảnh hưởng AUROC (0,9802 → 0,9804 khi bỏ).
- Lượng mô liên quan tới nhãn (AUROC chỉ dùng lượng mô: val 0,7315, test 0,7435); mô hình không dựa vào yếu tố này (AUROC test tăng từ 0,9802 lên 0,9847 khi bỏ dần ROI ít mô).
- Cổng mô dựa trên Otsu từng ROI có thể để lọt ảnh chỉ có nền kính và vệt mép lam (ví dụ WSI 000158); hướng cải tiến: thêm ngưỡng bão hòa tối thiểu tuyệt đối.