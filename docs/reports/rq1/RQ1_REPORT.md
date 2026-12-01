# Báo cáo kết quả RQ1

## 1. Các thí nghiệm theo proposal

RQ1 hỏi: dùng nguyên ROI 1280×1280 hay chia thành 25 patch 256×256 rồi gộp lại thì phân loại tốt hơn?

E1 — Chính: so sánh whole ROI 1280 với 25 patch + gated ABMIL, cùng ResNet-50 đóng băng. Bộ đọc ảnh giữ nguyên; bộ phân loại và ABMIL vẫn được huấn luyện.

E2 — Bổ sung: lặp lại E1 nhưng mở layer4 để học thêm ở cả hai nhánh, giữ cố định thống kê BatchNorm. Mục đích là xem fine-tuning có làm thay đổi kết luận E1 không.

E3 — Bổ sung: so sánh whole ROI 1280/640/320 với encoder đóng băng. Kết quả 1280 dùng lại từ E1.

Đã hoàn thành 18 lượt: 6 cấu hình × 3 seed (42, 43, 44). Seed là cách khởi tạo ngẫu nhiên khác nhau, giúp kiểm tra độ ổn định qua nhiều lần chạy.

Theo bảng 7.4, đã có C0 (whole 1280), C3 (ABMIL), C0b/C0c (whole 640/320). RQ1 đã đủ theo thiết kế chốt sau proposal. Tuy nhiên, mục 7.2 trong DOCX còn mô tả fine-tune ở cả ba độ phân giải; thực tế 640/320 chỉ chạy đóng băng. E2 chỉ mở layer4, chưa phải F1 fine-tune toàn bộ mô hình cuối.

Tất cả dùng cùng split v2 sau loại trùng, không augmentation, không chuẩn hóa màu nhuộm và giữ đủ 25 patch. Checkpoint và ngưỡng quyết định được chọn trên validation, rồi giữ cố định để đánh giá test.

## 2. Kết quả trên tập test

Các số là trung bình ± độ lệch chuẩn của 3 seed. Độ lệch chuẩn nhỏ nghĩa là kết quả ít dao động giữa các lần chạy. Mỗi cấu hình trong bảng đều có 3 seed.

AUROC là chỉ số chính, thể hiện khả năng phân biệt Normal và Adenoma qua nhiều ngưỡng; AUROC 0.95 không có nghĩa là đoán đúng 95%. AUPRC phản ánh chất lượng nhận diện Adenoma khi thay đổi ngưỡng. F1 cân bằng giữa tìm đúng và tìm đủ Adenoma.

Độ nhạy là tỷ lệ nhận ra Adenoma trong các ROI Adenoma thật. Độ đặc hiệu là tỷ lệ nhận đúng Normal trong các ROI Normal thật. Accuracy là tỷ lệ dự đoán đúng trên toàn bộ test ở ngưỡng đã chọn; 0.9048 tương ứng 90.48%. Các chỉ số càng cao càng tốt.

| Cấu hình | AUROC | AUPRC | F1 |
|---|---|---|---|
| E1: Whole 1280 | 0.9338 ± 0.0011 | 0.9598 ± 0.0005 | 0.8798 ± 0.0019 |
| E1: Patches + ABMIL | 0.9476 ± 0.0009 | 0.9670 ± 0.0007 | 0.8996 ± 0.0009 |
| E2: Whole fine-tune | 0.9559 ± 0.0022 | 0.9751 ± 0.0015 | 0.9198 ± 0.0028 |
| E2: ABMIL fine-tune | 0.9524 ± 0.0075 | 0.9721 ± 0.0041 | 0.9031 ± 0.0079 |
| E3: Whole 640 | 0.9333 ± 0.0003 | 0.9590 ± 0.0002 | 0.8790 ± 0.0011 |
| E3: Whole 320 | 0.9331 ± 0.0023 | 0.9596 ± 0.0010 | 0.8786 ± 0.0033 |

| Cấu hình | Độ nhạy | Độ đặc hiệu | Accuracy |
|---|---|---|---|
| E1: Whole 1280 | 0.8695 ± 0.0050 | 0.8396 ± 0.0048 | 0.8575 ± 0.0018 |
| E1: Patches + ABMIL | 0.8858 ± 0.0051 | 0.8750 ± 0.0113 | 0.8815 ± 0.0017 |
| E2: Whole fine-tune | 0.9107 ± 0.0020 | 0.8960 ± 0.0114 | 0.9048 ± 0.0037 |
| E2: ABMIL fine-tune | 0.8906 ± 0.0162 | 0.8777 ± 0.0288 | 0.8854 ± 0.0096 |
| E3: Whole 640 | 0.8802 ± 0.0023 | 0.8168 ± 0.0007 | 0.8548 ± 0.0012 |
| E3: Whole 320 | 0.8534 ± 0.0111 | 0.8663 ± 0.0285 | 0.8586 ± 0.0056 |

## 3. So sánh và giải thích

E1: patches + ABMIL tốt hơn khi encoder đóng băng. AUROC tăng từ 0.9338 lên 0.9476, tức tăng 0.0138. Accuracy tăng từ 85.75% lên 88.15%, tương đương 2.40 điểm phần trăm. F1, độ nhạy và độ đặc hiệu cũng tăng.

Cả 3 seed đều nghiêng về ABMIL. Khoảng tin cậy 95% của chênh lệch AUROC, lấy mẫu lại theo WSI, đều nằm trên 0. Có thể hiểu: khi giữ nguyên bộ đọc ảnh, đọc từng vùng rồi học cách gộp thông tin hiệu quả hơn trong thí nghiệm này. Tuy nhiên, E1 thay đổi cả cách chia ảnh lẫn cách gộp, nên chưa tách riêng đóng góp của từng yếu tố.

E2: fine-tuning làm thay đổi thứ hạng trung bình. Whole ROI đạt AUROC 0.9559 và accuracy 90.48%; ABMIL đạt 0.9524 và 88.54%. Điểm trung bình tăng ở cả hai nhánh so với bản đóng băng.

Whole ROI có điểm trung bình cao nhất, nhưng chưa đủ cơ sở khẳng định chắc chắn hơn ABMIL fine-tune: khoảng tin cậy theo WSI của chênh lệch AUROC đều chứa 0, và một seed vẫn nghiêng về ABMIL. ABMIL fine-tune cũng dao động giữa các seed nhiều hơn bản đóng băng. Vì vậy, không thể nói patches luôn tốt hơn whole ROI.

E3: AUROC ở 1280/640/320 lần lượt là 0.9338 / 0.9333 / 0.9331. Chênh lệch quan sát được nhỏ, trong khi ảnh nhỏ chạy nhanh hơn. Chưa có kiểm định tương đương để khẳng định ba mức hoàn toàn ngang nhau; kết quả này chỉ áp dụng khi encoder đóng băng.

Benchmark encoder + head trên T4 ghi nhận khoảng 87 / 21 / 7 ms mỗi ROI ở 1280/640/320, chưa tính đọc và tiền xử lý ảnh. Đây là phép đo ngắn, không phải cam kết tốc độ cho mọi môi trường.

Chi tiết kiểm định được lưu trong comparisons.json. Bootstrap theo WSI là căn cứ chính; DeLong chỉ tham khảo thêm vì ROI trong cùng WSI có thể liên quan với nhau.

## 4. Kết luận

1. RQ1 chính đã được trả lời: trên CAMEL với split v2 và encoder đóng băng, 25 patch + gated ABMIL tốt hơn whole ROI 1280 trong cả 3 seed.

2. Fine-tuning có thể thay đổi thứ hạng: whole ROI fine-tune có điểm trung bình cao nhất, nhưng chưa chứng minh chắc chắn hơn ABMIL fine-tune.

3. Whole ROI nhỏ đáng cân nhắc về tốc độ: 640/320 có AUROC gần 1280 khi đóng băng encoder; chưa thể suy rộng sang fine-tuning.

4. Đề xuất cho RQ2: giữ ResNet-50 đóng băng, 25 patch 256×256, cùng cache, split và preprocessing; so sánh Mean, Max, gated ABMIL, CLAM-SB và TransMIL. ABMIL của E1 làm mốc và có thể tái sử dụng nếu giao thức giữ nguyên. Whole ROI fine-tune tiếp tục là baseline mạnh để đối chiếu.

RQ2 hỏi: đã có 25 patch rồi thì gộp thế nào tốt nhất? Vì vậy chỉ thay bộ gộp. Đây là đề xuất bước tiếp theo, chưa phải kết quả RQ2.

Kết luận hiện giới hạn ở CAMEL và split đang dùng. WSI ID được suy ra từ tên file; chưa có patient ID để xác minh độc lập theo bệnh nhân, và chưa đánh giá khả năng tổng quát sang dữ liệu khác.
