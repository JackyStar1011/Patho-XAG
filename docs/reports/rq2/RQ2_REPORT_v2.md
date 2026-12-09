# BÁO CÁO KẾT QUẢ RQ2

## 1. Các thí nghiệm theo proposal

RQ2 hỏi: đã chia ROI thành 25 patch rồi, aggregator (mô hình tổng hợp features của các patch) nào giúp phân loại Normal/Adenoma tốt hơn? Kết quả chọn TransMIL cho RQ3, dựa trên mean validation AUROC.

Giữ frozen ResNet-50 encoder (không cập nhật trọng số), cache [25, 2048] và data split v2 của RQ1. Chỉ aggregator và classifier được train. Cả 25 patch đều được giữ, mask toàn True; không image augmentation, stain normalization hoặc tissue filtering.

![Hình 1. Pipeline RQ2 đã triển khai. Sơ đồ tự vẽ; frozen encoder không đồng nghĩa toàn bộ mô hình không được train.](figures/pipeline.png)

| Mã | Aggregator | Cách tổng hợp features |
| --- | --- | --- |
| C1 | Mean | Lấy trung bình features của 25 patch. |
| C2 | Max | Lấy giá trị lớn nhất theo từng chiều feature. |
| C3 | Gated ABMIL | Học attention weights để gộp các patch. |
| C4 | CLAM-SB | Attention và instance loss để học patch nổi bật. |
| C5 | TransMIL | Học quan hệ giữa patch bằng attention và thông tin vị trí. |

Đã hoàn thành 25 runs: 5 cấu hình × 5 seed (42–46), gồm cả C4/C5 tùy chọn trong proposal. Ba ABMIL runs seed 42–44 được dùng lại từ RQ1 sau đối chiếu protocol; 22 runs chính thức còn lại chạy mới.

Mean/Max pooling thực hiện sau projection 2048→512. CLAM-SB dùng top/bottom k=3, loss = 0,7 bag loss + 0,3 instance loss, không subtyping. Vì khác cả kiến trúc và loss, đây là so sánh các phương pháp aggregation, không chỉ thay một phép gộp.

Train bằng AdamW, LR 1e-4, weight decay 1e-4, batch 64, tối đa 50 epoch, early stopping patience 10 theo validation AUROC. Checkpoint và decision threshold được chọn trên validation; test chỉ dùng báo cáo cuối.

## 2. Kết quả trên tập test

Các số là mean ± sample standard deviation của 5 seed. AUROC là chỉ số chính; AUPRC được tính bằng average precision. F1 cân bằng precision và recall; Sensitivity đo khả năng nhận ra Adenoma, Specificity đo khả năng nhận đúng Normal. Accuracy phụ thuộc threshold đã chọn trên validation.

| Cấu hình | AUROC | AUPRC | F1 |
| --- | --- | --- | --- |
| TransMIL | 0.9513 ± 0.0035 | 0.9711 ± 0.0020 | 0.9025 ± 0.0028 |
| Max | 0.9477 ± 0.0005 | 0.9675 ± 0.0005 | 0.8948 ± 0.0040 |
| ABMIL | 0.9482 ± 0.0010 | 0.9673 ± 0.0006 | 0.8994 ± 0.0009 |
| CLAM-SB | 0.9487 ± 0.0013 | 0.9680 ± 0.0009 | 0.8982 ± 0.0012 |
| Mean | 0.9250 ± 0.0013 | 0.9551 ± 0.0006 | 0.8691 ± 0.0013 |

| Cấu hình | Sensitivity | Specificity | Accuracy |
| --- | --- | --- | --- |
| TransMIL | 0.8785 ± 0.0133 | 0.8978 ± 0.0247 | 0.8862 ± 0.0038 |
| Max | 0.8730 ± 0.0133 | 0.8830 ± 0.0126 | 0.8770 ± 0.0036 |
| ABMIL | 0.8802 ± 0.0100 | 0.8848 ± 0.0175 | 0.8820 ± 0.0014 |
| CLAM-SB | 0.8824 ± 0.0039 | 0.8766 ± 0.0099 | 0.8801 ± 0.0019 |
| Mean | 0.8531 ± 0.0065 | 0.8352 ± 0.0158 | 0.8459 ± 0.0026 |

![Hình 2. Test AUROC của 5 aggregator. Thanh ngang là ±1 SD giữa seed, không phải CI 95%; các chấm nhỏ là từng seed.](figures/auroc.png)

TransMIL có test AUROC trung bình cao nhất: 0,9513; ABMIL đạt 0,9482. Chênh lệch +0,0031 không có nghĩa Accuracy tăng 0,31 điểm phần trăm. Accuracy tương ứng là 88,62% và 88,20%, chênh khoảng 0,42 điểm phần trăm.

Mean thấp nhất với AUROC 0,9250. Max đạt 0,9477, gần ABMIL và CLAM-SB. Thứ tự trong bảng được sắp theo mean validation AUROC, không dùng test để chọn cấu hình.

## 3. So sánh và giải thích

| So với ABMIL | ΔAUROC | Δ > 0 | CI > 0 | CI < 0 |
| --- | --- | --- | --- | --- |
| TransMIL | +0.0031 | 4/5 | 1/5 | 0/5 |
| Max | -0.0005 | 1/5 | 0/5 | 0/5 |
| CLAM-SB | +0.0005 | 4/5 | 0/5 | 0/5 |
| Mean | -0.0231 | 0/5 | 0/5 | 5/5 |

ΔAUROC = model − ABMIL. “Δ > 0” là số seed có điểm cao hơn; “CI > 0” hoặc “CI < 0” đếm seed có toàn bộ CI 95% của chênh lệch nằm trên hoặc dưới 0. Mỗi CI dùng 2.000 WSI-level bootstrap samples (lấy lại cả WSI để giữ các ROI cùng nhóm đi cùng nhau).

Mean kém ABMIL ở cả 5 seed và cả 5 CI nằm dưới 0. Việc cho mọi patch đóng góp ngang nhau có thể làm loãng features hữu ích; đây là cách giải thích phù hợp với kết quả, chưa phải bằng chứng trực tiếp rằng attention đã chọn đúng vùng bệnh.

Max và CLAM-SB gần ABMIL; CI của chênh lệch đều chứa 0. TransMIL cao hơn ABMIL ở 4/5 seed, nhưng chỉ 1/5 CI hoàn toàn trên 0. Do đó có thể chọn TransMIL theo validation, nhưng chưa kết luận nó vượt ABMIL chắc chắn trong mọi điều kiện.

Bảng dưới tính lại theo cách gộp 5 seed (`docs/reports/stats/ci_main.md`), cách tính như RQ1: lấy trung bình dự đoán của 5 lần chạy cho từng ROI; khoảng tin cậy 95% bằng bootstrap theo WSI có hiệu chỉnh BCa.

| So sánh | Tập | Chênh lệch AUROC | Khoảng tin cậy 95% | Cách đọc |
| --- | --- | --- | --- | --- |
| TransMIL − ABMIL | test | +0.0077 | [+0.0005; +0.0119] | TransMIL cao hơn, nhưng cận dưới sát 0 |
| TransMIL − Max | test | +0.0085 | [+0.0020; +0.0162] | TransMIL cao hơn |
| TransMIL − Max | val | +0.0038 | [-0.0006; +0.0081] | Chưa phân định |

Gộp seed làm TransMIL tăng nhiều hơn các aggregator khác (test AUROC từ 0.9513, trung bình từng seed, lên 0.9565), có lẽ vì các seed của TransMIL khác nhau nhiều hơn (SD 0.0035 so với 0.0010 của ABMIL). Do đó chênh lệch gộp seed lớn hơn chênh lệch ở bảng đầu mục 3 (+0.0031 so với ABMIL). Hai dòng test chỉ để báo cáo, không dùng để chọn mô hình, và chưa hiệu chỉnh đa so sánh.

TransMIL giữ hai Nyström attention blocks và PPEG (thành phần đưa thông tin vị trí vào features), dùng 16 landmarks cho 25 patch + CLS token. Đã sửa phép khởi tạo Nyström pinv để tính riêng từng bag, tránh prediction phụ thuộc ROI khác trong batch. Cả 5 seed TransMIL được chạy lại; 5 lượt sơ bộ được lưu riêng và loại khỏi kết quả cuối.

SD phản ánh dao động giữa lần train; CI theo WSI phản ánh bất định do mẫu test. Các so sánh nhiều cặp mang tính thăm dò, p-value chưa điều chỉnh multiple comparisons. DeLong test chỉ tham khảo vì ROI cùng WSI có thể tương quan.

## 4. Kết luận

1. RQ2 đã hoàn thành đủ main và optional. Mean không phải lựa chọn tốt trong thí nghiệm này; Max, ABMIL, CLAM-SB và TransMIL gần nhau hơn.

2. Chọn corrected TransMIL cho RQ3 theo mean validation AUROC, đúng quy tắc chọn đã định trước; giữ protocol còn lại để tập trung so sánh encoder. Trên validation, TransMIL và Max gần như hòa: mean val AUROC 0.96785 ± 0.00189 so với 0.96780 ± 0.00022. Khi gộp 5 seed, TransMIL cao hơn Max 0.0038 trên validation, nhưng khoảng tin cậy 95% từ -0.0006 đến 0.0081 chứa 0. Vì vậy TransMIL được chọn theo quy tắc, không phải vì vượt trội rõ rệt so với Max. ABMIL tiếp tục là baseline mạnh.

3. Kết luận giới hạn ở CAMEL/split v2. WSI ID suy từ filename; chưa xác minh patient-level independence hoặc khả năng tổng quát trên dataset khác.

Nguồn kết quả: metrics/metrics_per_seed.csv và comparisons.json; cấu hình từng run trong local run outputs/runs/. Hình tự dựng từ protocol và dữ liệu thực nghiệm, không dùng ảnh minh họa như bằng chứng định vị.
