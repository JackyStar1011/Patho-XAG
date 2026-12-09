# BÁO CÁO KẾT QUẢ RQ3

## 1. Các thí nghiệm theo proposal

RQ3 hỏi: khi giữ TransMIL và cách chia data, pretrained encoder nào trích features tốt hơn cho Normal/Adenoma? Chọn Virchow2 cho bước RQ4 theo mean validation AUROC; test AUROC đạt 0,9774 ± 0,0017.

Đã hoàn thành 35 runs: 7 encoder × 5 seed (42–46). Tất cả encoder đều frozen và ở evaluation mode; TransMIL cùng classifier vẫn được train. Giữ data split v2 sau dedup: 10.051 train, 2.165 validation và 2.185 test ROI; không thay đổi WSI split.

![Hình 1. Pipeline RQ3 đã triển khai. Mỗi encoder tạo cache riêng; cùng cache được tái sử dụng cho 5 seed.](figures/pipeline.png)

| Encoder | Feature D | Checkpoint hoặc cách lấy features |
| --- | --- | --- |
| ResNet-50 | 2048 | Torchvision IMAGENET1K_V2; global average pooling. |
| EfficientNetV2-S | 1280 | Torchvision IMAGENET1K_V1; global average pooling. |
| Swin-T | 768 | Torchvision IMAGENET1K_V1. |
| ConvNeXt-V2 Base | 1024 | FCMAE, fine-tuned ImageNet-22k → ImageNet-1k. |
| UNI gốc | 1024 | CLS token; không phải UNI2-h. |
| Virchow2 | 2560 | CLS + mean patch tokens; bỏ 4 register tokens. |
| Phikon-v2 | 1024 | CLS token. |

Input vẫn là 25 patch 256×256. Sau đó mỗi encoder dùng native preprocessing (resize/crop/normalization inference do checkpoint quy định), không phải stain normalization. Giữ đủ patch, không augmentation/tissue filtering. Encode và train dùng FP32, không AMP.

TransMIL giữ hidden dimension 512 và bản sửa Nyström từ RQ2; input projection thay theo D. AdamW LR 1e-4, weight decay 1e-4, batch train 64, tối đa 50 epoch, patience 10; checkpoint và threshold chỉ chọn trên validation.

## 2. Kết quả trên tập test

Mean ± sample SD của 5 seed. AUROC không phải Accuracy; AUPRC dùng average precision. Thanh sai số ở hình dưới thể hiện SD giữa seed, không phải CI 95% theo WSI.

| Cấu hình | AUROC | AUPRC | F1 |
| --- | --- | --- | --- |
| Virchow2 | 0.9774 ± 0.0017 | 0.9852 ± 0.0013 | 0.9353 ± 0.0028 |
| Phikon-v2 | 0.9711 ± 0.0004 | 0.9830 ± 0.0003 | 0.9283 ± 0.0028 |
| UNI | 0.9702 ± 0.0018 | 0.9823 ± 0.0011 | 0.9265 ± 0.0019 |
| ResNet-50 | 0.9502 ± 0.0043 | 0.9692 ± 0.0029 | 0.8978 ± 0.0071 |
| ConvNeXt-V2 Base | 0.9477 ± 0.0029 | 0.9701 ± 0.0017 | 0.8950 ± 0.0030 |
| EfficientNetV2-S | 0.9464 ± 0.0031 | 0.9693 ± 0.0015 | 0.8974 ± 0.0062 |
| Swin-T | 0.9474 ± 0.0043 | 0.9665 ± 0.0032 | 0.8987 ± 0.0075 |

| Cấu hình | Sensitivity | Specificity | Accuracy |
| --- | --- | --- | --- |
| Virchow2 | 0.9234 ± 0.0090 | 0.9234 ± 0.0104 | 0.9234 ± 0.0030 |
| Phikon-v2 | 0.9166 ± 0.0111 | 0.9129 ± 0.0113 | 0.9151 ± 0.0026 |
| UNI | 0.9153 ± 0.0130 | 0.9095 ± 0.0231 | 0.9130 ± 0.0027 |
| ResNet-50 | 0.8820 ± 0.0161 | 0.8757 ± 0.0473 | 0.8795 ± 0.0109 |
| ConvNeXt-V2 Base | 0.8591 ± 0.0092 | 0.9093 ± 0.0180 | 0.8792 ± 0.0038 |
| EfficientNetV2-S | 0.8808 ± 0.0150 | 0.8766 ± 0.0467 | 0.8791 ± 0.0100 |
| Swin-T | 0.8849 ± 0.0111 | 0.8736 ± 0.0273 | 0.8804 ± 0.0095 |

![Hình 2. Test AUROC và dao động giữa 5 seed. Foundation encoders dùng pretrained histopathology features đạt điểm cao trong thí nghiệm này.](figures/auroc.png)

Virchow2 có AUROC 0,9774 và Accuracy 92,34%. Phikon-v2 và UNI đạt AUROC 0,9711 và 0,9702; native ResNet-50 đạt 0,9502. So với native ResNet-50, Virchow2 tăng khoảng 0,0272 AUROC và 4,39 điểm phần trăm Accuracy.

## 3. So sánh và giải thích

| So với ResNet-50 | ΔAUROC | Δ > 0 | CI > 0 | CI < 0 |
| --- | --- | --- | --- | --- |
| Virchow2 | +0.0272 | 5/5 | 5/5 | 0/5 |
| Phikon-v2 | +0.0209 | 5/5 | 5/5 | 0/5 |
| UNI | +0.0200 | 5/5 | 5/5 | 0/5 |
| ConvNeXt-V2 Base | -0.0025 | 1/5 | 0/5 | 1/5 |
| EfficientNetV2-S | -0.0038 | 1/5 | 0/5 | 0/5 |
| Swin-T | -0.0028 | 2/5 | 0/5 | 1/5 |

ΔAUROC = encoder − native ResNet-50. Mỗi hàng tổng hợp 5 so sánh cùng seed. CI dùng 2.000 WSI-level bootstrap samples từng seed; không phải CI gộp qua 5 seed. Xem comparisons.json để đọc từng khoảng cụ thể.

UNI, Virchow2 và Phikon-v2 được pretrained trên ảnh mô bệnh học. Việc chúng có điểm cao hơn nhóm encoder ImageNet cho thấy representation chuyên ngành phù hợp với CAMEL trong thiết kế này. Tuy nhiên, các model còn khác dữ liệu pretraining, kích thước và preprocessing, nên chưa thể quy toàn bộ chênh lệch cho riêng kiến trúc hoặc dataset pretraining.

Virchow2 đứng đầu validation và test trung bình. Native ResNet-50 đạt khoảng 0,9502; ba model ImageNet còn lại không cải thiện điểm trung bình so với mốc này. Model mới hơn hoặc lớn hơn không tự đảm bảo tốt hơn trên mọi bài toán.

Virchow2 cao hơn Phikon-v2 khoảng 0,0063 AUROC và UNI khoảng 0,0072. Đây là chênh lệch quan sát được; các kiểm định đã định trước so với ResNet-50 không thay thế kiểm định trực tiếp giữa ba foundation encoders. Không tuyên bố Virchow2 vượt hai model đó có ý nghĩa thống kê nếu chưa kiểm định riêng.

Native ResNet-50 trong RQ3 đã được encode/train lại: resize cạnh ngắn 232 rồi center crop 224, còn RQ2 đưa patch 256 trực tiếp vào encoder. Vì vậy không dùng cache cũ làm baseline RQ3 và không xem điểm hai RQ là cùng một cấu hình.

RQ2 dùng Tesla T4, RQ3 dùng RTX 3090. Đổi GPU không làm mất giá trị so sánh trong từng RQ; có thể có sai khác số học nhỏ. Không so trực tiếp thời gian chạy T4 và RTX 3090 để kết luận encoder nào nhanh hơn. Batch encode được benchmark theo từng encoder; batch train giữ 64.

## 4. Kết luận

1. RQ3 đã hoàn thành 35 runs và đủ 7 cache. Chọn Virchow2 + corrected TransMIL theo mean validation AUROC. Phikon-v2 và UNI là các cấu hình đối chiếu có điểm tốt.

2. RQ4 phải giải thích đúng pipeline Virchow2 + TransMIL, giữ native preprocessing, tọa độ và ảnh gốc. Attention heatmap chưa tự chứng minh patch là vùng bệnh; cần kiểm chứng bằng perturbation/blur và các phép đo của RQ4.

3. Kết luận giới hạn ở CAMEL/split v2; chưa có kiểm chứng patient-level hay dataset ngoài. Bootstrap theo WSI là căn cứ chính; DeLong/p-value thăm dò chưa điều chỉnh multiple comparisons.

Nguồn kết quả: metrics/metrics_per_seed.csv và comparisons.json. Bản đầy đủ đã kiểm tra checksum nằm ở Drive capstone_project/rq3/. Sơ đồ và biểu đồ tự dựng từ protocol/kết quả, không phải hình trích từ paper.

## 5. Bảng bổ sung (5 file trong docs/reports/final/rq3_addendum/)

### 5.1. Kết quả validation và test của 7 encoder

Trung bình ± SD của 5 seed; các hàng sắp theo mean validation AUROC (tiêu chí chọn cấu hình).

| Encoder | Val AUROC | Test AUROC | AUPRC | F1 | Sensitivity | Specificity | Accuracy |
|---|---|---|---|---|---|---|---|
| Virchow2 | 0,9843 ± 0,0008 | 0,9774 ± 0,0017 | 0,9852 ± 0,0013 | 0,9353 ± 0,0028 | 0,9234 ± 0,0090 | 0,9234 ± 0,0104 | 0,9234 ± 0,0030 |
| Phikon-v2 | 0,9799 ± 0,0010 | 0,9711 ± 0,0004 | 0,9830 ± 0,0003 | 0,9283 ± 0,0028 | 0,9166 ± 0,0111 | 0,9129 ± 0,0113 | 0,9151 ± 0,0026 |
| UNI | 0,9770 ± 0,0014 | 0,9702 ± 0,0018 | 0,9823 ± 0,0011 | 0,9265 ± 0,0019 | 0,9153 ± 0,0130 | 0,9095 ± 0,0231 | 0,9130 ± 0,0027 |
| ResNet-50 | 0,9682 ± 0,0019 | 0,9502 ± 0,0043 | 0,9692 ± 0,0029 | 0,8978 ± 0,0071 | 0,8820 ± 0,0161 | 0,8757 ± 0,0473 | 0,8795 ± 0,0109 |
| ConvNeXt-V2 Base | 0,9659 ± 0,0017 | 0,9477 ± 0,0029 | 0,9701 ± 0,0017 | 0,8950 ± 0,0030 | 0,8591 ± 0,0092 | 0,9093 ± 0,0180 | 0,8792 ± 0,0038 |
| EfficientNetV2-S | 0,9655 ± 0,0012 | 0,9464 ± 0,0031 | 0,9693 ± 0,0015 | 0,8974 ± 0,0062 | 0,8808 ± 0,0150 | 0,8766 ± 0,0467 | 0,8791 ± 0,0100 |
| Swin-T | 0,9654 ± 0,0017 | 0,9474 ± 0,0043 | 0,9665 ± 0,0032 | 0,8987 ± 0,0075 | 0,8849 ± 0,0111 | 0,8736 ± 0,0273 | 0,8804 ± 0,0095 |

### 5.2. So sánh trực tiếp giữa ba foundation model

Ghép cặp trên cùng 2.185 ROI test; ensemble là trung bình logit của seed 42–46. Khoảng tin cậy 95% bằng bootstrap theo cụm WSI (2.000 mẫu, khoảng phân vị). Ba phép so sánh chưa hiệu chỉnh đa so sánh; p-value DeLong trong `direct_comparisons.json` chỉ mang tính thăm dò.

| So sánh | ΔAUROC (gộp 5 seed) | CI95 theo WSI | Seed Δ>0 | Seed CI>0 |
|---|---|---|---|---|
| Virchow2 − Phikon-v2 | 0,0051 | [-0,0041; 0,0152] | 5/5 | 0/5 |
| Virchow2 − UNI | 0,0054 | [-0,0046; 0,0160] | 5/5 | 1/5 |
| Phikon-v2 − UNI | 0,0003 | [-0,0022; 0,0031] | 3/5 | 0/5 |


### 5.3. Tốc độ mã hóa của từng encoder

Chỉ tính bước forward của encoder (FP32, không AMP) trên RTX 3090, đo bằng `tune.py` trên các bản sao của một patch; không gồm thời gian đọc ảnh và TransMIL.

| Encoder | Batch | Patch/giây | ms/ROI (25 patch) | VRAM đỉnh (MiB) |
|---|---|---|---|---|
| ResNet-50 | 256 | 1141,9 | 21,9 | 2786 |
| Swin-T | 128 | 733,0 | 34,1 | 1956 |
| EfficientNetV2-S | 128 | 367,9 | 67,9 | 2671 |
| ConvNeXt-V2 Base | 128 | 313,7 | 79,7 | 3357 |
| UNI | 256 | 126,6 | 197,4 | 3682 |
| Phikon-v2 | 256 | 126,1 | 198,3 | 4110 |
| Virchow2 | 256 | 46,1 | 542,6 | 7373 |

### 5.4. Phần patch mà mỗi encoder thực sự nhìn thấy

Lấy từ phép biến đổi ảnh (transform) ghi trong cấu hình đặc trưng của RQ3 (nguồn `features`) hoặc trong kế hoạch benchmark (nguồn `benchmark`); cả hai sinh ra từ cùng một hàm tạo encoder. Với Virchow2, hai nguồn khớp nhau.

| Encoder | Resize (cạnh ngắn) | Center crop | Phần cạnh patch được nhìn | Phần diện tích | Nguồn |
|---|---|---|---|---|---|
| ResNet-50 | 232 | 224 | 96,6% | 93,2% | benchmark |
| EfficientNetV2-S | 384 | 384 | 100,0% | 100,0% | benchmark |
| Swin-T | 232 | 224 | 96,6% | 93,2% | benchmark |
| ConvNeXt-V2 Base | 256 | không | 100,0% | 100,0% | benchmark |
| UNI | 224 | không | 100,0% | 100,0% | benchmark |
| Virchow2 | 224 | không | 100,0% | 100,0% | features |
| Phikon-v2 | 224 | 224 | 100,0% | 100,0% | benchmark |

### 5.5. Giấy phép của Virchow2 và UNI

Virchow2 (Paige) được phát hành theo giấy phép CC-BY-NC-ND 4.0, chỉ dùng cho nghiên cứu học thuật phi thương mại và phải ghi công tác giả. Điều khoản tải về yêu cầu không phân phối, công bố hay sao chép lại mô hình; các mô hình phái sinh, kể cả mô hình huấn luyện trên đầu ra của Virchow2 như phần TransMIL của nhóm, không được dùng thương mại khi chưa được Paige chấp thuận. UNI (MahmoodLab) cũng phát hành theo CC-BY-NC-ND 4.0 cho mục đích học thuật. Vì vậy nhóm không đưa trọng số Virchow2/UNI vào repo hay Docker image; mỗi người chạy lại phải tự xin quyền truy cập trên Hugging Face và dùng token của mình. Kiểm tra lại điều khoản hiện hành trên trang model card trước khi nộp.

### 5.6. Khoảng tin cậy gộp seed (việc 14)

Cùng hai so sánh như 5.2, tính lại với hiệu chỉnh BCa (`docs/reports/stats/ci_main.md`). Chênh lệch AUROC trùng 5.2; khoảng tin cậy lệch nhẹ vì cách tính khác. Cả hai khoảng đều chứa 0, nên chưa khẳng định được Virchow2 tốt hơn Phikon-v2 hay UNI.

| So sánh trên test (gộp 5 seed) | Chênh lệch AUROC | Khoảng tin cậy 95% | Cách đọc |
| --- | --- | --- | --- |
| Virchow2 − Phikon-v2 | +0.0051 | [-0.0041; +0.0149] | Chưa phân định |
| Virchow2 − UNI | +0.0054 | [-0.0046; +0.0161] | Chưa phân định |

### 5.7. Chuẩn hóa màu nhuộm (S1)

Virchow2 + TransMIL, 5 seed, chỉ đổi bước chuẩn hóa màu trên ảnh ROI 1280 trước khi cắt patch (ảnh tham chiếu chọn từ tập train). Reinhard thay cho Vahadane trong proposal vì thư viện torchstain không có Vahadane. Cấu hình cuối vẫn chọn theo validation; chênh lệch trên test chỉ để báo cáo.

| Chuẩn hóa màu | Val AUROC | Test AUROC | Chênh lệch test AUROC so với không chuẩn hóa (gộp 5 seed) | Khoảng tin cậy 95% theo WSI |
|---|---|---|---|---|
| Không (RQ3) | 0,9843 ± 0,0008 | 0,9774 ± 0,0017 | — | — |
| Macenko | 0,9807 ± 0,0014 | 0,9676 ± 0,0026 | -0,0100 | [-0,0140; -0,0063] |
| Reinhard | 0,9803 ± 0,0007 | 0,9696 ± 0,0014 | -0,0074 | [-0,0102; -0,0034] |

Trên CAMEL, cả Macenko và Reinhard đều làm giảm AUROC so với không chuẩn hóa: trên test, Macenko giảm 0,0100 và Reinhard giảm 0,0074, cả hai khoảng tin cậy 95% nằm hẳn dưới 0. Validation AUROC cũng thấp hơn (0,9807 và 0,9803 so với 0,9843), nên theo quy tắc chọn bằng validation, mô hình cuối giữ cấu hình không chuẩn hóa.