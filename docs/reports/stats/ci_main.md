# Khoảng tin cậy theo WSI cho các so sánh chính (việc 14)

Cấu hình `experiments/final/stats_config.json` (stats-v1). Mỗi cấu hình gộp các seed bằng trung bình logit trên từng ROI. Khoảng tin cậy 95% bằng bootstrap theo cụm WSI (2000 mẫu, seed 20261117), hiệu chỉnh BCa với hệ số gia tốc từ jackknife bỏ từng WSI; khoảng phân vị thường ghi kèm trong JSON. Các so sánh chưa hiệu chỉnh đa so sánh.

Trước khi tính, AUROC của 58 lần chạy được tính lại và khớp bảng đã công bố (lệch tối đa 1.1e-16).

## 1. AUROC gộp seed của từng cấu hình

| RQ | Cấu hình | Tập | Seed | ROI / WSI | AUROC gộp | CI95 BCa | Trung bình ± SD từng seed |
|---|---|---|---|---|---|---|---|
| RQ1 | E1 whole 1280 | test | 3 | 2185 / 26 | 0,9339 | [0,9033; 0,9561] | 0,9338 ± 0,0011 |
| RQ1 | E1 whole 1280 | val | 3 | 2165 / 26 | 0,9568 | [0,9248; 0,9774] | 0,9567 ± 0,0004 |
| RQ1 | E1 25 patch + ABMIL | test | 3 | 2185 / 26 | 0,9483 | [0,9257; 0,9643] | 0,9476 ± 0,0009 |
| RQ1 | E1 25 patch + ABMIL | val | 3 | 2165 / 26 | 0,9652 | [0,9427; 0,9811] | 0,9647 ± 0,0003 |
| RQ1 | E2 whole (mở layer4) | test | 3 | 2185 / 26 | 0,9593 | [0,9389; 0,9744] | 0,9559 ± 0,0022 |
| RQ1 | E2 whole (mở layer4) | val | 3 | 2165 / 26 | 0,9746 | [0,9561; 0,9866] | 0,9721 ± 0,0009 |
| RQ1 | E2 ABMIL (mở layer4) | test | 3 | 2185 / 26 | 0,9564 | [0,9368; 0,9706] | 0,9524 ± 0,0075 |
| RQ1 | E2 ABMIL (mở layer4) | val | 3 | 2165 / 26 | 0,9700 | [0,9508; 0,9843] | 0,9673 ± 0,0007 |
| RQ1 | E3 whole 640 | test | 3 | 2185 / 26 | 0,9334 | [0,8980; 0,9568] | 0,9333 ± 0,0003 |
| RQ1 | E3 whole 640 | val | 3 | 2165 / 26 | 0,9600 | [0,9335; 0,9780] | 0,9599 ± 0,0004 |
| RQ1 | E3 whole 320 | test | 3 | 2185 / 26 | 0,9336 | [0,8942; 0,9544] | 0,9331 ± 0,0023 |
| RQ1 | E3 whole 320 | val | 3 | 2165 / 26 | 0,9558 | [0,9324; 0,9747] | 0,9554 ± 0,0003 |
| RQ2 | Mean | test | 5 | 2185 / 26 | 0,9254 | [0,8911; 0,9501] | 0,9250 ± 0,0013 |
| RQ2 | Mean | val | 5 | 2165 / 26 | 0,9506 | [0,9149; 0,9734] | 0,9503 ± 0,0004 |
| RQ2 | Max | test | 5 | 2185 / 26 | 0,9480 | [0,9233; 0,9665] | 0,9477 ± 0,0005 |
| RQ2 | Max | val | 5 | 2165 / 26 | 0,9680 | [0,9430; 0,9826] | 0,9678 ± 0,0002 |
| RQ2 | ABMIL | test | 5 | 2185 / 26 | 0,9488 | [0,9264; 0,9644] | 0,9482 ± 0,0010 |
| RQ2 | ABMIL | val | 5 | 2165 / 26 | 0,9651 | [0,9425; 0,9812] | 0,9645 ± 0,0004 |
| RQ2 | CLAM-SB | test | 5 | 2185 / 26 | 0,9495 | [0,9267; 0,9657] | 0,9487 ± 0,0013 |
| RQ2 | CLAM-SB | val | 5 | 2165 / 26 | 0,9651 | [0,9433; 0,9811] | 0,9645 ± 0,0005 |
| RQ2 | TransMIL | test | 5 | 2185 / 26 | 0,9565 | [0,9349; 0,9713] | 0,9513 ± 0,0035 |
| RQ2 | TransMIL | val | 5 | 2165 / 26 | 0,9718 | [0,9500; 0,9856] | 0,9679 ± 0,0019 |
| RQ3 | Virchow2 | test | 5 | 2185 / 26 | 0,9802 | [0,9641; 0,9908] | 0,9774 ± 0,0017 |
| RQ3 | Virchow2 | val | 5 | 2165 / 26 | 0,9861 | [0,9696; 0,9933] | 0,9843 ± 0,0008 |
| RQ3 | Phikon-v2 | test | 5 | 2185 / 26 | 0,9750 | [0,9602; 0,9843] | 0,9711 ± 0,0004 |
| RQ3 | Phikon-v2 | val | 5 | 2165 / 26 | 0,9825 | [0,9656; 0,9920] | 0,9799 ± 0,0010 |
| RQ3 | UNI | test | 5 | 2185 / 26 | 0,9748 | [0,9599; 0,9843] | 0,9702 ± 0,0018 |
| RQ3 | UNI | val | 5 | 2165 / 26 | 0,9806 | [0,9613; 0,9917] | 0,9770 ± 0,0014 |

## 2. So sánh chính

| RQ | So sánh | Tập | ΔAUROC gộp seed | CI95 BCa | Seed Δ>0 | Seed CI>0 | Seed CI<0 |
|---|---|---|---|---|---|---|---|
| RQ1 | E1 25 patch + ABMIL − E1 whole 1280 | test | +0,0144 | [+0,0060; +0,0252] | 3/3 | 3/3 | 0/3 |
| RQ1 | E2 whole (mở layer4) − E2 ABMIL (mở layer4) | test | +0,0029 | [-0,0130; +0,0126] | 2/3 | 0/3 | 0/3 |
| RQ1 | E3 whole 640 − E1 whole 1280 | test | -0,0005 | [-0,0104; +0,0112] | 1/3 | 0/3 | 0/3 |
| RQ1 | E3 whole 320 − E1 whole 1280 | test | -0,0003 | [-0,0167; +0,0116] | 1/3 | 0/3 | 0/3 |
| RQ2 | TransMIL − ABMIL | test | +0,0077 | [+0,0005; +0,0119] | 4/5 | 1/5 | 0/5 |
| RQ2 | TransMIL − Max | test | +0,0085 | [+0,0020; +0,0162] | 4/5 | 2/5 | 0/5 |
| RQ2 | TransMIL − Max | val | +0,0038 | [-0,0006; +0,0081] | 2/5 | 0/5 | 0/5 |
| RQ3 | Virchow2 − Phikon-v2 | test | +0,0051 | [-0,0041; +0,0149] | 5/5 | 0/5 | 0/5 |
| RQ3 | Virchow2 − UNI | test | +0,0054 | [-0,0046; +0,0161] | 5/5 | 1/5 | 0/5 |

Cột Seed: số seed có chênh lệch dương, và số seed mà khoảng phân vị 95% của riêng seed đó nằm hẳn trên 0 hoặc hẳn dưới 0.

## 3. Kiểm định tương đương E3 (TOST)

Tương đương khi khoảng tin cậy BCa 90% của ΔAUROC nằm trọn trong (−0,01; +0,01). Lý do chọn biên: 0,01 AUROC nhỏ hơn rõ so với chênh lệch giữa hai cách tiếp cận ở E1 (0,0138), nên mức lệch dưới 0,01 được coi là không đáng kể về thực hành; biên này được chọn sau khi đã biết số liệu điểm của E3, nên ghi vào phần hạn chế.

| So sánh | ΔAUROC gộp seed | CI90 BCa | Kết luận |
|---|---|---|---|
| E3 whole 640 − E1 whole 1280 | -0,0005 | [-0,0078; +0,0091] | tương đương trong biên |
| E3 whole 320 − E1 whole 1280 | -0,0003 | [-0,0131; +0,0097] | chưa chứng minh được tương đương |
