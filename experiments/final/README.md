# Phần việc TV1: chốt mô hình cuối, hiệu chỉnh, từ chối, kiểm tra dữ liệu

**Hướng dẫn từng thao tác:** chạy trên máy bằng VS Code (CPU) xem `HUONG_DAN_VSCODE.md`; các việc cần GPU trên máy RTX 3090 thuê xem `HUONG_DAN_GPU.md`; chạy trên Colab xem `HUONG_DAN_TV1.md`. Đường dẫn riêng của máy khai báo trong `local_paths.json` (chép từ `local_paths.example.json`). Notebook chạy sẵn mọi bước: `notebooks/04_final_colab.ipynb`. Bước 0 (`step0_inputs.py`) lấy và kiểm tra kết quả RQ3; `collect_for_git.py` gom file kết quả cần commit.

Thư mục này chứa code cho 9 phần việc của TV1. Mỗi bước là một script đọc kết quả RQ3 có sẵn,
ghi kết quả vào `outputs/final/` (thư mục này đã nằm trong `.gitignore`), và không ghi đè gì vào
`outputs/rq3/`. Các bước chạy theo thứ tự; bước sau đọc file của bước trước.

| Bước | Script | Cần GPU | Cần ảnh | Đầu ra chính |
|---|---|---|---|---|
| 1 | `step1_finalize.py` | không (CPU được) | không | `final_model.json`, `predictions/{val,test}.csv` |
| 2 | `step2_calibrate.py` | không | không | `calibration.json`, `figures/reliability.png` |
| 3 | `step3_thresholds.py` | không | không | `thresholds.json`, `figures/risk_coverage.png` |
| 4 | `step4_tissue_gate.py` | không | nên có | `tissue_gate.json`, `figures/tissue_error.png` |
| 5 | `step5_decision.py` | không | không | `decision_rule.json`, `decisions/{val,test}.csv` |
| 6 | `step6_data_checks.py` | không | nên có | `data_checks.json`, `data_checks/*` |
| 7 | `step7_regression.py` | không / có (chế độ engine) | chế độ engine | `regression/expected_final.json` |
| 8 | `step8_model_card.py` | không | không | `MODEL_CARD.md` |
| 9 | `step9_stain.py` | có (encode) | có | `s1/s1_report.json` |
| 10 | `step10_stats.py` | không | không | `stats/ci_main.md`, `stats/ci_main.json` (việc 14, Phần C: CI theo WSI cho RQ1–RQ3, cấu hình ở `stats_config.json`) |
| Phụ lục | `rq3_addendum.py` | không | không | `rq3_addendum/*.md` |

Các tham số (seed, độ nhạy mục tiêu 0,95, độ phủ mục tiêu 90%, ứng viên ngưỡng mô...) nằm trong
`config.json`. Muốn đổi thì sửa file này, rồi chạy lại từ bước bị ảnh hưởng trở đi.

---

## Bước 0. Chuẩn bị (làm một lần)

1. **Nhánh làm việc.** Từ nhánh `chore/prepare-sharing`, tạo nhánh mới, tên nhánh `QuynhNhu/final-model`: `git checkout -b QuynhNhu/final-model`.
2. **Môi trường.** Dùng Python 3.10–3.12, rồi chạy:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
   python -m pip install -r requirements/final.txt
   ```
   Lưu ý: gói `torchstain` có cài kèm một package tên `tests` vào site-packages. Vì vậy luôn chạy test
   bằng `python -m unittest discover -s tests`, đừng gọi kiểu `python -m unittest tests.xxx`.
3. **Kiểm tra code.** Chạy `python -m unittest discover -s tests -p "test_final.py" -v`. Kết quả phải có 9 test
   OK và 3 test bị bỏ qua (chúng chờ bước 7).
4. **Kết quả RQ3.** Cần thư mục output của RQ3, lấy trên máy chạy RQ3 hoặc giải nén từ
   `capstone_project/rq3/archives/rq3_results.tar.gz` và `features_virchow2.tar` trên Drive (đặc trưng mỗi encoder
   nằm ở một file tar riêng). Một lệnh giải nén cả hai:
   `step0_inputs.py extract --archive rq3_results.tar.gz features_virchow2.tar --to <thư mục> --save`;
   kiểm tra file tải về trước bằng `step0_inputs.py verify --archive … --sha-json SHA256.json`. Thư mục đó phải có:
   - `config/experiment.json` và `config/revisions.json`
   - `features/virchow2/` gồm `config.json`, `complete.json` và các file `part_*.h5`
   - `runs/virchow2_s42` … `runs/virchow2_s46`, mỗi thư mục có `best.pt`, `val.csv`, `test.csv`
   - `runs/phikonv2_s*/test.csv`, `runs/uni_s*/test.csv`, `features/*/config.json` và
     `benchmarks/*/batch_plan.json` (dùng cho phụ lục RQ3)

   **Nếu thiếu `features/virchow2`** dù đã giải nén `features_virchow2.tar`: phải encode lại riêng Virchow2. Bước này cần GPU và quyền truy cập
   Virchow2 trên Hugging Face:
   ```bash
   cd outputs/rq3/code
   export PATHOXAG_ROOT=$(realpath ..) CAMEL_ROOT=/path/to/CAMEL_dedup
   python verify_data.py && python encode.py virchow2 --batch 32   # batch: lấy từ benchmarks/virchow2/batch_plan.json
   ```
   **Nếu còn đặc trưng nhưng thiếu `best.pt`:** chạy `python train.py virchow2 --seed <s>` cho từng seed (mỗi seed
   vài phút). Checkpoint huấn luyện lại sẽ không trùng khít với số đã công bố. Khi đó dùng `--allow-mismatch` ở
   bước 1 và ghi rõ chuyện này trong báo cáo.
5. **Biến môi trường**, dùng cho mọi bước sau:
   ```bash
   export PATHOXAG_RQ3_ROOT=/path/to/outputs/rq3
   export PATHOXAG_FINAL_ROOT=$PWD/outputs/final
   export CAMEL_ROOT=/path/to/CAMEL_dedup          # thư mục chứa patches-0 … patches-5
   ```
   Mọi script đều nhận các tham số `--rq3-output`, `--output`, `--data` nếu không muốn dùng biến môi trường.

---

## Bước 1. Chốt mô hình cuối

```bash
python experiments/final/code/step1_finalize.py
```

**Script làm gì:** load 5 checkpoint Virchow2 + TransMIL, dự đoán lại tập val và test từ cache đặc trưng, rồi
so với `val.csv`/`test.csv` của RQ3 và với AUROC đã công bố trong `docs/reports/rq3/metrics/metrics_per_seed.csv`.
Sau đó gộp 5 seed bằng cách lấy trung bình hiệu logit (logit adenoma trừ logit normal) và ghi SHA256 của từng checkpoint.

**Đạt khi:** mỗi seed in ra `max diff` cỡ 1e-6 trở xuống, và AUROC test khớp số công bố (0,9744; 0,9777;
0,9781; 0,9784; 0,9786). Nếu script dừng với "REPRODUCTION PROBLEMS", kiểm tra theo thứ tự:
1. đúng thư mục RQ3 chưa;
2. `features/virchow2` có đúng là bản đã dùng để train không;
3. phiên bản torch có khác không.

Chênh lệch dưới 1e-4 xem như khớp.

**Đầu ra:** `final_model.json` (checkpoint, SHA256, AUROC từng seed, AUROC của mô hình gộp kèm CI95 theo WSI) và
`predictions/val.csv`, `predictions/test.csv` (logit từng seed, `logit_ens`, `prob_raw`).

**Ghi vào báo cáo:** câu chốt "mô hình cuối là Virchow2 đóng băng + TransMIL, gộp 5 seed"; AUROC test của mô
hình gộp kèm CI95; bảng SHA256 (đưa vào phụ lục hoặc model card).

---

## Bước 2. Hiệu chỉnh xác suất

```bash
python experiments/final/code/step2_calibrate.py
```

**Script làm gì:** tìm nhiệt độ T trên tập **val** sao cho NLL nhỏ nhất (temperature scaling), rồi tính
`p = sigmoid(logit_ens / T)`. Script báo NLL, ECE và Brier trước và sau hiệu chỉnh, trên cả val và test:
- ECE tính với 15 bin đều;
- `ece_top` là ECE kiểu Guo et al., dùng độ tin cậy cao nhất;
- `ece_positive` đo độ hiệu chỉnh của chính P(adenoma).

**Đọc kết quả:**
- T > 1: mô hình đang quá tự tin, hiệu chỉnh sẽ kéo xác suất về giữa.
- T < 1: mô hình đang thiếu tự tin.
- AUROC không đổi, vì T không đổi thứ tự xếp hạng.
- ECE trên test phải giảm hoặc giữ nguyên. Nếu tăng, ghi trung thực vào báo cáo và thử nhìn reliability diagram
  để giải thích.

**Đầu ra:** `calibration.json`, `figures/reliability.png`, thêm cột `prob_cal` vào `predictions/*.csv`.

**Ghi vào báo cáo:** giá trị T; bảng ECE và Brier trước/sau trên val và test; hình reliability diagram.

---

## Bước 3. Ngưỡng và vùng bất định

```bash
python experiments/final/code/step3_thresholds.py
```

**Script làm gì:**
- Trên val, chọn ngưỡng cao nhất mà vẫn đạt độ nhạy ≥ 0,95 (bối cảnh sàng lọc), kèm ngưỡng Youden để so sánh.
- Trên test, báo độ nhạy, độ đặc hiệu, độ chính xác, PPV, NPV kèm CI95 theo WSI.
- Vùng bất định là các ROI có logit đã hiệu chỉnh nằm gần ngưỡng trong khoảng ±δ. δ được chọn trên val sao cho
  90% số ca được chấp nhận.
- Vẽ đường risk–coverage cho val và test, rồi báo độ nhạy và độ chính xác trên các ca được chấp nhận.

**Đọc kết quả:**
- Độ nhạy trên test có thể lệch vài phần trăm so với 0,95, vì ngưỡng được chọn trên val. Đó là điều bình thường,
  hãy ghi nguyên con số.
- Trên đường risk–coverage, ở độ phủ 90%, rủi ro (tỉ lệ lỗi) phải thấp hơn rõ so với khi chấp nhận 100%.

**Đầu ra:** `thresholds.json`, `figures/risk_coverage.png`.

**Ghi vào báo cáo:** bảng so sánh ngưỡng độ nhạy với ngưỡng Youden trên test; khoảng xác suất bị coi là bất định;
độ phủ, rủi ro, độ nhạy tại độ phủ 90%; AURC; hình risk–coverage.

---

## Bước 4. Cổng chất lượng mô

```bash
python experiments/final/code/step4_tissue_gate.py --data $CAMEL_ROOT
```

**Script làm gì:**
- Dùng kết quả khảo sát Otsu đã đóng băng (`data/metadata/v2/patches.csv.gz`). Lượng mô của một ROI là trung bình
  tỉ lệ mô của 25 patch.
- Xét các ngưỡng ứng viên 0,01 / 0,02 / 0,03 / 0,05 / 0,075 / 0,10 lần lượt từ thấp lên cao. Cổng chỉ được nới
  thêm khi nhóm ROI mới bị loại vẫn có tỉ lệ lỗi ≥ 2 lần tỉ lệ lỗi của ROI nhiều mô (≥ 0,10), và tổng số ROI bị
  loại trên val không quá 15%.
- Với `--data`, script tính lại tỉ lệ mô từ ảnh của 30 ROI ngẫu nhiên bằng `tissue.py` để chắc rằng Engine sẽ
  tính giống hệt metadata.

**Đạt khi:** `survey_check.max_abs_ratio_diff` bằng 0, hoặc cỡ 1e-9.

**Đọc kết quả:** xem bảng theo từng dải và hình `tissue_error.png`. Nếu ngưỡng được chọn trông vô lý, ví dụ loại
cả những ROI còn khá nhiều mô, hãy sửa `tissue_gate` trong `config.json` (ví dụ `min_error_ratio`), chạy lại,
và ghi lý do vào báo cáo.

**Đầu ra:** `tissue_gate.json`, `figures/tissue_error.png`.

**Ghi vào báo cáo:** cách đo lượng mô (Otsu trên kênh saturation, không dùng morphology); bảng theo dải;
ngưỡng chọn và lý do chọn.

---

## Bước 5. Quy tắc quyết định cuối

```bash
# bây giờ, khi chưa có kết quả RQ4:
python experiments/final/code/step5_decision.py
# sau khi TV2 bàn giao kết quả RQ4:
python experiments/final/code/step5_decision.py --evidence-dir /path/to/tv2_outputs
```

**Thứ tự kiểm tra** (trong `decision.py`, TV3 dùng lại nguyên file này trong Engine):
1. lượng mô < `tissue_min` → từ chối, lý do `insufficient_tissue`;
2. logit đã hiệu chỉnh nằm trong vùng bất định → từ chối, lý do `uncertain`;
3. dự đoán adenoma mà số bằng chứng đã kiểm chứng < 1 → từ chối, lý do `no_verified_evidence` (chỉ bật khi có file
   của TV2);
4. còn lại → chấp nhận, kèm nhãn.

**File TV2 phải bàn giao:** `evidence_summary_val.csv` và `evidence_summary_test.csv`, mỗi file có đủ mọi ROI của
tập đó, với hai cột `roi_id,n_verified`. `n_verified` là số patch trong top-5 có Δp ≥ τ, đã loại patch nền.

**Đầu ra:** `decision_rule.json` (chứa toàn bộ tham số mà Engine cần: `temperature`, `threshold`, `delta_logit`,
`tissue_min`, cấu hình cổng bằng chứng, cùng bảng đánh giá) và `decisions/{val,test}.csv`.

**Ghi vào báo cáo:**
- độ phủ;
- số ca bị từ chối theo từng lý do;
- tỉ lệ từ chối theo từng lớp;
- độ nhạy, độ đặc hiệu, độ chính xác trên các ca được chấp nhận, so với khi không cho từ chối;
- số ROI adenoma bị bỏ sót trong các ca được chấp nhận.

---

## Bước 6. Phân tích dữ liệu bổ sung

```bash
python experiments/final/code/step6_data_checks.py --data $CAMEL_ROOT
```

**Script làm gì:**
- **a. Mức sàn "chỉ dùng lượng mô":** AUROC khi chỉ dùng lượng mô trung bình làm điểm, kèm CI95. Con số kỳ vọng
  khoảng 0,73 trên val và 0,74 trên test.
- **b. AUROC của mô hình gộp sau khi bỏ ROI gần trống:** lần lượt bỏ các ROI có lượng mô < 0,02 / 0,05 / 0,10.
- **c. ROI trống:** các ROI có cả 25 patch dưới 10% mô, tổng 107 ROI, trong đó 35 mang nhãn adenoma. Script lập
  danh sách `blank_rois.csv` và tấm ảnh `blank_adenoma.jpg` để xem bằng mắt.
- **d. Kiểm tra ảnh gần trùng:** biểu diễn mỗi ROI bằng trung bình đặc trưng Virchow2 của 25 patch, rồi tìm ROI
  train giống nhất cho mỗi ROI val/test theo cosine (bỏ qua ROI có dưới 5% mô, vì ảnh trống nào cũng giống nhau).
  Kết quả gồm `nearest_train_pairs.csv` và tấm ảnh 30 cặp giống nhất `nearest_pairs.jpg`.

**Việc phải tự làm:** mở `nearest_pairs.jpg`. Cặp nào trông như cùng một vùng mô (scan lại, lệch vị trí) thì ghi
`roi_id` vào báo cáo như một rủi ro rò rỉ. **Không đổi split**, vì split đã đóng băng và mọi kết quả RQ1–RQ3 dựa
trên nó. Ngưỡng cosine 0,99 / 0,995 chỉ là gợi ý; quyết định cuối cùng dựa vào việc nhìn ảnh.

**Ghi vào báo cáo:** mục "Chất lượng dữ liệu và nhiễu nhãn" trong chương dữ liệu.

---

## Bước 7. Bộ test hồi quy và suy luận hàng loạt

```bash
python experiments/final/code/step7_regression.py            # chọn bộ ROI cố định
mkdir -p tests/regression
cp $PATHOXAG_FINAL_ROOT/regression/expected_final.json tests/regression/
python -m unittest discover -s tests -p "test_final.py" -v      # 2 test hồi quy phải OK
```

**Script làm gì:** chọn 20 ROI test cố định (seed 42), phủ đủ mọi đường quyết định:
- chấp nhận và đúng adenoma;
- chấp nhận và đúng normal;
- không đủ mô;
- bất định;
- chấp nhận nhưng sai;
- thiếu bằng chứng (khi đã có file của TV2).

Script lưu logit, xác suất và quyết định kỳ vọng của 20 ROI này. File `expected_final.json` phải được **commit**
vào repo.

**Sau khi TV2 bàn giao:** chạy lại bước 5 có `--evidence-dir`, rồi chạy lại lệnh chọn và commit lại
`expected_final.json`.

**Sau khi TV3 có Engine** (`src/pathoxag/engine.py` với hàm `analyze(image_path, case_id) -> dict` trả về
contract có `prediction.prob_calibrated` và `prediction.decision`):
```bash
python experiments/final/code/step7_regression.py engine --data $CAMEL_ROOT
PATHOXAG_ENGINE_TEST=1 python -m unittest discover -s tests -p "test_final.py" -v
```
Lệnh đầu chạy Engine trên toàn bộ 2.185 ROI test, lưu contract vào `contracts/test/` và so với kết quả của bước 5.

**Đạt khi:** `decision_agreement = 1.0`, và `prob_agreement = 1.0` với dung sai 1e-3. `seconds_per_roi` chính là
thời gian xử lý mỗi ROI để đưa vào báo cáo.

---

## Bước 8. Model card

```bash
python experiments/final/code/step8_model_card.py
```

Script sinh `MODEL_CARD.md`, với mọi con số lấy thẳng từ các file JSON của các bước trước. Đọc lại câu chữ, chỉnh
nếu cần, rồi chép vào `docs/MODEL_CARD.md` và commit. Mỗi lần chạy lại các bước 1–6 thì chạy lại bước 8 để số liệu
khớp.

---

## Bước 9. Ablation chuẩn hóa màu nhuộm S1 (tùy chọn trong proposal)

Cần GPU. Lệnh đầy đủ cho máy RTX 3090 thuê nằm ở `HUONG_DAN_GPU.md`. `encode` chạy chuẩn hóa màu song song trên CPU
(`--workers`, mặc định min(8, số nhân − 1)) trong lúc GPU encode. `--batch` mặc định lấy batch RQ3 đã đo trong
`benchmarks/virchow2/batch_plan.json`.

`torchstain` chỉ có Macenko và Reinhard, không có Vahadane. Bản Vahadane của `staintools` cần thư viện SPAMS, khó
cài. Vì vậy S1 dùng **Macenko và Reinhard**; ghi thay đổi này vào bảng "thay đổi so với proposal".

```bash
huggingface-cli login                                                   # cần quyền Virchow2
python experiments/final/code/step9_stain.py prepare --data $CAMEL_ROOT   # chọn ảnh tham chiếu từ TRAIN, fit bộ chuẩn hóa
python experiments/final/code/step9_stain.py encode --variant macenko --data $CAMEL_ROOT   # GPU, mất nhiều giờ
python experiments/final/code/step9_stain.py train  --variant macenko                       # 5 seed, theo đúng giao thức RQ3
python experiments/final/code/step9_stain.py encode --variant reinhard --data $CAMEL_ROOT
python experiments/final/code/step9_stain.py train  --variant reinhard
python experiments/final/code/step9_stain.py report
```

**Script làm gì:**
- Mỗi biến thể có một thư mục output riêng `outputs/final/s1/<variant>/`, dựng bằng
  `scripts/run_experiment.py rq3 --action prepare`, và khóa cùng revision Hugging Face với lần chạy RQ3.
- Ảnh tham chiếu là một ROI train có ≥ 60% mô, với màu mô gần trung vị nhất trong 200 ROI ứng viên.
- Chuẩn hóa áp lên toàn bộ ROI 1280 trước khi cắt patch. ROI nào chuẩn hóa lỗi (gần như không có mô) thì giữ ảnh
  gốc, và số ca này được ghi trong `complete.json`.
- Bước `report` so từng biến thể với bản không chuẩn hóa, trên cùng seed và cùng ROI test.

**Lưu ý:**
- Mỗi biến thể phải encode lại toàn bộ 14.401 ROI bằng Virchow2, mất thời gian tương đương lần encode Virchow2 ở
  RQ3, cộng thêm thời gian chuẩn hóa.
- Cấu hình được chọn vẫn dựa trên **val**. Kết quả test chỉ để báo cáo, không dùng để đổi mô hình cuối.

---

## Phụ lục RQ3 (sửa báo cáo RQ3)

```bash
python experiments/final/code/rq3_addendum.py
```

Script ghi 5 file vào `outputs/final/rq3_addendum/`:
- `validation_table.md`: thêm cột val AUROC; các dòng xếp theo val AUROC, đúng với tiêu chí đã dùng để chọn
  encoder.
- `speed_table.md`: thời gian suy luận của từng encoder (ms/ROI, FP32, RTX 3090), lấy từ
  `benchmarks/*/batch_plan.json`.
- `direct_comparisons.md`: kiểm định trực tiếp Virchow2 so với Phikon-v2 và UNI, và Phikon-v2 so với UNI. Có kết
  quả cho từng seed và cho mô hình gộp, kèm CI95 theo WSI.
- `field_of_view.md`: phần diện tích patch 256 mà mỗi encoder thực sự nhìn thấy sau transform native. Đối chiếu
  bằng mắt với `transforms_raw.json`.
- `licence.md`: đoạn văn về giấy phép để dán vào báo cáo.

---

## Bàn giao

- **Cho TV2 (RQ4):**
  - `final_model.json` và `predictions/{val,test}.csv`: mô hình cuối là mô hình gộp 5 seed, xác suất dùng `logit_ens`.
  - `calibration.json` và `thresholds.json`: ngưỡng để biết ca nào là "dự đoán adenoma".
  - Định dạng file `evidence_summary_*.csv` mô tả ở bước 5.
- **Cho TV3 (Engine):**
  - `decision.py` và `tissue.py`: dùng nguyên văn, không chép lại logic.
  - `decision_rule.json`: tham số của quy tắc.
  - `final_model.json`: checkpoint và SHA256 để ghi vào `provenance` của contract.
  - `tests/regression/expected_final.json`: bộ test hồi quy.
  - Interface Engine mô tả ở bước 7.

## Commit những gì

Commit:
- `experiments/final/`, `requirements/final.txt`, `tests/test_final.py`;
- `tests/regression/expected_final.json`;
- `docs/MODEL_CARD.md`;
- các hình và bảng sẽ đưa vào báo cáo, chép vào `docs/reports/final/`.

Không commit `outputs/`, checkpoint, đặc trưng hay token.

---

## Phần báo cáo của TV1

1. **Chương dữ liệu**
   - CAMEL: nguồn và quy mô.
   - Kiểm tra toàn vẹn và loại trùng: 15.403 → 14.401 ROI; 4 WSI là bản sao nguyên vẹn của WSI khác.
   - Chia tập theo WSI: 70/15/15, cân bằng nhãn, đóng băng bằng hash.
   - Cắt lưới 5×5 và khảo sát mô bằng Otsu.
   - Chất lượng dữ liệu (bước 6): ROI trống, nhiễu nhãn, mức sàn lượng mô, kiểm tra ảnh gần trùng.
2. **Chương phương pháp phân loại**
   - Bài toán MIL.
   - Các encoder và aggregator đã thử.
   - Giao thức huấn luyện: AdamW, cosine, early stopping theo val AUROC, 5 seed, chọn checkpoint và ngưỡng trên val.
   - Mô hình cuối và cách gộp seed (bước 1).
   - Lý do giữ encoder đóng băng: E2 fine-tune ResNet-50 đạt 0,9559, Virchow2 đóng băng đạt 0,9774.
3. **Mục hiệu chỉnh và từ chối:** các bước 2–5, kèm 3 hình (reliability, risk–coverage, tissue_error).
4. **Sửa kết quả RQ3** bằng phụ lục:
   - cột validation;
   - thời gian suy luận;
   - kiểm định trực tiếp giữa ba foundation model;
   - vùng ảnh mà mỗi encoder nhìn thấy;
   - giấy phép.
5. **Kết quả S1** nếu chạy bước 9.
