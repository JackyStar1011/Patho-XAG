# Hướng dẫn chi tiết cho TV1, từ chuẩn bị đến nộp kết quả

Tài liệu này hướng dẫn từng thao tác cho 9 phần việc của TV1, làm tiếp trên repo
`https://github.com/JackyStar1011/Patho-XAG`, nhánh gốc `chore/prepare-sharing`.

## Tổng quan: làm ở đâu, làm gì

Công việc chia ra ba nơi:

| Nơi | Dùng để | Cần gì |
|---|---|---|
| **Máy tính của bạn** | Lấy code, tạo nhánh, đặt file mới, commit và push; cuối cùng đưa kết quả lên Git | Git, tài khoản GitHub có quyền push vào repo |
| **Google Drive** | Nơi có sẵn dữ liệu (ảnh CAMEL_dedup, kết quả RQ3) và nơi lưu kết quả của bạn | Được chia sẻ thư mục `capstone_project`; còn trống khoảng 5 GB |
| **Google Colab** | Chạy toàn bộ các bước 0–8 (CPU là đủ) | Tài khoản Google, trình duyệt |

Bạn **không cần tải dữ liệu về máy tính**. Colab đọc thẳng từ Drive. Ảnh gốc khoảng 29 GB và file nén RQ3 rất lớn,
nên tải về máy vừa lâu vừa không cần thiết.

Trình tự tổng thể:

```
A. Máy tính: clone repo → tạo nhánh QuynhNhu/final-model → chép code mới vào → commit → push
B. Drive:    thêm lối tắt capstone_project vào "Drive của tôi" → kiểm tra có đủ dữ liệu
C. Colab:    mở notebook notebooks/04_final_colab.ipynb
D. Colab:    chạy lần lượt từng ô (bước 0 → 8); kết quả tự lưu vào Drive/TLCN_TV1
E. Máy tính: tải thư mục for_git từ Drive → chép vào repo → commit → push → tạo Pull Request
F. Khi TV2 xong RQ4: chạy lại bước 5, 7, 8 → làm lại phần E
G. Khi TV3 xong Engine: chạy bước 7 chế độ engine → làm lại phần E
H. (Tùy chọn) Bước 9: ablation màu nhuộm S1
```

Thời gian ước tính:
- Phần A–C: khoảng 30 phút.
- Phần D: khoảng 1 giờ, phần lớn là chờ giải nén lần đầu.
- Phần E: khoảng 15 phút.

---

## Phần A. Máy tính: lấy code, tạo nhánh, đặt file, push

### A.1. Cài Git (bỏ qua nếu đã có)
- **Windows:** tải tại https://git-scm.com/download/win, cài với các lựa chọn mặc định. Sau khi cài, mở
  **Git Bash** (gõ "Git Bash" trong Start menu). Mọi lệnh bên dưới đều gõ trong Git Bash.
- **macOS:** mở Terminal, gõ `git --version`; nếu chưa có, máy sẽ tự đề nghị cài.

Khai báo tên và email (chỉ làm một lần, email là email tài khoản GitHub của bạn):
```bash
git config --global user.name "Quynh Nhu"
git config --global user.email "email-github-cua-ban@example.com"
```

### A.2. Quyền push vào repo
Repo thuộc tài khoản `JackyStar1011`. Muốn push nhánh lên đó, tài khoản GitHub của bạn phải là collaborator:
1. Chủ repo vào **Settings → Collaborators → Add people** và nhập username GitHub của bạn.
2. Bạn mở email hoặc trang https://github.com/notifications và bấm **Accept invitation**.

Nếu chưa chắc mình có quyền hay chưa, cứ làm tiếp. Bước A.7 sẽ báo lỗi `403` nếu chưa có quyền.

### A.3. Lấy code về máy và chuyển sang nhánh hoàn thiện nhất
```bash
cd ~/Documents                          # hoặc thư mục bạn muốn để code
git clone https://github.com/JackyStar1011/Patho-XAG.git
cd Patho-XAG
git checkout chore/prepare-sharing
git pull
git log --oneline -1
```
Dòng cuối phải là `777ff1d docs: document reproduction and publish experiment reports`, hoặc một commit mới hơn
nếu nhóm đã push thêm.

Nếu máy đã có repo từ trước thì không clone lại; vào thư mục repo và chạy:
```bash
git fetch origin
git checkout chore/prepare-sharing
git pull
```

### A.4. Tạo nhánh mới
Quy ước đặt tên: `QuynhNhu/<mục đích>`. Nhánh này dùng cho phần việc TV1: chốt mô hình cuối, hiệu chỉnh xác suất,
quy tắc từ chối, kiểm tra dữ liệu, model card. Đặt tên:
```bash
git checkout -b QuynhNhu/final-model
git branch --show-current               # phải in ra: QuynhNhu/final-model
```
Nhánh mới được tách ra từ `chore/prepare-sharing`, vì bạn đang đứng ở nhánh đó khi tạo.

### A.5. Đặt code mới vào repo
Tải file **tv1_final_model.zip** từ cuộc trò chuyện về (thường nằm trong thư mục Downloads). Chọn **một** trong ba
cách sau:

**Cách 1, Windows Explorer:**
1. Chuột phải vào `tv1_final_model.zip`, chọn **Extract All…**.
2. Ở ô đích, chọn đúng thư mục repo `Patho-XAG`, tức thư mục có sẵn `README.md`, `experiments`, `data`, `docs`…
   Windows thường tự thêm `\tv1_final_model` vào cuối đường dẫn: xóa phần đó đi.
3. Khi Windows hỏi về `README.md`, chọn **Replace the file in the destination**.

**Cách 2, PowerShell:**
```powershell
cd $HOME\Documents\Patho-XAG
Expand-Archive -Path $HOME\Downloads\tv1_final_model.zip -DestinationPath . -Force
```

**Cách 3, patch** (tải file `tv1_final_model.patch` thay cho zip, chạy trong Git Bash ở thư mục repo):
```bash
git apply ~/Downloads/tv1_final_model.patch
```
Nếu `git apply` báo `patch does not apply` (hay gặp trên Windows do khác kiểu xuống dòng), dùng cách 1 hoặc 2.

**Kiểm tra** bằng `git status`, kết quả phải gần đúng như sau:
```
modified:   README.md
Untracked files:
        experiments/final/
        notebooks/04_final_colab.ipynb
        requirements/final.txt
        tests/test_final.py
```
Nếu `git status` hiện file nằm sai chỗ, ví dụ `tv1_final_model/experiments/...`, nghĩa là bạn đã giải nén thành một
thư mục con. Xóa thư mục con đó rồi giải nén lại đúng vào thư mục gốc repo.

Các file mới nằm ở đâu và để làm gì:

| Đường dẫn trong repo | Vai trò |
|---|---|
| `experiments/final/config.json` | Toàn bộ tham số: seed, độ nhạy mục tiêu 0,95, độ phủ 90%, ứng viên ngưỡng mô… |
| `experiments/final/code/step0_inputs.py` | Giải nén chọn lọc kết quả RQ3, kiểm tra đủ file, sao bản rút gọn lên Drive |
| `experiments/final/code/step1_finalize.py` … `step9_stain.py` | 9 phần việc, mỗi phần một script |
| `experiments/final/code/rq3_addendum.py` | Bảng bổ sung để sửa báo cáo RQ3 |
| `experiments/final/code/collect_for_git.py` | Gom các file kết quả nhỏ cần commit |
| `experiments/final/code/decision.py`, `tissue.py` | Quy tắc quyết định và cách đo lượng mô; TV3 dùng nguyên văn trong Engine |
| `experiments/final/code/fcommon.py`, `fstats.py` | Hàm dùng chung: đọc dữ liệu RQ3, thống kê, bootstrap theo WSI |
| `experiments/final/README.md` | Mô tả ngắn từng bước và dàn ý báo cáo |
| `experiments/final/HUONG_DAN_TV1.md` | Tài liệu này |
| `notebooks/04_final_colab.ipynb` | Notebook Colab chạy bước 0–9 |
| `requirements/final.txt` | Thư viện cần thêm (`torchstain`) |
| `tests/test_final.py` | Test cho quy tắc quyết định, thống kê và bộ hồi quy |

### A.6. Commit và push nhánh
```bash
git add experiments/final notebooks/04_final_colab.ipynb requirements/final.txt tests/test_final.py README.md
git commit -m "feat(final): add TV1 final-model, calibration and abstention pipeline"
git push -u origin QuynhNhu/final-model
```
- Lần đầu push, Git mở cửa sổ trình duyệt để đăng nhập GitHub: chọn **Sign in with your browser** và đăng nhập.
- Lỗi `403` hoặc `Permission denied`: chưa có quyền (xem A.2).
- Kiểm tra: mở trang repo trên GitHub, bấm nút chọn nhánh (góc trên bên trái danh sách file), phải thấy
  `QuynhNhu/final-model`.

---

## Phần B. Google Drive: chuẩn bị dữ liệu

### B.1. Thêm lối tắt `capstone_project` vào "Drive của tôi"
Colab chỉ thấy được thư mục nằm trong "Drive của tôi". Thư mục `capstone_project` đang ở "Được chia sẻ với tôi",
nên phải tạo lối tắt:
1. Mở https://drive.google.com, vào **Được chia sẻ với tôi**.
2. Chuột phải vào **capstone_project**, chọn **Sắp xếp**, rồi **Thêm lối tắt**.
3. Chọn **Drive của tôi** và bấm **Thêm**.

Sau đó, trong "Drive của tôi" sẽ có `capstone_project` với biểu tượng mũi tên nhỏ.

### B.2. Kiểm tra có đủ dữ liệu
Mở `capstone_project` và kiểm tra:
- `Dataset/CAMEL_dedup/`: có `patches-0` … `patches-5`, `manifest.csv`, `splits`… (đúng như ảnh chụp bạn đã gửi).
- `rq3/archives/rq3_results.tar.gz`: file nén kết quả RQ3. Theo `docs/reproduction.md`, bản đầy đủ của RQ3 nằm
  trong `capstone_project/rq3/`.

Nếu tên hoặc vị trí khác (ví dụ file nén nằm chỗ khác, hoặc trong `rq3/` có sẵn thư mục đã giải nén với `runs/`,
`features/`), ghi lại đường dẫn để sửa ô 1 của notebook.

### B.3. Dung lượng Drive của bạn
Cần còn trống **khoảng 5 GB**: khoảng 4 GB cho bản rút gọn kết quả RQ3, phần còn lại cho kết quả của bạn. Nếu phải
encode lại đặc trưng (trường hợp thiếu, xem D.12) thì cần thêm khoảng 4 GB. Nếu làm bước 9 thì cần thêm khoảng 8 GB.
Xem dung lượng còn trống tại https://drive.google.com/settings/storage.

Notebook tự tạo thư mục `TLCN_TV1` trong "Drive của tôi". Mọi kết quả của bạn nằm ở đó, không ghi gì vào thư mục
được chia sẻ.

---

## Phần C. Mở notebook trên Colab

1. Vào https://colab.research.google.com.
2. Chọn **File → Upload notebook**, rồi chọn file `notebooks/04_final_colab.ipynb` trong thư mục repo trên máy.
   Cách khác: **File → Open notebook → GitHub**, dán `https://github.com/JackyStar1011/Patho-XAG`, chọn nhánh
   `QuynhNhu/final-model`, rồi chọn file notebook.
3. Chọn **File → Save a copy in Drive** để các chỉnh sửa trong notebook được lưu lại.
4. Chọn **Runtime → Change runtime type → CPU**. Bước 0–8 không cần GPU.

---

## Phần D. Chạy notebook từng ô

Bấm vào ô và nhấn **Shift + Enter** để chạy, rồi chờ ô chạy xong (dấu tròn bên trái ngừng quay) mới chạy ô tiếp
theo. Các ô `!python …` không dừng notebook khi script báo lỗi, nên **đọc phần chữ in ra của từng ô** trước khi
sang ô sau.

### D.1. Ô 1: cấu hình đường dẫn
Giữ nguyên nếu Drive của bạn đúng như phần B. Chỉ sửa khi đường dẫn khác:
- `RQ3_SOURCE`: đường dẫn tới `rq3_results.tar.gz`, hoặc tới thư mục `rq3` đã giải nén.
- `MY_DRIVE`: thư mục để lưu kết quả của bạn.

Cách lấy đường dẫn chính xác: bấm biểu tượng thư mục ở thanh trái Colab, mở `drive/MyDrive/...`, chuột phải vào
file, chọn **Copy path**.

### D.2. Ô 2: kết nối Drive
Colab hỏi quyền truy cập: chọn đúng tài khoản Google được chia sẻ `capstone_project` và bấm **Cho phép**.

**Đạt khi:** ba dòng in ra đều là `OK`. Nếu có `MISS`, quay lại B.1 (chưa có lối tắt) hoặc sửa đường dẫn ở ô 1.

### D.3. Ô 3: lấy code từ GitHub
Ô này clone nhánh `QuynhNhu/final-model` vào `/content/Patho-XAG` của Colab.

**Đạt khi:** dòng `git log` in ra commit bạn đã push ở A.6, và có danh sách file `step0_inputs.py` …

**Lỗi `Remote branch QuynhNhu/final-model not found`:** bạn chưa push (xem A.6). Mỗi lần sửa code trên máy và
push lại, chạy lại ô 3 để Colab lấy bản mới.

### D.4. Ô 4: cài thư viện và chạy test
**Đạt khi:** dòng cuối là `OK (skipped=3)`.

### D.5. Ô 5: lấy kết quả RQ3
- **Lần đầu:** giải nén **chỉ các file cần** từ `rq3_results.tar.gz`, mất khoảng 10–30 phút tùy kích thước file nén.
  Các file được lấy gồm:
  - `config/`, `code/`, `artifacts/`;
  - 5 thư mục `runs/virchow2_s42…46` (`best.pt`, `val.csv`, `test.csv`);
  - `features/virchow2/`;
  - `test.csv`/`val.csv` của Phikon-v2 và UNI;
  - `config.json` đặc trưng và `batch_plan.json` của các encoder.
- **Các lần sau:** dùng thẳng bản rút gọn trên Drive, chạy rất nhanh.

Ô này in ra một bảng kiểm tra. Các dòng **bắt buộc** phải `OK`:
```
OK   config/experiment.json
OK   runs/virchow2_s42 … runs/virchow2_s46
OK   features/virchow2      … shards …, expected …
OK   CAMEL_dedup images     20/20 sampled files found
Steps 1-8 can run.
```
- Dòng `MISS` ở mục *addendum* chỉ làm phụ lục RQ3 thiếu bảng tương ứng; vẫn chạy tiếp được.
- Thiếu `runs/virchow2_*` hoặc `features/virchow2`: đọc D.12.

### D.6. Ô "lưu bản rút gọn": chạy một lần
Ô này chép khoảng 4 GB vào `TLCN_TV1/rq3_subset` trên Drive của bạn, mất khoảng 5–15 phút. Từ phiên sau, Colab không
cần giải nén lại.

### D.7. Ô 6: biến môi trường
In ra ba đường dẫn dùng chung cho mọi bước:
- `PATHOXAG_RQ3_ROOT`: kết quả RQ3;
- `PATHOXAG_FINAL_ROOT`: nơi ghi kết quả, `TLCN_TV1/outputs_final`;
- `CAMEL_ROOT`: thư mục ảnh.

**Nếu Colab bị ngắt kết nối** ở bất kỳ đâu: chạy lại ô 1 → ô 6 rồi chạy tiếp bước đang dở. Kết quả các bước đã xong
vẫn nằm trên Drive.

### D.8. Bước 1 → 3

| Ô | Script làm gì | Đạt khi | Ghi gì vào báo cáo |
|---|---|---|---|
| Bước 1 | Dự đoán lại bằng 5 checkpoint, so với RQ3, gộp 5 seed (trung bình hiệu logit), ghi SHA256 | Mỗi seed: `test AUROC` = 0,9744 / 0,9777 / 0,9781 / 0,9784 / 0,9786 và `max diff` < 1e-4 (thường cỡ 1e-6) | AUROC mô hình gộp kèm CI95; bảng SHA256 |
| Bước 2 | Temperature scaling fit trên val; ECE (15 bin) và Brier trước/sau; reliability diagram | Có T; ECE test giảm hoặc giữ nguyên (nếu tăng thì ghi thật) | T, bảng ECE/Brier, hình `reliability.png` |
| Bước 3 | Ngưỡng cho độ nhạy ≥ 0,95 (val) và ngưỡng Youden; vùng bất định cho 90% độ phủ; đường risk–coverage | Độ phủ val = 0,90; ở độ phủ 90%, tỉ lệ lỗi thấp hơn khi chấp nhận tất cả | Bảng hai ngưỡng trên test, khoảng xác suất bất định, hình `risk_coverage.png` |

**Bước 1 báo `REPRODUCTION PROBLEMS`:** đừng thêm `--allow-mismatch` ngay. Nguyên nhân thường gặp:
1. thư mục RQ3 không phải bản đã dùng để train;
2. `features/virchow2` là bản encode lại;
3. sai seed.

Chụp màn hình lỗi và hỏi lại trước khi đi tiếp.

### D.9. Bước 4 → 6

| Ô | Script làm gì | Đạt khi / việc phải làm | Ghi gì vào báo cáo |
|---|---|---|---|
| Bước 4 | Chọn ngưỡng lượng mô trên val (nới dần, dừng khi nhóm ROI mới bị loại không còn lỗi gấp đôi nhóm nhiều mô); kiểm tra code Otsu trên 30 ảnh | `reproduced=True`, `max diff` = 0. Xem hình `tissue_error.png`: ngưỡng chọn có hợp lý không | Cách đo lượng mô, bảng theo dải, ngưỡng chọn |
| Bước 5 | Gộp ba điều kiện thành quy tắc quyết định; cổng bằng chứng đang *pending* | Có `decision_rule.json`; độ phủ và tỉ lệ từ chối theo lý do in ra hợp lý | Độ phủ, số ca từ chối theo lý do, chỉ số trên ca được chấp nhận |
| Bước 6 | Mức sàn lượng mô; AUROC bỏ ROI gần trống; ROI trống; ảnh gần trùng | **Xem kỹ hai tấm ảnh hiện ra.** Cặp nào trông như cùng một vùng mô thì ghi lại `roi_id` | Mục "Chất lượng dữ liệu và nhiễu nhãn" |

**Muốn đổi ngưỡng mô ở bước 4** (ví dụ vì thấy nó loại cả ROI còn nhiều mô):
1. trên máy tính, sửa `tissue_gate` trong `experiments/final/config.json`;
2. commit và push;
3. trong Colab, chạy lại ô 3, ô 6, rồi bước 4 → 8.

Ghi lý do thay đổi vào báo cáo.

### D.10. Bước 7, bước 8, phụ lục, gom file
- **Bước 7:** chọn 20 ROI cố định làm bộ test hồi quy, lưu vào `regression/expected_final.json`.
- **Bước 8:** sinh `MODEL_CARD.md`, với số liệu lấy tự động từ các bước trước. Đọc toàn văn in ra để rà câu chữ.
- **Phụ lục RQ3:** sinh 5 file `.md` dùng để sửa báo cáo RQ3:
  - cột validation;
  - tốc độ encoder;
  - kiểm định Virchow2 so với Phikon-v2 và UNI;
  - vùng ảnh mỗi encoder nhìn thấy;
  - giấy phép.
- **Gom file:** chép các file nhỏ cần commit vào `TLCN_TV1/for_git/`, giữ đúng cấu trúc thư mục của repo.

### D.11. Kết quả nằm ở đâu trên Drive
```
TLCN_TV1/
├── rq3_subset/            bản rút gọn kết quả RQ3 (không commit)
├── outputs_final/         toàn bộ kết quả của bạn (không commit cả thư mục)
│   ├── final_model.json, calibration.json, thresholds.json, tissue_gate.json,
│   │   decision_rule.json, data_checks.json, MODEL_CARD.md
│   ├── predictions/  decisions/  figures/  data_checks/  regression/  rq3_addendum/
└── for_git/               các file sẽ commit, cấu trúc giống repo
    ├── tests/regression/expected_final.json
    └── docs/MODEL_CARD.md, docs/reports/final/...
```

### D.12. Trường hợp thiếu (khi ô 5 báo `MISS`)
- **Thiếu `features/virchow2` nhưng còn `runs/virchow2_*`:** phải encode lại Virchow2. Các bước:
  1. Chọn **Runtime → T4 GPU**, chạy lại ô 1 → 6.
  2. Chạy ô cài thư viện và đăng nhập Hugging Face ở phần Bước 9 (tài khoản phải đã được duyệt quyền
     `paige-ai/Virchow2`).
  3. Chạy ô chép ảnh sang Colab ở phần Bước 9.
  4. Chạy ô **(a)** ở cuối notebook. Mất khoảng 6–8 giờ trên T4; ngắt kết nối thì chạy lại đúng ô đó, script tự chạy
     tiếp. Dòng `code/ + artifacts/` trong bảng kiểm tra phải `OK` thì mới làm được.
- **Thiếu `best.pt` nhưng còn đặc trưng:** chạy ô **(b)** (cần GPU, mỗi seed vài phút). Checkpoint mới không trùng
  khít số đã công bố. Khi đó chạy bước 1 với `--allow-mismatch` và ghi rõ chuyện này trong báo cáo.
- **Không tìm thấy file nén RQ3 trên Drive:** hỏi thành viên đã chạy RQ3 xem kết quả nằm ở đâu. Nếu nhóm còn máy
  RTX 3090 đã chạy RQ3, có thể chạy thẳng trên máy đó (xem phụ lục cuối tài liệu).

---

## Phần E. Đưa kết quả lên Git

1. Trên Drive, vào `TLCN_TV1`, chuột phải vào **for_git** và chọn **Tải xuống**. Drive sẽ nén thành một file zip.
2. Giải nén file zip. Bên trong có thư mục `for_git` chứa `docs/` và `tests/`.
3. Chép **nội dung bên trong** `for_git` (tức `docs` và `tests`) vào thư mục gốc repo `Patho-XAG`; khi được hỏi
   thì chọn gộp hoặc ghi đè.
4. Trong Git Bash, ở thư mục repo:
   ```bash
   git status                              # phải thấy tests/regression/, docs/MODEL_CARD.md, docs/reports/final/
   git add tests/regression docs/MODEL_CARD.md docs/reports/final
   git commit -m "results(final): lock final model, calibration, abstention rule and data checks"
   git push
   ```
5. Tạo Pull Request:
   - trên trang repo GitHub sẽ hiện nút **Compare & pull request**; bấm vào;
   - chọn **base: chore/prepare-sharing** ← **compare: QuynhNhu/final-model**;
   - ghi tóm tắt kết quả, mời TV2 và TV3 review;
   - không tự merge khi nhóm chưa xem.
6. Sau khi `expected_final.json` đã được commit, chạy lại ô 3 và ô 4 trong Colab: dòng test sẽ thành
   `OK (skipped=1)`, nghĩa là bộ hồi quy đã được kiểm tra.

---

## Phần F. Khi TV2 bàn giao kết quả RQ4

TV2 gửi hai file `evidence_summary_val.csv` và `evidence_summary_test.csv`, mỗi file có hai cột `roi_id,n_verified`.

1. Tải hai file lên Drive, vào thư mục `TLCN_TV1/tv2_evidence/`.
2. Trong Colab, chạy ô 1 → 6, rồi:
   - ô thứ hai của bước 5 (có `--evidence-dir`);
   - bước 7;
   - bước 8;
   - ô "Gom file".
3. Làm lại phần E với commit message
   `results(final): enable evidence gate with TV2 RQ4 summaries`.

## Phần G. Khi TV3 có Engine

Khi Engine của TV3 (`src/pathoxag/engine.py`) đã có trên một nhánh:
1. Trên máy tính, gộp nhánh đó vào nhánh của bạn: `git fetch origin`, rồi `git merge origin/<nhánh-của-TV3>`, rồi `git push`.
2. Trong Colab, chạy lại ô 3, ô 6, rồi chạy:
   ```
   !python experiments/final/code/step7_regression.py engine --data "{CAMEL}"
   ```
3. **Đạt khi:** `decision_agreement = 1.0`. Giá trị `seconds_per_roi` là thời gian xử lý mỗi ROI để ghi vào báo cáo.
4. Chạy ô "Gom file" và làm lại phần E.

## Phần H. Bước 9 (tùy chọn): chuẩn hóa màu nhuộm S1

Phần này cần T4 GPU, quyền Virchow2 trên Hugging Face, khoảng 8 GB trống trên Drive, và nhiều giờ chạy. Làm theo
các ô ở mục "(Tùy chọn) Bước 9" trong notebook:
1. ô cài thư viện và đăng nhập;
2. ô chép ảnh;
3. ô macenko;
4. ô reinhard và report.

torchstain không có Vahadane, nên S1 dùng Macenko và Reinhard. Ghi thay đổi này vào bảng "thay đổi so với proposal".

---

## Phần I. Xử lý sự cố

| Hiện tượng | Nguyên nhân | Cách xử lý |
|---|---|---|
| Ô 2 báo `MISS CAPSTONE` | Chưa thêm lối tắt, hoặc đăng nhập nhầm tài khoản Google | Làm B.1; chạy lại ô 2 và chọn đúng tài khoản |
| Ô 3 báo `Remote branch … not found` | Chưa push nhánh | Làm A.6 |
| `git push` báo `403` | Chưa là collaborator | Làm A.2 |
| Bước 1 báo `REPRODUCTION PROBLEMS` | Sai thư mục RQ3 hoặc đặc trưng/checkpoint không khớp | Xem D.8; đừng bỏ qua |
| `Missing: …/thresholds.json -> Run the step …` | Chạy bước sau trước bước trước | Chạy đúng thứ tự từ bước còn thiếu |
| Colab báo hết RAM / *Your session crashed* | Hiếm gặp với bước 0–8 | **Runtime → Restart session**, chạy lại ô 1 → 6 rồi bước đang dở |
| Drive báo đầy | Thiếu chỗ cho `rq3_subset` | Dọn Drive, hoặc bỏ qua ô "lưu bản rút gọn" (mỗi phiên phải giải nén lại) |
| Colab ngắt kết nối giữa chừng | Không hoạt động quá lâu, hoặc hết thời gian phiên | Chạy lại ô 1 → 6; kết quả đã xong vẫn còn trên Drive |

---

## Phần J. Code làm gì (để hiểu và trả lời khi bảo vệ)

Bạn **không cần viết thêm code**. Chỗ duy nhất có thể phải sửa là `experiments/final/config.json`.

| Khái niệm | Cách làm trong code | File |
|---|---|---|
| Mô hình cuối | Virchow2 đóng băng + TransMIL (bản sửa Nyström của RQ3); logit gộp = trung bình (logit adenoma − logit normal) qua 5 seed | `step1_finalize.py`, `fcommon.py` |
| Hiệu chỉnh | Tìm T trên val sao cho NLL nhỏ nhất; p = sigmoid(logit gộp / T). AUROC không đổi | `step2_calibrate.py`, `fstats.fit_temperature` |
| ECE | 15 bin đều; `ece_top` (độ tin cậy cao nhất) và `ece_positive` (P(adenoma)) | `fstats.ece` |
| Ngưỡng | Ngưỡng cao nhất trên val mà vẫn đạt độ nhạy ≥ 0,95 | `fstats.sensitivity_threshold` |
| Vùng bất định | ROI có logit đã hiệu chỉnh cách logit của ngưỡng < δ; δ chọn để val có 90% ca được chấp nhận | `step3_thresholds.py` |
| Cổng mô | Lượng mô = trung bình tỉ lệ mô 25 patch (Otsu trên kênh saturation, như khảo sát gốc); ngưỡng chọn trên val | `tissue.py`, `step4_tissue_gate.py` |
| Quy tắc quyết định | Thứ tự: không đủ mô → bất định → dự đoán adenoma mà không có bằng chứng đã kiểm chứng → chấp nhận | `decision.py` |
| CI95 | Bootstrap cụm theo WSI, 2.000 mẫu, cùng cách với RQ1–RQ3 | `fstats.bootstrap_ci` |

Các tham số trong `config.json`:
- `threshold.target_sensitivity`: độ nhạy mục tiêu.
- `uncertainty.target_coverage`: độ phủ mục tiêu.
- `tissue_gate.candidates`, `min_error_ratio`, `max_gated_fraction`: cách chọn ngưỡng mô.
- `regression.groups`: số ca mỗi nhóm trong bộ test hồi quy.

Mọi thay đổi tham số phải được ghi vào báo cáo kèm lý do.

---

## Phần K. Viết báo cáo

Dàn ý các mục của TV1 nằm cuối `experiments/final/README.md`. Mọi con số lấy từ các file JSON và Markdown trong
`docs/reports/final/` (sau phần E). Không gõ số bằng tay từ màn hình Colab, để báo cáo luôn khớp với file kết quả.

---

## Phụ lục: chạy trên máy có sẵn kết quả RQ3 (không dùng Colab)

Muốn chạy trên laptop bằng VS Code, làm theo `HUONG_DAN_VSCODE.md`.

Nếu nhóm còn máy đã chạy RQ3 (thư mục `outputs/rq3` vẫn còn), làm ngay trên máy đó, ở thư mục repo đã checkout nhánh
`QuynhNhu/final-model`:
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements/final.txt
export PATHOXAG_RQ3_ROOT=$PWD/outputs/rq3 PATHOXAG_FINAL_ROOT=$PWD/outputs/final CAMEL_ROOT=/duong/dan/CAMEL_dedup
python experiments/final/code/step0_inputs.py check
python experiments/final/code/step1_finalize.py
# … lần lượt step2 → step8, rq3_addendum.py
python experiments/final/code/collect_for_git.py --to .   # chép thẳng file kết quả vào repo
```
Trên Windows PowerShell, thay `export A=B` bằng `$env:A="B"`.
