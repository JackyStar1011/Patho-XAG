# Hướng dẫn chi tiết cho TV1: clone repo, đặt code mới, chạy bằng VS Code

Tài liệu này giả định máy dùng Windows, đã cài Git và VS Code. Mọi lệnh đều gõ trong **terminal của VS Code**
(PowerShell). Phần đóng khung "Màn hình sẽ hiện" là những gì bạn phải thấy; nếu thấy khác, dừng lại và đối chiếu
với mục 10 (lỗi thường gặp).

Thư mục làm việc dùng trong suốt tài liệu: `C:\TLCN`. Bạn có thể chọn thư mục khác, nhưng **không** đặt trong OneDrive
(OneDrive đồng bộ thư mục `.venv` và dữ liệu rất chậm và hay lỗi).

---

## Phần 1. Kiểm tra trước khi bắt đầu

### Bước 1.1. Mở terminal trong VS Code
1. Mở VS Code.
2. Trên thanh menu, chọn **Terminal → New Terminal** (hoặc nhấn Ctrl + `).
3. Một khung terminal mở ra ở dưới cùng, dòng lệnh bắt đầu bằng `PS C:\Users\<tên bạn>>`.

### Bước 1.2. Kiểm tra Git
Gõ:
```powershell
git --version
```
Màn hình sẽ hiện, ví dụ:
```
git version 2.47.0.windows.1
```

### Bước 1.3. Kiểm tra Python
Gõ:
```powershell
py -0
```
Lệnh này liệt kê các phiên bản Python có trên máy, ví dụ:
```
 -V:3.12 *        Python 3.12 (64-bit)
 -V:3.11          Python 3.11 (64-bit)
```
Phải có **ít nhất một trong ba bản 3.10, 3.11, 3.12**. Repo khóa `numpy==1.26.4` và `torch==2.4.1`, nên Python 3.13
không cài được thư viện.

Nếu không có bản nào phù hợp, hoặc lệnh `py` báo không nhận ra:
1. Vào https://www.python.org/downloads/windows/.
2. Tải **Python 3.11.x – Windows installer (64-bit)**.
3. Chạy file cài đặt, ở màn hình đầu tiên **tích ô "Add python.exe to PATH"**, rồi bấm **Install Now**.
4. Đóng VS Code, mở lại, rồi chạy lại `py -0`.

### Bước 1.4. Cài extension Python cho VS Code
1. Bấm biểu tượng **Extensions** ở thanh dọc bên trái (hoặc Ctrl + Shift + X).
2. Gõ `Python` vào ô tìm kiếm.
3. Chọn **Python** của **Microsoft** và bấm **Install**. Nếu đã thấy nút **Uninstall** thì nghĩa là đã cài rồi.

### Bước 1.5. Tải gói code mới
Tải file **tv1_final_model.zip** từ cuộc trò chuyện. Giữ nguyên trong thư mục **Downloads**
(`C:\Users\<tên bạn>\Downloads\tv1_final_model.zip`). Đừng giải nén ở đây.

### Bước 1.6. Quyền push lên repo
Repo thuộc tài khoản `JackyStar1011`. Để push nhánh của bạn lên, nhờ chủ repo làm như sau:
1. Mở https://github.com/JackyStar1011/Patho-XAG.
2. Vào **Settings → Collaborators → Add people**.
3. Nhập username GitHub của bạn.

Sau đó bạn mở email (hoặc https://github.com/notifications) và bấm **Accept invitation**.

---

## Phần 2. Clone repo về máy

### Bước 2.1. Tạo thư mục làm việc và đi vào đó
Trong terminal của VS Code, gõ từng dòng, mỗi dòng nhấn Enter:
```powershell
mkdir C:\TLCN
cd C:\TLCN
```
Dòng lệnh bây giờ bắt đầu bằng `PS C:\TLCN>`.

### Bước 2.2. Clone repo
```powershell
git clone https://github.com/JackyStar1011/Patho-XAG.git
```
Màn hình sẽ hiện, với các con số có thể khác:
```
Cloning into 'Patho-XAG'...
remote: Enumerating objects: ...
Receiving objects: 100% (...), ... MiB | ... MiB/s, done.
Resolving deltas: 100% (...), done.
```
Máy bây giờ có thư mục `C:\TLCN\Patho-XAG`.

### Bước 2.3. Đi vào repo và chuyển sang nhánh `chore/prepare-sharing`
```powershell
cd Patho-XAG
git checkout chore/prepare-sharing
```
Màn hình sẽ hiện:
```
branch 'chore/prepare-sharing' set up to track 'origin/chore/prepare-sharing'.
Switched to a new branch 'chore/prepare-sharing'
```
Kiểm tra đang đứng đúng commit mới nhất của nhánh:
```powershell
git pull
git log --oneline -1
```
Màn hình sẽ hiện:
```
Already up to date.
777ff1d (HEAD -> chore/prepare-sharing, origin/chore/prepare-sharing) docs: document reproduction and publish experiment reports
```
Nếu nhóm đã push thêm commit sau ngày 06/12/2026, mã commit sẽ khác `777ff1d`. Như vậy không sao.

### Bước 2.4. Mở repo trong VS Code
1. Chọn **File → Open Folder…**
2. Chọn `C:\TLCN\Patho-XAG` và bấm **Select Folder**.
3. Nếu VS Code hỏi *Do you trust the authors…*, bấm **Yes, I trust the authors**.

Thanh **Explorer** bên trái sẽ hiện cấu trúc repo:
```
PATHO-XAG
├── data/
├── docs/
├── experiments/
│   ├── rq1/
│   ├── rq2/
│   ├── rq3/
│   └── provenance.json
├── notebooks/
├── requirements/
├── scripts/
├── tests/
├── third_party/
├── .gitattributes
├── .gitignore
├── README.md
└── requirements.txt
```
Góc dưới bên trái của VS Code hiện tên nhánh `chore/prepare-sharing`.

Mở lại terminal (**Terminal → New Terminal**). Dòng lệnh bây giờ là `PS C:\TLCN\Patho-XAG>`. **Mọi lệnh từ đây về sau
đều gõ ở thư mục này.**

---

## Phần 3. Tạo nhánh `QuynhNhu/final-model`

### Bước 3.1. Tạo nhánh
Bạn đang đứng ở `chore/prepare-sharing`, nên nhánh mới sẽ được tách ra từ đúng nhánh này:
```powershell
git checkout -b QuynhNhu/final-model
```
Màn hình sẽ hiện:
```
Switched to a new branch 'QuynhNhu/final-model'
```

### Bước 3.2. Kiểm tra
```powershell
git branch
```
Màn hình sẽ hiện, với dấu `*` ở nhánh đang dùng:
```
  chore/prepare-sharing
* QuynhNhu/final-model
```
Góc dưới bên trái VS Code cũng đổi thành `QuynhNhu/final-model`.

---

## Phần 4. Đặt file code mới vào đúng thư mục

### Bước 4.1. Hiểu trong gói zip có gì
Trong `tv1_final_model.zip`, các thư mục được đặt **đúng cấu trúc của repo**, nên chỉ cần giải nén vào thư mục gốc repo
(`C:\TLCN\Patho-XAG`) là mọi file rơi vào đúng chỗ. Đây là danh sách file và nơi chúng sẽ nằm:

| File trong zip | Nằm ở đâu trong repo | Mới / sửa |
|---|---|---|
| `.gitignore` | `C:\TLCN\Patho-XAG\.gitignore` | **Sửa**: thêm một dòng bỏ qua `local_paths.json` |
| `README.md` | `C:\TLCN\Patho-XAG\README.md` | **Sửa**: thêm một dòng giới thiệu `experiments/final` |
| `experiments/final/config.json` | `C:\TLCN\Patho-XAG\experiments\final\` | Mới |
| `experiments/final/local_paths.example.json` | `C:\TLCN\Patho-XAG\experiments\final\` | Mới |
| `experiments/final/README.md` | `C:\TLCN\Patho-XAG\experiments\final\` | Mới |
| `experiments/final/HUONG_DAN_TV1.md` | `C:\TLCN\Patho-XAG\experiments\final\` | Mới (hướng dẫn chạy trên Colab) |
| `experiments/final/HUONG_DAN_VSCODE.md` | `C:\TLCN\Patho-XAG\experiments\final\` | Mới (tài liệu này) |
| 16 file `experiments/final/code/*.py` | `C:\TLCN\Patho-XAG\experiments\final\code\` | Mới |
| `notebooks/04_final_colab.ipynb` | `C:\TLCN\Patho-XAG\notebooks\` | Mới |
| `requirements/final.txt` | `C:\TLCN\Patho-XAG\requirements\` | Mới |
| `tests/test_final.py` | `C:\TLCN\Patho-XAG\tests\` | Mới |

16 file trong `experiments/final/code/` gồm:
- `fcommon.py`, `fstats.py`: hàm dùng chung;
- `decision.py`, `tissue.py`: quy tắc quyết định, đo lượng mô;
- `step0_inputs.py` … `step9_stain.py`: 10 bước;
- `rq3_addendum.py`: phụ lục RQ3;
- `collect_for_git.py`: gom kết quả để commit.

Sau khi đặt xong, repo trông như sau (`[MỚI]` là thêm mới, `[SỬA]` là file có sẵn được thay):
```
C:\TLCN\Patho-XAG
├── experiments\
│   ├── final\                                [MỚI]
│   │   ├── code\
│   │   │   ├── collect_for_git.py
│   │   │   ├── decision.py
│   │   │   ├── fcommon.py
│   │   │   ├── fstats.py
│   │   │   ├── rq3_addendum.py
│   │   │   ├── step0_inputs.py
│   │   │   ├── step1_finalize.py
│   │   │   ├── step2_calibrate.py
│   │   │   ├── step3_thresholds.py
│   │   │   ├── step4_tissue_gate.py
│   │   │   ├── step5_decision.py
│   │   │   ├── step6_data_checks.py
│   │   │   ├── step7_regression.py
│   │   │   ├── step8_model_card.py
│   │   │   ├── step9_stain.py
│   │   │   └── tissue.py
│   │   ├── config.json
│   │   ├── HUONG_DAN_TV1.md
│   │   ├── HUONG_DAN_VSCODE.md
│   │   ├── local_paths.example.json
│   │   └── README.md
│   ├── rq1\  rq2\  rq3\                      (giữ nguyên)
│   └── provenance.json                       (giữ nguyên)
├── notebooks\
│   ├── 01_… 02_…                             (giữ nguyên)
│   └── 04_final_colab.ipynb              [MỚI]
├── requirements\
│   ├── base.txt dev.txt rq1.txt rq2.txt rq3.txt   (giữ nguyên)
│   └── final.txt                             [MỚI]
├── tests\
│   ├── test_notebooks.py  test_repository.py (giữ nguyên)
│   └── test_final.py                         [MỚI]
├── .gitignore                                [SỬA]
└── README.md                                 [SỬA]
```

### Bước 4.2. Giải nén vào repo (chọn **một** trong hai cách)

**Cách A: bằng lệnh (khuyến nghị, không sợ sai chỗ).** Trong terminal đang ở `C:\TLCN\Patho-XAG`:
```powershell
Expand-Archive -Path "$HOME\Downloads\tv1_final_model.zip" -DestinationPath "C:\TLCN\Patho-XAG" -Force
```
Lệnh chạy xong không in gì. `-Force` cho phép ghi đè `README.md` và `.gitignore`; đó đúng là hai file cần sửa.

**Cách B: bằng chuột.**
1. Mở File Explorer, vào `Downloads`, chuột phải `tv1_final_model.zip` và chọn **Extract All…**
2. Bấm **Browse…** và chọn `C:\TLCN\Patho-XAG`. Ô đường dẫn phải là **đúng** `C:\TLCN\Patho-XAG`; nếu Windows tự thêm
   `\tv1_final_model` ở cuối thì xóa phần đó.
3. Bấm **Extract**.
4. Khi Windows hỏi về file trùng tên (`README.md`, `.gitignore`), chọn **Replace the files in the destination**.

**Nếu muốn tự đặt từng file bằng tay** (không bắt buộc):
1. Giải nén zip ra một chỗ tạm, ví dụ Desktop.
2. Trong VS Code Explorer, chuột phải thư mục `experiments`, chọn **New Folder**, đặt tên `final`. Trong `final`, tạo
   tiếp thư mục `code`.
3. Kéo thả từng file từ chỗ tạm vào đúng thư mục theo bảng ở bước 4.1.
4. Kéo `.gitignore` và `README.md` vào thư mục gốc, chọn **Replace**.

### Bước 4.3. Kiểm tra file đã nằm đúng chỗ
```powershell
git status
```
Màn hình sẽ hiện:
```
On branch QuynhNhu/final-model
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
        modified:   .gitignore
        modified:   README.md

Untracked files:
  (use "git add <file>..." to include in what will be committed)
        experiments/final/
        notebooks/04_final_colab.ipynb
        requirements/final.txt
        tests/test_final.py

no changes added to commit (use "git add" and/or "git commit -a")
```
Kiểm tra thêm thư mục code:
```powershell
dir experiments\final\code
```
Phải liệt kê đủ **16 file `.py`** như ở cây thư mục trên.

Sai chỗ thường gặp:
- `git status` hiện một thư mục lạ `tv1_final_model/`: bạn đã giải nén thành thư mục con. Xóa nó
  (`Remove-Item -Recurse -Force tv1_final_model`) rồi làm lại bước 4.2.
- Có thư mục `experiments/final/final/`: bạn đã giải nén vào `experiments\final` thay cho thư mục gốc. Xóa
  `experiments\final` rồi làm lại bước 4.2.

### Bước 4.4. Commit và push nhánh lên GitHub
```powershell
git add .gitignore README.md experiments/final notebooks/04_final_colab.ipynb requirements/final.txt tests/test_final.py
git commit -m "feat(final): add TV1 final-model, calibration and abstention pipeline"
```
Màn hình sẽ hiện:
```
[QuynhNhu/final-model xxxxxxx] feat(final): add TV1 final-model, calibration and abstention pipeline
 2x files changed, ... insertions(+), ... deletions(-)
 create mode 100644 experiments/final/code/step1_finalize.py
 ...
```
Nếu có các dòng `warning: LF will be replaced by CRLF`, đó chỉ là cảnh báo về kiểu xuống dòng trên Windows, bỏ qua.

Push:
```powershell
git push -u origin QuynhNhu/final-model
```
- Lần đầu push, một cửa sổ **Connect to GitHub** hiện ra: bấm **Sign in with your browser** và đăng nhập GitHub.
- Màn hình sẽ hiện, ở cuối:
  ```
  remote: Create a pull request for 'QuynhNhu/final-model' on GitHub by visiting:
  remote:      https://github.com/JackyStar1011/Patho-XAG/pull/new/QuynhNhu/final-model
   * [new branch]      QuynhNhu/final-model -> QuynhNhu/final-model
  branch 'QuynhNhu/final-model' set up to track 'origin/QuynhNhu/final-model'.
  ```
- Nếu thấy `remote: Permission to JackyStar1011/Patho-XAG.git denied` hoặc lỗi `403`: tài khoản chưa có quyền (bước 1.6).
- Kiểm tra trên web: mở https://github.com/JackyStar1011/Patho-XAG, bấm nút chọn nhánh, phải thấy `QuynhNhu/final-model`.

---

## Phần 5. Tạo môi trường Python (làm một lần)

### Bước 5.1. Tạo môi trường ảo `.venv` trong repo
Dùng bản Python phù hợp đã thấy ở bước 1.3 (ví dụ 3.11; nếu bạn có 3.12 thì thay `-3.11` bằng `-3.12`):
```powershell
py -3.11 -m venv .venv
```
Lệnh không in gì. Explorer bên trái xuất hiện thư mục `.venv`, chữ màu xám vì Git bỏ qua thư mục này.

### Bước 5.2. Kích hoạt môi trường
```powershell
.\.venv\Scripts\Activate.ps1
```
Dòng lệnh đổi thành `(.venv) PS C:\TLCN\Patho-XAG>`.

Nếu báo lỗi đỏ có chữ *running scripts is disabled on this system*:
1. Chạy **một lần** lệnh sau, rồi chạy lại lệnh kích hoạt:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```
2. Nếu PowerShell hỏi xác nhận, gõ `Y` rồi Enter.

### Bước 5.3. Cho VS Code dùng `.venv`
1. Nhấn **Ctrl + Shift + P**, gõ `Python: Select Interpreter` và Enter.
2. Chọn dòng **Python 3.11.x ('.venv': venv) .\.venv\Scripts\python.exe**.

Góc dưới bên phải VS Code hiện `3.11.x ('.venv': venv)`. Từ giờ, nút ▷ chạy file Python bằng môi trường này, và mỗi
terminal mới tự kích hoạt `.venv`.

### Bước 5.4. Cài thư viện (5–15 phút, khoảng 1 GB)
```powershell
python --version
python -m pip install --upgrade pip
pip install -r requirements/final.txt
```
- `python --version` phải in ra `Python 3.11.x` (hoặc 3.10, 3.12).
- Cuối cùng màn hình hiện một dòng dài bắt đầu bằng `Successfully installed …`, có `torch-2.4.1`, `numpy-1.26.4`,
  `pandas-2.2.3`, `h5py-3.12.1`, `torchstain-1.4.1`…

Trên Windows, `torch` từ PyPI là bản chạy CPU; như vậy là đúng, không cần cài CUDA.

### Bước 5.5. Chạy test để chắc code đặt đúng và thư viện đủ
```powershell
python -m unittest discover -s tests -p "test_final.py" -v
```
Màn hình sẽ hiện:
```
test_calibration_is_monotonic_and_band_is_symmetric (test_final.DecisionRuleTests...) ... ok
test_evidence_gate_needs_counts (...) ... ok
test_evidence_gate_only_for_adenoma (...) ... ok
test_order_of_checks (...) ... ok
test_single_and_vectorised_agree (...) ... ok
test_engine_matches_expected (...) ... skipped 'tests/regression/expected_final.json not committed yet (step 7)'
test_ensemble_is_mean_of_seed_logits (...) ... skipped '...'
test_rule_reproduces_expected_decisions (...) ... skipped '...'
test_perfect_calibration_has_small_ece (...) ... ok
test_risk_coverage_ends_at_overall_error (...) ... ok
test_sensitivity_threshold_reaches_target (...) ... ok
test_temperature_recovers_known_scale (...) ... ok

----------------------------------------------------------------------
Ran 12 tests in 0.xxxs

OK (skipped=3)
```
Ba test bị bỏ qua là bình thường: chúng chỉ chạy sau bước 7.

---

## Phần 6. Chuẩn bị dữ liệu

Code cần hai thứ đang nằm trên Drive của nhóm:
- **ảnh CAMEL_dedup**: chỉ đọc khoảng 150 ảnh ở bước 4 và bước 6;
- **kết quả RQ3** (checkpoint và đặc trưng Virchow2) trong file nén `rq3_results.tar.gz`.

Cách gọn nhất là dùng **Google Drive for desktop**. Phần mềm này gắn Drive thành ổ **G:**, file nào được đọc thì mới
tải file đó, nên không phải tải cả 29 GB ảnh về máy.

### Bước 6.1. Cài và đăng nhập Google Drive for desktop (bỏ qua nếu đã có ổ G:)
1. Tải tại https://www.google.com/drive/download/ và cài mặc định.
2. Đăng nhập **đúng tài khoản Google đã được chia sẻ thư mục `capstone_project`**.
3. Khi được hỏi chế độ, chọn **Stream files** (mặc định).

### Bước 6.2. Thêm lối tắt `capstone_project` vào "Drive của tôi"
1. Mở https://drive.google.com và vào **Được chia sẻ với tôi**.
2. Chuột phải **capstone_project**, chọn **Sắp xếp → Thêm lối tắt**, chọn **Drive của tôi**, rồi bấm **Thêm**.
3. Mở File Explorer, vào **Google Drive (G:)**, rồi **My Drive** (có máy hiển thị là **Drive của tôi**). Phải thấy
   `capstone_project` (có mũi tên nhỏ trên biểu tượng).

### Bước 6.3. Lấy hai đường dẫn chính xác
1. Trong File Explorer, mở `G:\My Drive\capstone_project\Dataset\CAMEL_dedup`. Phải thấy `patches-0` … `patches-5`
   và `manifest.csv`.
2. Bấm vào thanh địa chỉ của File Explorer, Ctrl + C, rồi dán ra Notepad để dùng ở bước 6.4.
3. Làm tương tự cho file nén RQ3: mở `G:\My Drive\capstone_project\rq3\archives`, chuột phải
   `rq3_results.tar.gz` và chọn **Copy as path**.

**Kiểm tra dung lượng:**
1. Chuột phải `rq3_results.tar.gz`, chọn **Properties** và xem **Size**.
2. Mở **This PC**, xem ổ C: còn trống bao nhiêu.

Ổ C: phải còn trống nhiều hơn **kích thước file nén + 10 GB**. Lý do: Drive for desktop tải file nén về bộ nhớ đệm, và
phần giải nén chiếm khoảng 4 GB.

### Bước 6.4. Tạo file khai báo đường dẫn `local_paths.json`
File này chỉ nằm trên máy bạn. `.gitignore` đã bỏ qua nó nên không bị commit.
```powershell
Copy-Item experiments\final\local_paths.example.json experiments\final\local_paths.json
code experiments\final\local_paths.json
```
Nếu lệnh `code` báo không nhận ra, mở file bằng tay: trong Explorer của VS Code, vào `experiments` → `final` → bấm `local_paths.json`.

File mở ra trong VS Code với nội dung:
```json
{
  "data": "G:/My Drive/capstone_project/Dataset/CAMEL_dedup",
  "rq3_output": "",
  "output": ""
}
```
1. Thay giá trị `"data"` bằng đường dẫn ảnh đã chép ở bước 6.3, **đổi tất cả dấu `\` thành `/`**. Ví dụ, đường dẫn
   `G:\Drive của tôi\capstone_project\Dataset\CAMEL_dedup` phải viết thành
   `"G:/Drive của tôi/capstone_project/Dataset/CAMEL_dedup"`.
2. Để trống `"rq3_output"`, vì bước 6.5 sẽ tự điền.
3. Để trống `"output"`: kết quả sẽ ghi vào `C:\TLCN\Patho-XAG\outputs\final`; thư mục `outputs` đã bị Git bỏ qua.
4. Nhấn **Ctrl + S** để lưu.

### Bước 6.5. Giải nén chọn lọc kết quả RQ3 (bước 0, chỉ làm một lần)
Dán đường dẫn file nén ở bước 6.3 vào sau `--archive`, đổi `\` thành `/`, và giữ dấu ngoặc kép:
```powershell
python experiments/final/code/step0_inputs.py extract --archive "G:/My Drive/capstone_project/rq3/archives/rq3_results.tar.gz" "G:/My Drive/capstone_project/rq3/archives/features_virchow2.tar" --to outputs/rq3_extract --save
```
Script đọc qua toàn bộ file nén nhưng **chỉ lấy các file cần** (khoảng 4 GB), ghi vào
`C:\TLCN\Patho-XAG\outputs\rq3_extract`. Lần chạy này mất **10–40 phút** tùy tốc độ mạng. Màn hình hiện tiến độ:
```
  50 files, 0.12 GB
  100 files, 0.98 GB
  ...
Extracted 5xx files (4.xx GB) into outputs\rq3_extract
C:\TLCN\Patho-XAG\outputs\rq3_extract\...\rq3
Saved rq3_output = C:/TLCN/Patho-XAG/outputs/rq3_extract/.../rq3 in C:\TLCN\Patho-XAG\experiments\final\local_paths.json
```
Mở lại `local_paths.json`: dòng `"rq3_output"` đã được điền.

Nếu mạng chậm hoặc ổ G: hay bị ngắt:
1. Tải file nén về máy bằng trình duyệt (trên drive.google.com, chuột phải file và chọn **Tải xuống**).
2. Chạy lại lệnh trên, thay đường dẫn sau `--archive` bằng `"$HOME/Downloads/rq3_results.tar.gz"`.
3. Giải nén xong thì xóa file nén trong Downloads để lấy lại chỗ trống.

### Bước 6.6. Kiểm tra đủ dữ liệu
```powershell
python experiments/final/code/step0_inputs.py check
```
Màn hình sẽ hiện một bảng như sau:
```
RQ3 root: C:\TLCN\Patho-XAG\outputs\rq3_extract\...\rq3

OK   config/experiment.json        needed by: all
OK   config/revisions.json         needed by: provenance, 9
OK   runs/virchow2_s42             needed by: 1-8
OK   runs/virchow2_s43             needed by: 1-8
OK   runs/virchow2_s44             needed by: 1-8
OK   runs/virchow2_s45             needed by: 1-8
OK   runs/virchow2_s46             needed by: 1-8
OK   features/virchow2             needed by: 1, 6            451 shards, 3.69 GB, expected 451
OK   runs/phikonv2_s*/test.csv     needed by: addendum        5/5 seeds
OK   runs/uni_s*/test.csv          needed by: addendum        5/5 seeds
OK   benchmarks/*/batch_plan.json  needed by: addendum        7/7 encoders
OK   features/*/config.json        needed by: addendum        7/7 encoders
OK   code/ + artifacts/            needed by: re-encode/retrain only
OK   CAMEL_dedup images            needed by: 4, 6, 9         20/20 sampled files found under G:\...

Steps 1-8 can run.
```
- **Bắt buộc `OK`:** `config/experiment.json`, 5 dòng `runs/virchow2_s…`, `features/virchow2`, `CAMEL_dedup images`, và
  dòng cuối `Steps 1-8 can run.`
- `MISS` ở các dòng *addendum* chỉ làm phụ lục RQ3 thiếu bảng; vẫn chạy tiếp được.
- `MISS` ở `runs/virchow2_*` hoặc `features/virchow2`: dừng lại, chụp màn hình bảng gửi nhóm. Trường hợp này phải encode
  lại (G1) hoặc train lại (G2) trên máy GPU thuê, theo `experiments/final/HUONG_DAN_GPU.md`. Phần cuối bảng `check` có
  in số giờ GPU ước tính.
- `MISS` ở `CAMEL_dedup images`: sai dòng `"data"` trong `local_paths.json` (xem bước 6.4).

---

## Phần 7. Chạy code từng bước

### Cách chạy một bước
Có hai cách, kết quả như nhau:
- **Cách 1, nút ▷:**
  1. Trong Explorer, mở `experiments\final\code\step1_finalize.py`.
  2. Bấm nút ▷ (**Run Python File**) ở góc trên bên phải khung soạn thảo.
  3. Kết quả hiện ở terminal bên dưới.
- **Cách 2, gõ lệnh** trong terminal (đang ở `C:\TLCN\Patho-XAG`, có `(.venv)` ở đầu dòng), ví dụ
  `python experiments/final/code/step1_finalize.py`.

Dòng đầu tiên mỗi bước in ra luôn có dạng:
```
[paths] rq3=C:\TLCN\Patho-XAG\outputs\rq3_extract\...\rq3  output=C:\TLCN\Patho-XAG\outputs\final  data=G:\...\CAMEL_dedup
```
Kiểm tra ba đường dẫn này đúng rồi mới đọc tiếp. **Chạy đúng thứ tự 1 → 8**, vì bước sau đọc kết quả của bước trước.

Mọi kết quả nằm trong `C:\TLCN\Patho-XAG\outputs\final`. Thư mục này hiện trong Explorer của VS Code (chữ xám):
- bấm vào file `.png`/`.jpg` để xem hình;
- bấm file `.json` để xem số liệu;
- mở file `.md` rồi nhấn **Ctrl + Shift + V** để xem dạng đã định dạng.

### Bước 7.1. Chốt mô hình cuối: `step1_finalize.py` (2–5 phút)
**Làm gì:**
- load 5 checkpoint Virchow2 + TransMIL, dự đoán lại tập val và test từ đặc trưng có sẵn;
- so với file dự đoán của RQ3 và với AUROC đã công bố;
- gộp 5 seed bằng trung bình logit, ghi SHA256 của từng checkpoint.

Màn hình sẽ hiện:
```
Loading virchow2 features (val, test) from ... ...
seed 42: test AUROC 0.9744, max diff val 1.2e-07 test 1.1e-07
seed 43: test AUROC 0.9777, max diff val ... test ...
seed 44: test AUROC 0.9781, ...
seed 45: test AUROC 0.9784, ...
seed 46: test AUROC 0.9786, ...
ensemble val: AUROC 0.98xx CI95 [0.9xxx, 0.9xxx]
ensemble test: AUROC 0.97xx CI95 [0.9xxx, 0.9xxx]

Saved ...\outputs\final\final_model.json and predictions/val.csv, predictions/test.csv
```
**Đạt khi:**
- AUROC 5 seed đúng bằng 0,9744 / 0,9777 / 0,9781 / 0,9784 / 0,9786;
- `max diff` nhỏ hơn 1e-4.

**File tạo ra:** `outputs\final\final_model.json`, `outputs\final\predictions\val.csv`, `outputs\final\predictions\test.csv`.

**Nếu thấy `REPRODUCTION PROBLEMS` và script dừng:** **không** tự thêm `--allow-mismatch`. Chụp màn hình gửi nhóm,
vì thư mục RQ3 có thể không phải bản đã dùng để train.

### Bước 7.2. Hiệu chỉnh xác suất: `step2_calibrate.py` (dưới 1 phút)
**Làm gì:** tìm nhiệt độ T trên tập val (temperature scaling), rồi tính ECE (15 bin) và Brier score trước/sau trên val
và test.

Màn hình sẽ hiện:
```
Temperature fitted on val: T = 1.xxxx
val: ECE(top) 0.0xxx -> 0.0xxx, Brier 0.0xxx -> 0.0xxx
test: ECE(top) 0.0xxx -> 0.0xxx, Brier 0.0xxx -> 0.0xxx
Saved calibration.json and ...\figures\reliability.png
```
**Đọc kết quả:**
- T > 1: mô hình đang quá tự tin. T < 1: thiếu tự tin.
- ECE test sau hiệu chỉnh nên nhỏ hơn hoặc bằng trước. Nếu lớn hơn, cứ ghi đúng vào báo cáo.

**File tạo ra:** `calibration.json`, `figures\reliability.png` (mở xem hình); thêm cột `prob_cal` vào `predictions\*.csv`.

### Bước 7.3. Ngưỡng và vùng bất định: `step3_thresholds.py` (1–2 phút)
**Làm gì:**
- chọn ngưỡng trên val để độ nhạy ≥ 0,95, kèm ngưỡng Youden để so sánh;
- chọn vùng bất định sao cho 90% số ca val được chấp nhận;
- vẽ đường risk–coverage.

Màn hình sẽ hiện:
```
Threshold for val sensitivity >= 0.95: 0.xxxx   (Youden: 0.xxxx)
  sensitivity_target test: sens 0.9xxx spec 0.9xxx acc 0.9xxx
  youden             test: sens 0.9xxx spec 0.9xxx acc 0.9xxx
Uncertainty band (val coverage 90%): delta_logit 0.xxxx, P(adenoma) in [0.xxxx, 0.xxxx) -> abstain
  val: coverage 0.900, risk on accepted 0.0xxx (all 0.0xxx), sensitivity on accepted 0.9xxx
  test: coverage 0.9xx, risk on accepted 0.0xxx (all 0.0xxx), sensitivity on accepted 0.9xxx
Saved thresholds.json and ...\figures\risk_coverage.png
```
**Đạt khi:**
- val có `coverage 0.900`;
- con số `risk on accepted` nhỏ hơn con số `(all …)` ngay sau nó.

Độ nhạy trên test có thể lệch vài phần trăm so với 0,95, vì ngưỡng được chọn trên val; đó là bình thường.

**File tạo ra:** `thresholds.json`, `figures\risk_coverage.png`.

### Bước 7.4. Cổng chất lượng mô: `step4_tissue_gate.py` (1–3 phút)
**Làm gì:**
- đọc 30 ảnh qua ổ G: để kiểm tra code Otsu cho kết quả giống hệt metadata;
- chọn ngưỡng lượng mô trên val (ROI ít mô hơn ngưỡng sẽ bị từ chối).

Màn hình sẽ hiện:
```
val error on tissue-rich ROIs (>= 0.1): 0.0xx
val bands (band, n, band error, ratio | cumulative gated):
  [0.000, 0.010)  n=  xx  0.xxx  x…  |   xx (x.x%)
  [0.010, 0.020)  n=  xx  ...
  ...
Chosen tissue_min = 0.0x (extend while the newly gated band has val error >= 2.0x ...)
Survey check on 30 images: reproduced=True, max diff 0, threshold mismatches 0, unreadable 0
Saved tissue_gate.json and ...\figures\tissue_error.png
```
**Đạt khi:** có `reproduced=True`.

**Việc phải làm:** mở `figures\tissue_error.png` và xem ngưỡng được chọn có hợp lý không. Nếu muốn đổi cách chọn,
sửa mục `"tissue_gate"` trong `experiments\final\config.json`, chạy lại từ bước 7.4, và ghi lý do vào báo cáo.

**File tạo ra:** `tissue_gate.json`, `figures\tissue_error.png`.

### Bước 7.5. Quy tắc quyết định cuối: `step5_decision.py` (dưới 1 phút)
**Làm gì:** ghép ba điều kiện theo thứ tự (không đủ mô → bất định → dự đoán adenoma mà thiếu bằng chứng) rồi đánh
giá trên val và test.

Màn hình sẽ hiện:
```
val: coverage 0.8xx, abstain {'insufficient_tissue': xx, 'uncertain': xxx, 'no_verified_evidence': 0}, accepted sens 0.9xxx spec 0.9xxx acc 0.9xxx
test: coverage 0.8xx, abstain {...}, accepted sens ... spec ... acc ...
Saved decision_rule.json and decisions/val.csv, decisions/test.csv
NOTE: evidence gate pending; rerun this step (and steps 7-8) after TV2 delivers the summaries.
```
Dòng `NOTE: evidence gate pending` là **đúng**: cổng bằng chứng chờ kết quả RQ4 của TV2 (mục 9).

**File tạo ra:** `decision_rule.json`, `decisions\val.csv`, `decisions\test.csv`.

### Bước 7.6. Phân tích dữ liệu bổ sung: `step6_data_checks.py` (5–15 phút)
**Làm gì:**
- mức sàn "chỉ dùng lượng mô";
- AUROC sau khi bỏ ROI gần trống;
- danh sách ROI trống;
- tìm cặp ảnh val/test giống ảnh train nhất;
- vẽ hai tấm ảnh để xem bằng mắt.

Màn hình sẽ hiện:
```
tissue-only AUROC val: 0.73xx [...]
tissue-only AUROC test: 0.74xx [...]
ensemble test AUROC tissue    all: ...
ensemble test AUROC tissue >=0.02: ...
ensemble test AUROC tissue >=0.05: ...
ensemble test AUROC tissue  >=0.1: ...
blank ROIs: 107 (35 labelled adenoma) -> data_checks/blank_rois.csv
near-duplicate val: max cosine to train median 0.9x, max 0.9x, flagged [x, x]
near-duplicate test: ...
contact sheets: {...}
Saved data_checks.json and data_checks/
```
**Việc phải làm:**
1. Mở `outputs\final\data_checks\blank_adenoma.jpg`: các ROI gần như kính trắng nhưng mang nhãn adenoma (minh chứng nhiễu
   nhãn).
2. Mở `outputs\final\data_checks\nearest_pairs.jpg`: 30 cặp giống nhau nhất. Cặp nào trông như **cùng một vùng mô**, tìm
   `roi_id` của nó trong `data_checks\nearest_train_pairs.csv` (các dòng đầu, theo thứ tự trên ảnh) và ghi vào phần hạn
   chế của báo cáo. **Không** đổi split.

**File tạo ra:** `data_checks.json`, `data_checks\blank_rois.csv`, `data_checks\nearest_train_pairs.csv`, hai file `.jpg`.

### Bước 7.7. Bộ test hồi quy: `step7_regression.py` (dưới 1 phút)
**Làm gì:** chọn 20 ROI test cố định, phủ đủ các trường hợp (chấp nhận đúng, từ chối vì thiếu mô, từ chối vì bất định,
chấp nhận nhưng sai), rồi lưu kết quả kỳ vọng.

Màn hình sẽ hiện:
```
20 cases by group: {'accept_adenoma_correct': 5, 'accept_normal_correct': 5, 'insufficient_tissue': 3, 'uncertain': 3, 'accepted_error': 2, ...}
Saved ...\outputs\final\regression\expected_final.json
```
**File tạo ra:** `regression\expected_final.json`, `regression\regression_set.csv`.

### Bước 7.8. Model card: `step8_model_card.py` (dưới 1 phút)
**Làm gì:** viết `MODEL_CARD.md`; mọi con số lấy tự động từ các file JSON ở trên.

Mở `outputs\final\MODEL_CARD.md` và nhấn **Ctrl + Shift + V** để đọc. Chỗ nào câu chữ chưa ổn thì ghi chú lại; sửa sau
khi gom file ở bước 8.1.

### Bước 7.9. Phụ lục sửa báo cáo RQ3: `rq3_addendum.py` (3–5 phút)
**Làm gì:** tạo bảng cho báo cáo RQ3:
- cột validation;
- tốc độ encoder;
- kiểm định Virchow2 so với Phikon-v2 và UNI;
- vùng ảnh mỗi encoder nhìn thấy;
- đoạn văn về giấy phép.

Màn hình in ra các bảng dạng Markdown. Các file nằm ở `outputs\final\rq3_addendum\`; mở bằng Ctrl + Shift + V rồi chép
bảng vào báo cáo.

---

## Phần 8. Đưa kết quả lên GitHub

### Bước 8.1. Gom file kết quả vào repo
```powershell
python experiments/final/code/collect_for_git.py
```
Lệnh này chép các file nhỏ cần lưu từ `outputs\final` vào đúng chỗ trong repo. Màn hình sẽ hiện:
```
Copied 2x files into C:\TLCN\Patho-XAG:
  tests/regression/expected_final.json
  docs/MODEL_CARD.md
  docs/reports/final/calibration.json
  ...
  docs/reports/final/figures/reliability.png
  ...
```
Bây giờ nếu muốn sửa câu chữ model card, sửa trực tiếp `docs\MODEL_CARD.md`.

### Bước 8.2. Chạy lại test (lần này bộ hồi quy được kiểm tra)
```powershell
python -m unittest discover -s tests -p "test_final.py"
```
**Đạt khi:** dòng cuối là `OK (skipped=1)`.

### Bước 8.3. Commit và push
```powershell
git status
git add tests/regression docs/MODEL_CARD.md docs/reports/final
git commit -m "results(final): lock final model, calibration, abstention rule and data checks"
git push
```
`git status` phải liệt kê `tests/regression/`, `docs/MODEL_CARD.md`, `docs/reports/final/`. **Không** được có
`outputs/`, `.venv/` hay `local_paths.json`; Git đã bỏ qua các mục này.

### Bước 8.4. Tạo Pull Request
1. Mở https://github.com/JackyStar1011/Patho-XAG. Một dải vàng hiện ra: bấm **Compare & pull request**.
2. Kiểm tra dòng trên cùng: **base: chore/prepare-sharing** ← **compare: QuynhNhu/final-model**. Nếu base đang là
   `main`, bấm vào và đổi thành `chore/prepare-sharing`.
3. Tiêu đề: `TV1: final model, calibration, abstention rule, data checks`. Phần mô tả: dán các con số chính (AUROC mô
   hình gộp, T, ngưỡng, độ phủ).
4. Ở mục **Reviewers** bên phải, chọn TV2 và TV3, rồi bấm **Create pull request**. Chỉ merge khi nhóm đã đồng ý.

---

## Phần 9. Về sau

### Khi TV2 gửi kết quả RQ4
TV2 gửi hai file `evidence_summary_val.csv` và `evidence_summary_test.csv`.
1. Tạo thư mục `C:\TLCN\Patho-XAG\outputs\tv2_evidence` và chép hai file vào đó.
2. Chạy lần lượt:
   ```powershell
   python experiments/final/code/step5_decision.py --evidence-dir outputs/tv2_evidence
   python experiments/final/code/step7_regression.py
   python experiments/final/code/step8_model_card.py
   python experiments/final/code/collect_for_git.py
   python -m unittest discover -s tests -p "test_final.py"
   git add tests/regression docs/MODEL_CARD.md docs/reports/final
   git commit -m "results(final): enable evidence gate with TV2 RQ4 summaries"
   git push
   ```
   Pull Request đang mở sẽ tự cập nhật.

### Khi TV3 có Engine
```powershell
git fetch origin
git merge origin/<tên-nhánh-của-TV3>
python experiments/final/code/step7_regression.py engine
```
**Đạt khi:** `decision_agreement` bằng `1.0`. Engine phải load Virchow2 nên cần quyền Hugging Face, và trên CPU rất chậm
(hàng chục giây mỗi ROI). Chạy phần này trên máy RTX 3090 thuê: mục G3 trong `experiments/final/HUONG_DAN_GPU.md`.

### Bước 9 (S1) hoặc encode lại đặc trưng
Cần GPU. Làm trên máy RTX 3090 thuê theo `experiments/final/HUONG_DAN_GPU.md` (G1, G2, G4). Nếu không thuê được, có
thể dùng Colab với notebook `notebooks/04_final_colab.ipynb`, theo `HUONG_DAN_TV1.md`.

### Mở lại máy vào hôm sau
1. Mở VS Code; thư mục `C:\TLCN\Patho-XAG` thường tự mở lại. Nếu không: **File → Open Folder**.
2. Mở terminal mới; `(.venv)` phải tự hiện ở đầu dòng.
3. Gõ `git status` để chắc đang ở nhánh `QuynhNhu/final-model`.

Không cần giải nén lại RQ3, vì `local_paths.json` đã nhớ đường dẫn.

---

## Phần 10. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `py` hoặc `python` *is not recognized* | Cài Python 3.11 và tích **Add python.exe to PATH** (bước 1.3); đóng và mở lại VS Code |
| `pip install` báo lỗi khi cài `numpy==1.26.4` | `.venv` đang dùng Python 3.13. Xóa thư mục `.venv`, rồi làm lại bước 5.1 với `py -3.11` |
| *running scripts is disabled on this system* | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` (bước 5.2) |
| Nút ▷ báo `ModuleNotFoundError: No module named 'h5py'` (hoặc thư viện khác) | Chưa chọn interpreter `.venv` (bước 5.3) |
| `ModuleNotFoundError: No module named 'fcommon'` | Đang chạy file nằm sai chỗ; mọi file `.py` mới phải ở `experiments\final\code\` |
| `[paths]` in ra `data=None` | `local_paths.json` chưa có dòng `"data"`, hoặc chưa lưu (Ctrl + S) |
| `MISS CAMEL_dedup images` | Đường dẫn `"data"` sai; còn dấu `\`; hoặc tên thư mục là `Drive của tôi` thay cho `My Drive` |
| `Missing: …\config\experiment.json` | Chưa làm bước 6.5, hoặc `"rq3_output"` trong `local_paths.json` sai |
| `Missing: …\thresholds.json -> Run the step …` | Chạy bước sau trước bước trước; chạy lại đúng thứ tự |
| `[WinError 3] The system cannot find the path specified` với ổ G: | Google Drive for desktop chưa chạy; mở nó lên (biểu tượng ở khay hệ thống) |
| `MemoryError` | Đóng bớt chương trình khác; máy cần từ 8 GB RAM |
| `git push` báo `403` / *Permission denied* | Chưa là collaborator (bước 1.6) |
| `git status` thấy `tv1_final_model/` hoặc `experiments/final/final/` | Giải nén sai chỗ; xem cuối bước 4.3 |
