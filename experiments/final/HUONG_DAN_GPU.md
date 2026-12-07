# Hướng dẫn cho buổi thuê GPU (RTX 3090 24 GB) – phần việc TV1

Tài liệu này nói rõ phần nào của TV1 cần GPU, chuẩn bị gì trước để không tốn tiền thuê máy, và gõ lệnh gì khi đã có
máy. Các phần không cần GPU làm trên laptop theo `HUONG_DAN_VSCODE.md`.

---

## 1. Phần nào cần GPU

| Mã | Việc | Bắt buộc? | Khi nào làm | Thời gian trên RTX 3090 |
|---|---|---|---|---|
| — | Bước 0–8, phụ lục RQ3, viết báo cáo | — | Trên laptop, **không cần GPU** | — |
| **G1** | Encode lại đặc trưng Virchow2 cho 14.401 ROI | **Chỉ khi** bước 0 báo `MISS features/virchow2` | Trước bước 1 | Khoảng 1–2 giờ (xem mục 2) |
| **G2** | Huấn luyện lại 5 seed Virchow2 + TransMIL | **Chỉ khi** bước 0 báo thiếu `best.pt` | Sau G1 (nếu có) | 75–100 giây/seed, khoảng 10 phút cho 5 seed |
| **G3** | Chạy Engine của TV3 trên toàn bộ 2.185 ROI test (mục 7, ý thứ hai) | Bắt buộc | Sau khi TV3 có Engine | Tùy Engine; ước 20–60 phút |
| **G4** | Bước 9: ablation màu nhuộm S1 (Macenko và Reinhard) | Tùy chọn trong proposal | Bất cứ lúc nào sau bước 0 | Mỗi biến thể khoảng 1–2 giờ encode + khoảng 10 phút train; hai biến thể khoảng 2,5–4,5 giờ |

**Gộp vào một buổi thuê.** Làm xong bước 0–8 trên laptop trước để biết có cần G1, G2 hay không, rồi thuê máy **một
lần** cho G1 + G2 + G4. G3 làm chung với buổi thuê của TV3 (khi Engine xong), hoặc chung buổi với TV2 (RQ4 cũng cần
GPU). Ước tính một buổi đầy đủ: khoảng 1 giờ cài đặt và chép dữ liệu, cộng thời gian các việc ở bảng trên, tổng
**khoảng 4–8 giờ**.

---

## 2. Ước tính chính xác thời gian

Sau khi chạy bước 0 trên laptop, lệnh
```powershell
python experiments/final/code/step0_inputs.py check
```
in thêm mấy dòng ước tính, dựa trên tốc độ Virchow2 đã đo trên đúng RTX 3090 lúc chạy RQ3
(`benchmarks/virchow2/batch_plan.json`):
```
GPU time on the RQ3 GPU (Virchow2, FP32, xx patches/s from batch_plan.json):
  re-encode all 14,401 ROI (only if features/virchow2 is missing): ~x.x h + verify_data ~0.2 h
  step 9 (S1), per stain variant: ~x.x h encode + ~0.2 h training (5 seeds); two variants ~x.x h
```
Con số này chưa tính thời gian đọc ảnh từ ổ đĩa, nên thực tế có thể lâu hơn 20–50%. Hãy dùng nó để quyết định thuê
bao nhiêu giờ.

---

## 3. Chuẩn bị trước khi thuê (không tốn tiền GPU)

### 3.1. Quyền truy cập Virchow2 trên Hugging Face (làm sớm vì phải chờ duyệt)
Virchow2 là mô hình có kiểm soát truy cập (gated). Không có quyền thì G1, G3, G4 đều không chạy được.
1. Tạo tài khoản tại https://huggingface.co (nên dùng email trường).
2. Mở https://huggingface.co/paige-ai/Virchow2, đọc điều khoản và bấm nút yêu cầu quyền truy cập. Chờ đến khi trang
   hiện là đã được cấp quyền.
3. Vào https://huggingface.co/settings/tokens, bấm **Create new token**, chọn loại **Read**, rồi lưu token vào chỗ an
   toàn. Token bắt đầu bằng `hf_…`. **Không** dán token vào code, file trong repo hay chat.
4. Thử trên laptop, trong `.venv` của repo:
   ```powershell
   huggingface-cli login
   python -c "from huggingface_hub import HfApi; print(HfApi().model_info('paige-ai/Virchow2').sha)"
   ```
   **Đạt khi** dòng thứ hai in ra một mã commit dài. Nếu báo lỗi `403` hoặc `gated`, nghĩa là chưa được duyệt.

### 3.2. Máy thuê cần có

| Thứ | Yêu cầu |
|---|---|
| GPU | RTX 3090 24 GB (như RQ3) |
| Hệ điều hành | Ubuntu 20.04/22.04, driver NVIDIA hỗ trợ CUDA 12.1 trở lên |
| Ổ đĩa trống | **≥ 100 GB**: ảnh 29 GB, file nén RQ3, đặc trưng S1 2 × 3,7 GB, trọng số Virchow2 khoảng 2,5 GB, thư viện khoảng 6 GB |
| RAM | ≥ 32 GB |
| CPU | ≥ 8 nhân (chuẩn hóa màu ở G4 chạy song song trên CPU trong lúc GPU encode) |
| Truy cập | SSH (hoặc Jupyter có terminal), có Python 3.10–3.12 |

### 3.3. Những việc phải xong trên laptop trước buổi thuê
1. Nhánh `QuynhNhu/final-model` đã push lên GitHub.
2. Bước 0–8 đã chạy xong trên laptop, và bạn biết bảng `check` báo gì (có cần G1/G2 không).
3. Có token Hugging Face đã được duyệt (mục 3.1).
4. Chuẩn bị cách chép dữ liệu từ Drive sang máy thuê bằng **rclone** (mục 4.4). Cài rclone trên laptop trước để dùng
   lệnh `rclone authorize`: tải tại https://rclone.org/downloads/ và giải nén `rclone.exe` vào `C:\TLCN`.

---

## 4. Trên máy thuê: từng bước

Các lệnh dưới đây gõ trong terminal Linux của máy thuê (qua SSH). Thư mục làm việc là `/workspace`. Nếu nhà cung cấp
dùng thư mục khác (ví dụ `/root` hay `/home/user`), thay cho đúng.

### 4.1. Kiểm tra GPU
```bash
nvidia-smi
```
**Đạt khi** thấy `NVIDIA GeForce RTX 3090`, bộ nhớ `24576MiB`, và `CUDA Version: 12.x`.

### 4.2. Mở phiên `tmux`
Dùng tmux để lệnh vẫn chạy khi SSH bị ngắt:
```bash
tmux new -s tv1
```
- Thoát tạm mà lệnh vẫn chạy: nhấn **Ctrl + B**, thả ra, rồi nhấn **D**.
- Vào lại: `tmux attach -t tv1`.
- Nếu máy báo chưa có tmux: `apt-get update && apt-get install -y tmux` (thêm `sudo` ở đầu nếu không phải root).

### 4.3. Lấy code và tạo môi trường Python
```bash
cd /workspace
git clone https://github.com/JackyStar1011/Patho-XAG.git
cd Patho-XAG
git checkout QuynhNhu/final-model
python3 --version                       # phải là 3.10, 3.11 hoặc 3.12
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements/final.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
**Đạt khi** dòng cuối in ra `True NVIDIA GeForce RTX 3090`. Chạy thêm test:
```bash
python -m unittest discover -s tests -p "test_final.py"
```
Lệnh test phải ra `OK (skipped=3)`.

### 4.4. Chép dữ liệu từ Google Drive bằng rclone
1. Cài rclone trên máy thuê:
   ```bash
   curl https://rclone.org/install.sh | bash          # thêm sudo nếu cần: curl … | sudo bash
   ```
2. Tạo kết nối Drive:
   ```bash
   rclone config
   ```
   Trả lời lần lượt:
   - `n` (New remote), tên `gdrive`;
   - Storage: gõ số ứng với **Google Drive**;
   - `client_id` và `client_secret`: Enter để bỏ trống;
   - scope: `1` (full access); `service_account_file`: Enter;
   - *Edit advanced config?* `n`;
   - *Use web browser to automatically authenticate?* `n`.

   rclone in ra một dòng `rclone authorize "drive" "…"`. Trên **laptop**, mở PowerShell ở `C:\TLCN` và chạy đúng dòng
   đó: `.\rclone.exe authorize "drive" "…"`. Trình duyệt mở ra; đăng nhập đúng tài khoản được chia sẻ dữ liệu. Chép
   đoạn token PowerShell in ra, dán vào terminal máy thuê.

   Tiếp tục trả lời:
   - *Configure this as a Shared Drive?* `n`;
   - `y` để lưu, rồi `q` để thoát.
3. Kiểm tra thấy thư mục dự án (lối tắt `capstone_project` đã tạo trong "Drive của tôi" được rclone đi theo):
   ```bash
   rclone lsd gdrive:capstone_project
   ```
   Nếu báo `directory not found`: thư mục chỉ nằm trong "Được chia sẻ với tôi", chưa có lối tắt. Thêm
   `--drive-shared-with-me` vào **mọi** lệnh `rclone lsd`/`rclone copy` đọc từ `gdrive:capstone_project` (riêng lệnh
   ghi lên `gdrive:TLCN_TV1` ở mục 4.12 thì không thêm).
4. Chép ảnh (29 GB, khoảng 20–60 phút) rồi kiểm tra. Số ảnh đếm được phải **ít nhất** 14.401; nếu thư mục trên Drive
   còn giữ cả ảnh trùng đã loại thì con số lớn hơn, không sao. `verify_data.py` (mục 4.7) hoặc `check` (mục 4.5) sẽ
   kiểm tra đúng 14.401 ảnh cần dùng:
   ```bash
   rclone copy "gdrive:capstone_project/Dataset/CAMEL_dedup" /workspace/CAMEL_dedup --transfers 16 --checkers 16 -P
   find /workspace/CAMEL_dedup -name "*.png" | wc -l          # đếm toàn bộ ảnh
   ls /workspace/CAMEL_dedup                                   # phải thấy patches-0, patches-1, … như trên Drive
   ```
5. Chép file nén RQ3 (kết quả, và đặc trưng Virchow2 nằm ở file tar riêng):
   ```bash
   rclone copy "gdrive:capstone_project/rq3/archives/rq3_results.tar.gz" /workspace/ -P
   rclone copy "gdrive:capstone_project/rq3/archives/features_virchow2.tar" /workspace/ -P
   ```

### 4.5. Khai báo đường dẫn và lấy kết quả RQ3
```bash
cp experiments/final/local_paths.example.json experiments/final/local_paths.json
nano experiments/final/local_paths.json
```
Sửa `"data"` thành `"/workspace/CAMEL_dedup"`. Lưu bằng Ctrl + O rồi Enter, thoát bằng Ctrl + X. Sau đó:
```bash
python experiments/final/code/step0_inputs.py extract --archive /workspace/rq3_results.tar.gz /workspace/features_virchow2.tar --to outputs/rq3_extract --save
python experiments/final/code/step0_inputs.py check
rm /workspace/rq3_results.tar.gz /workspace/features_virchow2.tar   # giải phóng ổ đĩa sau khi giải nén
```

### 4.6. Đăng nhập Hugging Face
```bash
huggingface-cli login
```
Dán token `hf_…`. Khi được hỏi *Add token as git credential?*, trả lời `n`.

### 4.7. G1: encode lại Virchow2 (chỉ khi `check` báo `MISS features/virchow2`)
```bash
RQ3=$(python -c "import json; print(json.load(open('experiments/final/local_paths.json'))['rq3_output'])")
BATCH=$(python -c "import json; print(json.load(open('$RQ3/benchmarks/virchow2/batch_plan.json'))['selected']['batch'])" 2>/dev/null || echo 16)
cd "$RQ3/code"
PATHOXAG_ROOT="$RQ3" CAMEL_ROOT=/workspace/CAMEL_dedup python verify_data.py
PATHOXAG_ROOT="$RQ3" CAMEL_ROOT=/workspace/CAMEL_dedup python encode.py virchow2 --batch $BATCH
cd /workspace/Patho-XAG
python experiments/final/code/step0_inputs.py check
```
- `verify_data.py` kiểm tra SHA256 cả 14.401 ảnh, mất khoảng 10 phút.
- `encode.py` dùng đúng revision Virchow2 đã khóa trong `config/revisions.json` của RQ3, nên đặc trưng khớp với lúc
  train. Nếu bị ngắt, chạy lại đúng lệnh; script tự bỏ qua các shard đã xong.
- **Đạt khi** `check` báo `OK features/virchow2`.
- Đặc trưng encode lại trên GPU có thể lệch với bản cũ ở chữ số thập phân rất nhỏ. Nếu bước 1 báo lệch nhỏ (dòng
  `max diff val … test …` cỡ 1e-4 đến 1e-3) và AUROC từng seed vẫn khớp đến 3 chữ số, chạy lại bước 1 với `--allow-mismatch`,
  rồi ghi một câu vào báo cáo.

### 4.8. G2: huấn luyện lại 5 seed (chỉ khi thiếu `best.pt`)
`train.py` của RQ3 tự bỏ qua seed nào đã có `complete.json`. Vì vậy phải cất thư mục run cũ sang tên khác trước khi
train lại. Nếu bỏ qua mục 4.7 hoặc vừa mở lại tmux, đặt lại biến `RQ3` trước (dòng đầu tiên dưới đây):
```bash
RQ3=$(python -c "import json; print(json.load(open('experiments/final/local_paths.json'))['rq3_output'])")
cd "$RQ3/code"
for s in 42 43 44 45 46; do
  [ -f "$RQ3/runs/virchow2_s$s/best.pt" ] && continue          # seed này còn checkpoint thì giữ nguyên
  [ -d "$RQ3/runs/virchow2_s$s" ] && mv "$RQ3/runs/virchow2_s$s" "$RQ3/runs/virchow2_s$s.old"
  PATHOXAG_ROOT="$RQ3" python train.py virchow2 --seed $s
done
cd /workspace/Patho-XAG
```
Checkpoint mới không trùng khít với số đã công bố. Ở bước 1 phải chạy kèm `--allow-mismatch` và ghi rõ chuyện này
trong báo cáo.

### 4.9. Chạy bước 1–8 trên máy thuê (chỉ cần nếu đã làm G1/G2, hoặc trước G3)
Mất khoảng 15 phút:
```bash
for s in step1_finalize step2_calibrate step3_thresholds step4_tissue_gate step5_decision step6_data_checks step7_regression step8_model_card rq3_addendum; do
  python experiments/final/code/$s.py || break
done
```
- Nếu đã làm G2, hoặc bước 1 dừng vì lệch nhỏ sau G1 (mục 4.7): chạy riêng
  `python experiments/final/code/step1_finalize.py --allow-mismatch` trước, rồi chạy vòng lặp trên sau khi xóa
  `step1_finalize` khỏi danh sách.
- Nếu bạn đã chạy bước 1–8 trên laptop và **không** làm G1/G2, chỉ cần chạy bước 1–5 trước G3 (G3 cần
  `decisions/test.csv`).

### 4.10. G4: ablation màu nhuộm S1 (tùy chọn)
```bash
python experiments/final/code/step9_stain.py prepare
python experiments/final/code/step9_stain.py encode --variant macenko
python experiments/final/code/step9_stain.py train --variant macenko
python experiments/final/code/step9_stain.py encode --variant reinhard
python experiments/final/code/step9_stain.py train --variant reinhard
python experiments/final/code/step9_stain.py report
```
- `prepare` (vài phút): tạo hai thư mục `outputs/final/s1/macenko` và `outputs/final/s1/reinhard`, chọn ảnh tham chiếu
  từ tập train, fit bộ chuẩn hóa màu.
- `encode`:
  - batch lấy đúng batch RQ3 đã đo;
  - CPU chuẩn hóa màu song song trong lúc GPU encode;
  - màn hình in tiến độ `shard i/451, … ROI/s, ~… min left`;
  - bị ngắt thì chạy lại đúng lệnh, script tự chạy tiếp từ shard đã xong.
- `train`: dùng nguyên code huấn luyện của RQ3, 5 seed.
- `report`: in bảng so sánh AUROC val/test của bản không chuẩn hóa, Macenko và Reinhard, kèm CI95 theo WSI.

### 4.11. G3: chạy Engine trên toàn bộ tập test (khi TV3 có Engine)
```bash
git fetch origin
git merge origin/<tên-nhánh-của-TV3>
python experiments/final/code/step7_regression.py engine
PATHOXAG_ENGINE_TEST=1 CAMEL_ROOT=/workspace/CAMEL_dedup python -m unittest discover -s tests -p "test_final.py"
```
**Đạt khi:** `decision_agreement` bằng `1.0` và test ra `OK`. `seconds_per_roi` là thời gian xử lý mỗi ROI để ghi vào
báo cáo.

### 4.12. Mang kết quả về
Không push từ máy thuê, để khỏi phải để mật khẩu hay token GitHub trên máy người khác. Đưa kết quả qua Drive:
```bash
python experiments/final/code/collect_for_git.py --to /workspace/for_git
rclone copy /workspace/for_git gdrive:TLCN_TV1/for_git_gpu -P
```
Trên laptop:
1. Tải thư mục `TLCN_TV1/for_git_gpu` từ Drive về.
2. Chép `docs` và `tests` bên trong vào `C:\TLCN\Patho-XAG` (chọn ghi đè).
3. Commit và push như Phần 8 của `HUONG_DAN_VSCODE.md`, với commit message ví dụ
   `results(final): add S1 stain ablation and engine run`.

Nếu đã làm G1/G2 và chạy lại bước 1–8 trên máy thuê, thư mục này cũng chứa kết quả mới của bước 1–8. Đó là bản dùng
để nộp; nó thay cho bản chạy trên laptop.

### 4.13. Trước khi trả máy (bắt buộc)
Máy thuê sẽ được giao cho người khác, nên phải xóa mọi thứ riêng tư và trọng số có giấy phép:
```bash
huggingface-cli logout
rm -rf ~/.cache/huggingface                   # trọng số Virchow2 – giấy phép không cho phát tán
rm -f ~/.config/rclone/rclone.conf            # token rclone có quyền vào toàn bộ Drive của bạn
rm -rf /workspace/CAMEL_dedup /workspace/Patho-XAG /workspace/for_git
```
Kiểm tra trên Drive rằng `TLCN_TV1/for_git_gpu` đã đủ file **trước** khi xóa.
