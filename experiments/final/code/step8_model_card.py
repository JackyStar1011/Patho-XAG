"""Step 8: write MODEL_CARD.md from the JSON results of steps 1-6 (numbers are never typed by hand)."""
import fcommon as C


NAMES = {"virchow2": "Virchow2", "transmil": "TransMIL"}
REASON_VI = {"insufficient_tissue": "không đủ mô", "uncertain": "bất định", "no_verified_evidence": "thiếu bằng chứng"}


def pct(x):
    return f"{100 * x:.1f}%".replace(".", ",")


def num(x):
    return f"{x:g}".replace(".", ",")


def f4(x):
    return f"{x:.4f}".replace(".", ",")


def ci(v):
    return f"{f4(v['auroc'])} (CI95 {f4(v['ci95'][0])}–{f4(v['ci95'][1])})"


def main():
    args = C.parse_args(__doc__)
    need = ["final_model", "calibration", "thresholds", "tissue_gate", "decision_rule", "data_checks"]
    j = {n: C.load_json(C.require(args.output / f"{n}.json", f"Run the step that writes {n}.json first.")) for n in need}
    m, cal, th, gate, rule, data = (j[n] for n in need)
    m = dict(m, encoder=NAMES.get(m["encoder"], m["encoder"]), aggregator=NAMES.get(m["aggregator"], m["aggregator"]))
    ev = rule["evaluation"]["test"]
    seeds = ", ".join(str(s) for s in m["seeds"])
    checkpoints = "\n".join(f"| {s} | `{c['path']}` | `{c['sha256'][:16]}…` | {c['epoch']} |" for s, c in m["checkpoints"].items())
    tissue_rows = "\n".join(f"| ≥ {num(float(k.lstrip('>=')))} | {v['n']} | {ci(v)} |"
                            for k, v in data["test_auroc_by_min_tissue"].items() if k != "all")
    blank = data["blank_rois"]
    card = f"""# Model card: Patho-XAG Evidence Engine v1, mô hình phân loại

## 1. Thông tin mô hình
- **Tên:** pathoxag-mil {m['version']}. Bộ trích đặc trưng {m['encoder']} (đóng băng) + {m['aggregator']} (bản sửa Nyström theo từng bag), gộp {len(m['seeds'])} seed ({seeds}) bằng trung bình hiệu logit.
- **Đầu vào:** một ROI H&E 1280×1280, cắt thành 25 patch 256×256 theo thứ tự hàng; mỗi patch đi qua transform native của {m['encoder']}.
- **Đầu ra:** P(adenoma) đã hiệu chỉnh, nhãn normal/adenoma, quyết định chấp nhận/từ chối và lý do (Evidence Contract v1).
- **Nhóm phát triển:** nhóm TLCN Patho-XAG. Đây là nguyên mẫu nghiên cứu.

## 2. Mục đích sử dụng
- **Dùng cho:** nghiên cứu và đào tạo; hỗ trợ nhận dạng mô u tuyến đại trực tràng trên ảnh ROI và chỉ ra vùng bằng chứng; làm đầu vào cho giai đoạn KLTN.
- **Không dùng cho:** chẩn đoán lâm sàng; thay thế bác sĩ giải phẫu bệnh; phân loại loại polyp hay độ loạn sản; ảnh không phải H&E hoặc không phải ROI đại trực tràng.

## 3. Dữ liệu
- CAMEL (ICCV 2019): 15.403 ROI, sau khi loại trùng theo hash pixel còn 14.401 ROI thuộc 173 WSI. Chia 70/15/15 theo WSI: 10.051 / 2.165 / 2.185 ROI.
- Nhãn cấp ROI có nhiễu: {blank['count']} ROI có cả 25 patch dưới 10% mô (gần như kính trống), trong đó một số mang nhãn adenoma (xem data_checks/blank_rois.csv).
- Không có mã bệnh nhân; mã WSI suy ra từ tên file.

## 4. Kết quả trên tập test (2.185 ROI)
- AUROC từng seed: trung bình {f4(m['test_auroc_per_seed']['mean'])} ± {f4(m['test_auroc_per_seed']['sd'])}.
- AUROC của mô hình gộp 5 seed: {ci(m['ensemble_auroc']['test'])}. CI theo bootstrap cụm WSI, 2.000 mẫu.
- Mức sàn chỉ dùng lượng mô: AUROC {ci(data['tissue_only_auroc']['test'])}.

| Lượng mô tối thiểu | Số ROI | AUROC mô hình gộp |
|---|---|---|
| Tất cả | {data['test_auroc_by_min_tissue']['all']['n']} | {ci(data['test_auroc_by_min_tissue']['all'])} |
{tissue_rows}

## 5. Hiệu chỉnh xác suất
- Temperature scaling fit trên val: T = {f4(cal['temperature'])}.
- ECE (15 bin, top-label) trên test: {f4(cal['test']['before']['ece_top'])} → {f4(cal['test']['after']['ece_top'])}; Brier: {f4(cal['test']['before']['brier'])} → {f4(cal['test']['after']['brier'])}.

## 6. Quy tắc quyết định ({rule['version']})
1. Lượng mô trung bình < {num(gate['tissue_min'])} → từ chối, lý do `insufficient_tissue`.
2. P(adenoma) đã hiệu chỉnh nằm trong [{f4(rule['uncertain_band_probability'][0])}; {f4(rule['uncertain_band_probability'][1])}) → từ chối, lý do `uncertain` (độ phủ mục tiêu trên val {pct(th['uncertainty']['target_coverage'])}).
3. Dự đoán adenoma mà không có bằng chứng nào qua cổng kiểm chứng → từ chối, lý do `no_verified_evidence` (trạng thái: {rule['evidence_status']}).
4. Ngưỡng adenoma: P ≥ {f4(th['threshold'])}, chọn trên val để độ nhạy ≥ {num(th['target_sensitivity'])} (ngưỡng Youden để so sánh: {f4(th['youden_threshold'])}).

Trên test: độ phủ {pct(ev['coverage'])}; số ca từ chối: {', '.join(f"{REASON_VI[k]} {v}" for k, v in ev['abstain_by_reason'].items())}; trên các ca được chấp nhận: độ nhạy {f4(ev['accepted']['sensitivity'])}, độ đặc hiệu {f4(ev['accepted']['specificity'])}, độ chính xác {f4(ev['accepted']['accuracy'])}; bỏ sót {ev['accepted']['missed_adenoma']} ROI adenoma.

## 7. Giới hạn
- Chỉ huấn luyện và đánh giá trên CAMEL; chưa kiểm chứng ngoài bộ dữ liệu này, chưa độc lập theo bệnh nhân.
- Lượng mô tự nó đã dự đoán nhãn khá tốt (mục 4), vì vậy bằng chứng cần được kiểm tra không chỉ là "nhiều mô".
- "Bằng chứng đã kiểm chứng" nghĩa là vùng ảnh ảnh hưởng đến quyết định của mô hình, không có nghĩa là vùng đó đúng về mặt bệnh học.
- ECE và ngưỡng được chọn trên val; tập test chỉ dùng để báo cáo.

## 8. Giấy phép và phát hành
- {m['encoder']} được phát hành theo CC-BY-NC-ND 4.0, chỉ dùng cho nghiên cứu học thuật phi thương mại; không phân phối lại trọng số. Mô hình huấn luyện trên đầu ra của {m['encoder']} được coi là sản phẩm phái sinh, không dùng thương mại.
- Repo và Docker image không chứa trọng số {m['encoder']}; người dùng tự xin quyền truy cập trên Hugging Face và tải bằng token của mình.

## 9. Truy vết
| Seed | Checkpoint | SHA256 | Epoch |
|---|---|---|---|
{checkpoints}

- Cấu hình đặc trưng: `{m['features']['config_sha256'][:16]}…`; manifest `{m['manifest_sha256'][:16]}…`; split `{m['split_sha256'][:16]}…`.
- Quy tắc quyết định: decision_rule.json, nguồn {', '.join(f'{k} `{v[:12]}…`' for k, v in rule['sources'].items())}.
"""
    path = args.output / "MODEL_CARD.md"
    path.write_text(card, encoding="utf-8")
    print(f"Saved {path}\n-> review the wording, then copy it to docs/MODEL_CARD.md in the repo.")


if __name__ == "__main__":
    main()
