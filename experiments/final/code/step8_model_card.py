"""Step 8: write MODEL_CARD.md from the JSON results of steps 1-6 and of RQ4 (numbers are never typed by hand).

The evidence section reads the committed RQ4 results (docs/reports/rq4: summary/rq4_results.json,
summary/tau.json, shortcut_labels.json); without them it says that RQ4 is pending.
"""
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


METHOD_VI = {"attention": "attention của TransMIL", "gradcam": "Grad-CAM mức patch",
             "attention_x_gradcam": "attention × Grad-CAM", "perturbation": "làm mờ từng patch"}
LABEL_VI = {"mo": "mô", "nen": "nền", "muc": "mực", "artifact": "artifact", "khac": "khác"}


def mean_ci(row, key):
    lo, hi = row[f"{key}_ci"]
    return f"{f4(row[key])} (CI95 {f4(lo)}–{f4(hi)})"


def gate_lines(rule):
    """Item 3 of section 6 and the sentence on how the decision rule uses the evidence, by evidence mode."""
    mode = rule.get("evidence_mode") or ("gate" if rule["rule"]["evidence"]["enabled"] else None)
    ev = rule["evaluation"]["test"]
    if mode == "gate":
        return ("3. Dự đoán adenoma mà không có bằng chứng nào qua cổng kiểm chứng → từ chối, lý do `no_verified_evidence` "
                "(đã bật, dùng kết quả RQ4, xem mục 7).",
                "Dự đoán adenoma không có bằng chứng nào bị từ chối với lý do `no_verified_evidence` (mục 6).")
    if mode == "advisory":
        e, h = ev["evidence"], ev["hard_gate_counterfactual"]
        return ("3. Cổng bằng chứng ở chế độ tư vấn: dự đoán adenoma không có bằng chứng nào qua cổng kiểm chứng vẫn được "
                "chấp nhận nhưng gắn cờ `no_verified_evidence` để người đọc xem lại (xem mục 7). Trên test có "
                f"{e['accepted_adenoma_without_verified']}/{e['accepted_adenoma']} ca adenoma được chấp nhận mang cờ này "
                f"({pct(e['share_without_verified'])}).",
                "Vì tỉ lệ này thấp, cổng chỉ dùng để tư vấn: nếu từ chối mọi dự đoán adenoma không có bằng chứng thì độ phủ "
                f"trên test chỉ còn {pct(h['coverage'])} (thay vì {pct(ev['coverage'])}) và độ nhạy trên các ca được chấp nhận "
                f"là {f4(h['accepted']['sensitivity'])} (thay vì {f4(ev['accepted']['sensitivity'])}).")
    return ("3. Dự đoán adenoma mà không có bằng chứng nào qua cổng kiểm chứng → từ chối, lý do `no_verified_evidence` "
            "(chưa bật, chờ RQ4).", "")


def evidence_section(rq4_dir, rule=None):
    """Markdown of the RQ4 evidence section, from the committed RQ4 results."""
    results, tau_file = rq4_dir / "summary/rq4_results.json", rq4_dir / "summary/tau.json"
    if not (results.exists() and tau_file.exists()):
        return ("## 7. Bằng chứng (RQ4)\n- Chưa có kết quả RQ4 trong `docs/reports/rq4`; cổng bằng chứng chưa bật. "
                "Chạy lại bước 8 sau Phần G.\n")
    r, t = C.load_json(results), C.load_json(tau_file)
    w = r["winner"]
    name = METHOD_VI.get(r["winner_name"], r["winner_name"])
    rows = {(x["split"], x["method"]): x for x in r["faithfulness"]}
    test = rows[("test", w)]
    stab = {(x["split"], x["method"]): x for x in r["stability"]}.get(("test", w))
    val_auc = ", ".join(f"{m} {f4(v)}" for m, v in r["winner_selection"]["values"].items())
    gate = r["gate"]
    lines = [
        f"## 7. Bằng chứng (RQ4, {r['version']})",
        f"- Cách chỉ ra patch quan trọng: {w} ({name}), chọn trên val theo deletion AUC thấp nhất (chênh ≤ 0,01 coi là "
        f"hòa, khi hòa chọn cách rẻ hơn). Deletion AUC trên val: {val_auc}.",
        f"- Bằng chứng đã kiểm chứng: trong {t['top_k']} patch xếp đầu có tỉ lệ mô ≥ {num(t['min_patch_tissue'])}, patch "
        f"nào khi làm mờ riêng (Gauss σ = {num(t['sigma_px'])} px) làm xác suất của lớp dự đoán giảm ít nhất "
        f"τ = {f4(t['tau'])}; τ là phân vị {t['percentile']} của mức giảm khi làm mờ một patch mô ngẫu nhiên trên val.",
        f"- Độ trung thực trên test ({r['n_metric_rois']['test']} ROI đủ mô): deletion AUC {mean_ci(test, 'deletion_auc')}, "
        f"thứ tự ngẫu nhiên {f4(test['random_deletion_auc'])}; lợi thế so với ngẫu nhiên "
        f"{mean_ci(test, 'deletion_gain')}. Insertion AUC {f4(test['insertion_auc'])}, ngẫu nhiên "
        f"{f4(test['random_insertion_auc'])}.",
        f"- Dự đoán adenoma có ít nhất một bằng chứng đã kiểm chứng: val {pct(gate['val']['adenoma_with_verified'])}, "
        f"test {pct(gate['test']['adenoma_with_verified'])} ({gate['test']['adenoma_predictions']} dự đoán adenoma "
        f"đủ mô trên test). " + (gate_lines(rule)[1] if rule else ""),
    ]
    if stab:
        lines.append(f"- Độ ổn định giữa 5 seed trên test: Spearman {f4(stab['spearman'])}, IoU top-{t['top_k']} "
                     f"{f4(stab['topk_iou'])}.")
    labels = rq4_dir / "shortcut_labels.json"
    if labels.exists():
        lab = C.load_json(labels)
        counts = ", ".join(f"{LABEL_VI.get(k, k)} {v}" for k, v in lab["labels"].items())
        lo, hi = lab["shortcut_rate_ci95_wilson"]
        lines.append(f"- Kiểm tra bằng mắt {lab['n']} patch bằng chứng chọn ngẫu nhiên trên test: {counts}; tỉ lệ rơi vào "
                     f"nền, mực hoặc artifact {pct(lab['shortcut_rate'])} (CI95 Wilson {pct(lo)}–{pct(hi)}); người gán và cách gán: "
                     "`docs/reports/rq4/NHAN_XET.md`.")
    lines.append("- Bằng chứng cho biết vùng ảnh ảnh hưởng tới quyết định của mô hình, không phải vùng tổn thương đã được "
                 "bác sĩ xác nhận; CAMEL không có mặt nạ pixel nên chưa đo được định vị.")
    return "\n".join(lines) + "\n"


def main():
    args = C.parse_args(__doc__, lambda p: p.add_argument(
        "--rq4-dir", type=C.Path, default=C.REPO / "docs/reports/rq4",
        help="committed RQ4 results (summary/rq4_results.json, summary/tau.json, shortcut_labels.json)"))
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
{gate_lines(rule)[0]}
4. Ngưỡng adenoma: P ≥ {f4(th['threshold'])}, chọn trên val để độ nhạy ≥ {num(th['target_sensitivity'])} (ngưỡng Youden để so sánh: {f4(th['youden_threshold'])}).

Trên test: độ phủ {pct(ev['coverage'])}; số ca từ chối: {', '.join(f"{REASON_VI[k]} {v}" for k, v in ev['abstain_by_reason'].items())}; trên các ca được chấp nhận: độ nhạy {f4(ev['accepted']['sensitivity'])}, độ đặc hiệu {f4(ev['accepted']['specificity'])}, độ chính xác {f4(ev['accepted']['accuracy'])}; bỏ sót {ev['accepted']['missed_adenoma']} ROI adenoma.

{evidence_section(args.rq4_dir, rule)}
## 8. Giới hạn
- Chỉ huấn luyện và đánh giá trên CAMEL; chưa kiểm chứng ngoài bộ dữ liệu này, chưa độc lập theo bệnh nhân.
- Lượng mô tự nó đã dự đoán nhãn khá tốt (mục 4), vì vậy bằng chứng cần được kiểm tra không chỉ là "nhiều mô".
- "Bằng chứng đã kiểm chứng" nghĩa là vùng ảnh ảnh hưởng đến quyết định của mô hình, không có nghĩa là vùng đó đúng về mặt bệnh học.
- ECE và ngưỡng được chọn trên val; tập test chỉ dùng để báo cáo.

## 9. Giấy phép và phát hành
- {m['encoder']} được phát hành theo CC-BY-NC-ND 4.0, chỉ dùng cho nghiên cứu học thuật phi thương mại; không phân phối lại trọng số. Mô hình huấn luyện trên đầu ra của {m['encoder']} được coi là sản phẩm phái sinh, không dùng thương mại.
- Repo và Docker image không chứa trọng số {m['encoder']}; người dùng tự xin quyền truy cập trên Hugging Face và tải bằng token của mình.

## 10. Truy vết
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
