"""RQ4_REPORT.md (Vietnamese) from outputs/rq4/<run>/summary. Copy it with the summary files into
docs/reports/rq4 after the full run (Phần F)."""
import json

import pandas as pd

import rcommon as R
from rcommon import C


def ci(row, col, digits=3):
    value = row[f"{col}_ci"]
    lo, hi = json.loads(value) if isinstance(value, str) else value
    return f"{row[col]:.{digits}f} [{lo:.{digits}f}; {hi:.{digits}f}]"


def faith_table(table, split):
    t = table[table.split == split].set_index("method")
    lines = ["| Phương pháp | Deletion AUC ↓ | Insertion AUC ↑ | AOPC ↑ | Lợi thế deletion so với ngẫu nhiên |",
             "|---|---|---|---|---|"]
    for m in ["X1", "X2", "X3", "X4"]:
        if m in t.index:
            r = t.loc[m]
            lines.append(f"| {m} {r['name']} | {ci(r, 'deletion_auc')} | {ci(r, 'insertion_auc')} | {ci(r, 'aopc')} | "
                         f"{ci(r, 'deletion_gain')} |")
    r = t.iloc[0]
    lines.append(f"| ngẫu nhiên (10 thứ tự) | {ci(r, 'random_deletion_auc')} | {ci(r, 'random_insertion_auc')} | "
                 f"{ci(r, 'random_aopc')} | 0 |")
    return "\n".join(lines)


def main():
    args = R.parse_args(__doc__)
    log = R.Log(args.run_dir, "report")
    out = args.run_dir / "summary"
    res = C.load_json(C.require(out / "rq4_results.json", "Run summarize.py first."))
    table = pd.DataFrame(res["faithfulness"])
    winner, tau = res["winner"], res["tau"]
    cfg = R.CONFIG
    prov = C.load_json(args.run_dir / "provenance_compute.json") if (args.run_dir / "provenance_compute.json").exists() else {}
    stab = pd.DataFrame(res["stability"])
    sc = pd.DataFrame(res["shortcut"])
    gate = res["gate"]
    lines = [f"# Báo cáo RQ4 – độ trung thực của bằng chứng ({res['run']})", ""]
    if res["smoke"]:
        lines += ["> **Chạy thử 4 ROI (smoke).** Chỉ để kiểm tra code chạy hết chuỗi; các con số dưới đây "
                  "không có ý nghĩa thống kê và không được đưa vào luận văn.", ""]
    lines += [
        "## 1. Thiết lập", "",
        f"- Cấu hình `experiments/rq4/config.json` {res['version']}, sha256 `{res['config_sha256'][:16]}…`.",
        f"- Mô hình: bundle `{cfg['model']['bundle']}` (sha256 `{str(prov.get('bundle_sha256'))[:16]}…`), "
        f"5 seed {cfg['model']['seeds']}, xác suất đã hiệu chỉnh của lớp được dự đoán.",
        f"- Làm mờ Gaussian σ = {res['sigma_px']} px trên từng patch 256 px, mã hóa lại bằng Virchow2 "
        f"(revision `{str(prov.get('encoder_revision'))[:12]}…`).",
        f"- ROI: val {res['n_rois']['val']}, test {res['n_rois']['test']}; tính chỉ số trên "
        f"val {res['n_metric_rois']['val']}, test {res['n_metric_rois']['test']} ROI "
        f"(bỏ ROI bị từ chối vì thiếu mô: {cfg['data']['metrics_exclude_insufficient_tissue']}).",
        f"- Khoảng tin cậy 95%: bootstrap theo WSI, {res['bootstrap_samples']} mẫu.",
        f"- Máy: {prov.get('device')} {prov.get('gpu') or ''}; torch {prov.get('torch')}; commit `{str(prov.get('git_commit'))[:10]}`.",
        "", "## 2. Ngưỡng τ và phương pháp thắng (chọn trên val)", "",
        f"- τ = **{tau:.4f}**: phân vị {cfg['gate']['tau']['percentile']} của Δp khi làm mờ một patch mô ngẫu nhiên "
        f"({res['tau_draws']} lượt rút trên val).",
        f"- Phương pháp thắng: **{winner} ({res['winner_name']})**. Deletion AUC trên val: "
        + ", ".join(f"{m} {v:.4f}" for m, v in res["winner_selection"]["values"].items())
        + f"; hòa trong biên {cfg['winner']['tie_margin']}: {res['winner_selection']['tied']}.",
        "", "## 3. Độ trung thực trên test", "", faith_table(table, "test"), "",
        "Val (dùng để chọn):", "", faith_table(table, "val"), "",
        "## 4. Cổng kiểm chứng", "",
        "| Tập | Tỉ lệ patch top-5 đạt Δp ≥ τ (phương pháp thắng) | Số patch kiểm chứng trung bình | "
        "Dự đoán adenoma có ≥ 1 bằng chứng |", "|---|---|---|---|"]
    for s in R.SPLITS:
        g = gate[s]
        lines.append(f"| {s} | {g['topk_pass_rate'][winner]:.3f} | {g['mean_n_verified']:.2f} | "
                     f"{g['adenoma_with_verified']:.3f} ({g['adenoma_predictions']} dự đoán) |")
    lines += ["", "Tỉ lệ top-5 đạt τ theo từng phương pháp (test): "
              + ", ".join(f"{m} {v:.3f}" for m, v in gate["test"]["topk_pass_rate"].items()), "",
              "`summary/evidence_summary_val.csv` và `evidence_summary_test.csv` (cột roi_id, n_verified) là đầu vào của "
              "`step5_decision.py --evidence-dir` ở Phần G.", "",
              "## 5. Độ ổn định giữa các seed", "", "| Phương pháp | Spearman (test) | IoU top-5 (test) |", "|---|---|---|"]
    for _, r in stab[stab.split == "test"].iterrows():
        lines.append(f"| {r['method']} | {r['spearman']:.3f} | {r['topk_iou']:.3f} |")
    lines += ["", "## 6. Kiểm tra đường tắt", "", "| Phương pháp | Tỉ lệ patch nền trong top-5 (chưa lọc) | Tỉ lệ patch nền của ROI |",
              "|---|---|---|"]
    for _, r in sc[sc.split == "test"].iterrows():
        lines.append(f"| {r['method']} | {r['topk_background_share']:.3f} | {r['roi_background_share']:.3f} |")
    pg = res.get("pixel_gradcam")
    if pg:
        frac = pg["mean_background_cam_fraction"]
        lines += ["", f"Grad-CAM trong patch ({pg['n_rois']} ROI, {pg['n_patches']} patch top-5): trung bình "
                  + (f"{frac:.3f}" if frac is not None else "không tính được")
                  + " khối lượng bản đồ nằm trên điểm ảnh nền."]
    lines += ["", "Contact sheet 50 patch bằng chứng: `figures/contact_sheet_evidence.jpg`; gán nhãn trong "
              "`figures/contact_sheet_labels.csv` (cột nhan: " + ", ".join(cfg["shortcut_check"]["labels"]) + ") ở Phần G.", ""]
    if res["sigma_sensitivity"]:
        lines += ["## 7. Độ nhạy theo σ (val, chỉ báo cáo)", "", "| σ (px) | ROI | τ | P sau khi mờ hết | "
                  + " | ".join(f"Deletion AUC {m}" for m in ["X1", "X2", "X3", "X4"]) + " | Ngẫu nhiên |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(res["sigma_sensitivity"], key=lambda r: r["sigma_px"]):
            lines.append(f"| {r['sigma_px']:g} | {r['n_rois']} | {r['tau']:.4f} | {r['p_all_blurred']:.3f} | "
                         + " | ".join(f"{r[f'deletion_auc_{m}']:.3f}" for m in ["X1", "X2", "X3", "X4"])
                         + f" | {r['random_deletion_auc']:.3f} |")
        lines.append("")
    enc = res.get("encode_check")
    if enc:
        lines += ["## 8. Kiểm tra tái lập", "", f"- Mã hóa lại {len(enc['rois'])} ROI gốc: cosine nhỏ nhất "
                  f"{enc['min_cosine']:.6f}, chênh lệch lớn nhất {enc['max_abs_diff']:.1e} → "
                  f"{'khớp cache RQ3' if enc['passed'] else 'KHÔNG khớp'}.",
                  f"- Logit ensemble từ cache khớp Phần B (≤ {cfg['reproduction_check']['logit_tolerance']}).", ""]
    lines += ["## 9. Cờ cảnh báo", "", "- " + ("; ".join(res["flags"]) if res["flags"] else "không có"), "",
              "## 10. Tệp kết quả", "",
              "- `summary/`: rq4_results.json, faithfulness.csv, faithfulness_by_predicted_class.csv, per_roi_faithfulness.csv, "
              "evidence_details.csv, evidence_summary_{val,test}.csv, tau.json, stability_per_roi.csv, sigma_sensitivity.csv",
              "- `figures/`: deletion_insertion_{val,test}.png, stability.png, cases/*.png, contact_sheet_evidence.jpg, "
              "contact_sheet_labels.csv", "- `progress.log`, `provenance_compute.json`, `check.json`, `roi_lists.json`", ""]
    (out / "RQ4_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"saved {out / 'RQ4_REPORT.md'}")


if __name__ == "__main__":
    main()
