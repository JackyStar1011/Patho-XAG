"""Material for fixing the RQ3 report (TV1's chapter).

1. validation column: val AUROC next to the test metrics (from docs/reports/rq3/metrics)
2. inference speed per encoder (RQ3 benchmarks/*/batch_plan.json, FP32, RTX 3090)
3. direct comparisons Virchow2 vs Phikon-v2, Virchow2 vs UNI, Phikon-v2 vs UNI
   (per seed and for the 5-seed ensembles; WSI-cluster bootstrap CI, exploratory DeLong)
4. how much of each 256 px patch every encoder actually sees after its native transform
5. a licence paragraph for the report
Writes markdown and CSV/JSON under <output>/rq3_addendum/.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd

import fcommon as C
import fstats as S

NAMES = {"resnet50": "ResNet-50", "efficientnetv2s": "EfficientNetV2-S", "swint": "Swin-T",
         "convnextv2b": "ConvNeXt-V2 Base", "uni": "UNI", "virchow2": "Virchow2", "phikonv2": "Phikon-v2"}
PAIRS = [("virchow2", "phikonv2"), ("virchow2", "uni"), ("phikonv2", "uni")]


def vn(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


def validation_table(out):
    summary = pd.read_csv(C.REPO / "docs/reports/rq3/metrics/metrics_summary.csv", header=[0, 1], index_col=0)
    summary = summary.sort_values(("val_AUROC", "mean"), ascending=False)
    cols = ["val_AUROC", "AUROC", "AUPRC", "F1", "Sensitivity", "Specificity", "Accuracy"]
    head = ["Encoder", "Val AUROC", "Test AUROC", "AUPRC", "F1", "Sensitivity", "Specificity", "Accuracy"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for enc, row in summary.iterrows():
        lines.append("| " + " | ".join([NAMES.get(enc, enc)] + [f"{vn(row[(c, 'mean')])} ± {vn(row[(c, 'std')])}" for c in cols]) + " |")
    text = "\n".join(lines)
    (out / "validation_table.md").write_text(
        "Mean ± SD over 5 seeds; rows ordered by mean validation AUROC (the selection criterion).\n\n" + text + "\n",
        encoding="utf-8")
    return text


def speed_table(rq3_root, out):
    rows = []
    for enc in NAMES:
        path = rq3_root / f"benchmarks/{enc}/batch_plan.json"
        if not path.exists():
            continue
        plan = C.load_json(path)["selected"]
        rows.append(dict(encoder=NAMES[enc], batch=plan["batch"], patches_per_second=plan["patches_per_second"],
                         ms_per_roi=25 / plan["patches_per_second"] * 1000, peak_vram_mib=plan["peak_vram_mib"]))
    if not rows:
        return "benchmarks/*/batch_plan.json not found in the RQ3 output"
    df = pd.DataFrame(rows).sort_values("ms_per_roi")
    df.to_csv(out / "speed_table.csv", index=False)
    lines = ["| Encoder | Batch | Patch/giây | ms/ROI (25 patch) | VRAM đỉnh (MiB) |", "|---|---|---|---|---|"]
    lines += [f"| {r.encoder} | {r.batch} | {vn(r.patches_per_second, 1)} | {vn(r.ms_per_roi, 1)} | {vn(r.peak_vram_mib, 0)} |"
              for r in df.itertuples()]
    text = "\n".join(lines)
    (out / "speed_table.md").write_text(
        "Encoder forward only, FP32, no AMP, RTX 3090, measured by tune.py on repeated copies of one patch; "
        "excludes image reading and TransMIL.\n\n" + text + "\n", encoding="utf-8")
    return text


def direct_comparisons(rq3_root, out):
    seeds = C.CONFIG["seeds"]
    n, seed = C.CONFIG["bootstrap_samples"], C.CONFIG["bootstrap_seed"]
    tests = {e: {s: pd.read_csv(C.run_folder(rq3_root, e, s) / "test.csv", dtype={"wsi_id": str}).set_index("roi_id")
                 for s in seeds} for e in {e for pair in PAIRS for e in pair}}
    ids = tests["virchow2"][seeds[0]].index
    result, lines = {}, ["| So sánh | ΔAUROC (gộp 5 seed) | CI95 theo WSI | Seed Δ>0 | Seed CI>0 |", "|---|---|---|---|---|"]
    for a, b in PAIRS:
        per_seed = {}
        for s in seeds:
            x, y = tests[a][s].loc[ids], tests[b][s].loc[ids]
            per_seed[str(s)] = S.paired_auroc(x.label, x.probability, y.probability, x.wsi_id, n, seed)
        ens = {e: S.sigmoid(np.mean([S.logit(tests[e][s].loc[ids, "probability"]) for s in seeds], 0)) for e in (a, b)}
        ref = tests[a][seeds[0]].loc[ids]
        ensemble = S.paired_auroc(ref.label, ens[a], ens[b], ref.wsi_id, n, seed)
        result[f"{a}_minus_{b}"] = dict(per_seed=per_seed, ensemble=ensemble)
        pos = sum(v["difference"] > 0 for v in per_seed.values())
        ci_pos = sum(v["ci95"][0] > 0 for v in per_seed.values())
        lines.append(f"| {NAMES[a]} − {NAMES[b]} | {vn(ensemble['difference'])} | "
                     f"[{vn(ensemble['ci95'][0])}; {vn(ensemble['ci95'][1])}] | {pos}/5 | {ci_pos}/5 |")
    C.save_json(out / "direct_comparisons.json", result)
    text = "\n".join(lines)
    (out / "direct_comparisons.md").write_text(
        "Paired on the same 2,185 test ROIs. Ensemble = mean logit over seeds 42-46. 2,000 WSI-cluster bootstrap "
        "samples; three comparisons, not multiplicity-adjusted; DeLong p in the JSON is exploratory.\n\n" + text + "\n",
        encoding="utf-8")
    return text


def visible_fraction(transform):
    """Fraction of a 256x256 patch side kept after resize + centre crop, parsed from the transform's repr."""
    t = transform or ""
    resize = crop = None
    if m := re.search(r"resize_size=\[(\d+)\]", t):  # torchvision ImageClassification
        resize = int(m.group(1))
    if m := re.search(r"crop_size=\[(\d+)\]", t):
        crop = int(m.group(1))
    if m := re.search(r"Resize\(size=\(?(\d+)", t):  # timm / torchvision Compose
        resize = int(m.group(1))
    if m := re.search(r"CenterCrop\(size=\(?(\d+)", t):
        crop = int(m.group(1))
    if m := re.search(r'"shortest_edge":\s*(\d+)', t):  # Hugging Face image processor
        resize = int(m.group(1))
    if re.search(r'"do_center_crop":\s*true', t) and (m := re.search(r'"crop_size":\s*\{[^}]*"height":\s*(\d+)', t)):
        crop = int(m.group(1))
    if resize is None:
        return None, None, None
    side = min(crop, resize) / resize if crop else 1.0
    return resize, crop, side


def encoder_transform(rq3_root, enc):
    """(transform repr, source) for one encoder.

    RQ3 records provenance.transform twice, from the same create() call: in features/<enc>/config.json
    (encode.py) and in benchmarks/<enc>/batch_plan.json (tune.py). Only features_virchow2.tar is restored
    for the final model, so the other encoders are read from their batch plan instead of downloading
    their feature archives."""
    for rel, source in [(f"features/{enc}/config.json", "features"), (f"benchmarks/{enc}/batch_plan.json", "benchmark")]:
        path = Path(rq3_root) / rel
        if path.exists():
            transform = C.load_json(path).get("provenance", {}).get("transform")
            if transform:
                return transform, source
    return None, None


def field_of_view(rq3_root, out):
    lines = ["| Encoder | Resize (cạnh ngắn) | Center crop | Phần cạnh patch được nhìn | Phần diện tích | Nguồn |",
             "|---|---|---|---|---|---|"]
    raw, missing = {}, []
    for enc in NAMES:
        transform, source = encoder_transform(rq3_root, enc)
        if transform is None:
            missing.append(enc)
            continue
        raw[enc] = dict(transform=transform, source=source)
        resize, crop, side = visible_fraction(transform)
        if side is None:
            lines.append(f"| {NAMES[enc]} | ? | ? | xem transform gốc | ? | {source} |")
        else:
            lines.append(f"| {NAMES[enc]} | {resize} | {crop or 'không'} | {vn(100 * side, 1)}% | {vn(100 * side ** 2, 1)}% | {source} |")
    # the two records must agree wherever both exist (always true for virchow2)
    agree = {}
    for enc in NAMES:
        a, b = (Path(rq3_root) / f"features/{enc}/config.json", Path(rq3_root) / f"benchmarks/{enc}/batch_plan.json")
        if a.exists() and b.exists():
            agree[enc] = (C.load_json(a).get("provenance", {}).get("transform")
                          == C.load_json(b).get("provenance", {}).get("transform"))
    C.save_json(out / "transforms_raw.json", dict(transforms=raw, features_vs_benchmark_agree=agree, missing=missing))
    text = "\n".join(lines)
    note = ("Parsed from provenance.transform in features/<encoder>/config.json (source 'features') or, when that "
            "archive was not restored, benchmarks/<encoder>/batch_plan.json (source 'benchmark'); both come from the "
            "same create() call in RQ3. Check transforms_raw.json by eye.")
    if agree:
        note += " features and benchmark records agree for: " + ", ".join(f"{NAMES[e]} ({'yes' if v else 'NO'})" for e, v in agree.items()) + "."
    if missing:
        note += " Missing (no record found): " + ", ".join(NAMES[e] for e in missing) + "."
    (out / "field_of_view.md").write_text(note + "\n\n" + text + "\n", encoding="utf-8")
    if missing:
        text += "\nMissing: " + ", ".join(missing)
    if agree:
        text += "\nfeatures vs benchmark transform agree: " + ", ".join(f"{e}={v}" for e, v in agree.items())
    return text


LICENCE = """Virchow2 (Paige) được phát hành theo giấy phép CC-BY-NC-ND 4.0, chỉ dùng cho nghiên cứu học thuật phi \
thương mại và phải ghi công tác giả. Điều khoản tải về yêu cầu không phân phối, công bố hay sao chép lại mô hình; \
các mô hình phái sinh, kể cả mô hình huấn luyện trên đầu ra của Virchow2 như phần TransMIL của nhóm, không được dùng \
thương mại khi chưa được Paige chấp thuận. UNI (MahmoodLab) cũng phát hành theo CC-BY-NC-ND 4.0 cho mục đích học thuật. \
Vì vậy nhóm không đưa trọng số Virchow2/UNI vào repo hay Docker image; mỗi người chạy lại phải tự xin quyền truy cập \
trên Hugging Face và dùng token của mình. Kiểm tra lại điều khoản hiện hành trên trang model card trước khi nộp.
"""


def main():
    args = C.parse_args(__doc__)
    out = args.output / "rq3_addendum"
    out.mkdir(parents=True, exist_ok=True)
    print("1. Validation column\n" + validation_table(out))
    print("\n2. Inference speed\n" + speed_table(args.rq3_output, out))
    print("\n3. Direct comparisons\n" + direct_comparisons(args.rq3_output, out))
    print("\n4. Field of view\n" + field_of_view(args.rq3_output, out))
    (out / "licence.md").write_text(LICENCE, encoding="utf-8")
    print(f"\nSaved markdown/CSV/JSON in {out}")


if __name__ == "__main__":
    main()
