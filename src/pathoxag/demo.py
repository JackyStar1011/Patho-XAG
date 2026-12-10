"""Gradio web demo for the Patho-XAG Evidence Engine (việc 31).

Live mode sends the ROI to the FastAPI backend (PATHOXAG_API_URL). Sample mode shows precomputed results from
PATHOXAG_SAMPLES_DIR (made by scripts/build_demo_samples.py), so the demo works without a GPU or the API.
Shows: label, calibrated probability, decision, hierarchical heatmap with an opacity slider, 25-patch grid,
evidence gallery with delta_p and "verified", the ROI's deletion curve, and the contract JSON to download.

Run: python -m pathoxag.demo   (port GRADIO_SERVER_PORT, default 7860)
"""
import io
import json
import os
from pathlib import Path
import tempfile

import gradio as gr
import httpx
from matplotlib.figure import Figure  # no pyplot: figures are not kept in a global registry
import numpy as np
from PIL import Image

from .engine import decode_roi

DEFAULT_API_URL = os.environ.get("PATHOXAG_API_URL", "http://127.0.0.1:8000")
DEFAULT_SAMPLES_DIR = Path(os.environ.get("PATHOXAG_SAMPLES_DIR", "demo_samples"))
ENGINE_ALPHA = 0.55  # opacity the Engine used for heatmap.png (pathoxag.evidence.overlay default)


def heatmap_at_alpha(roi_img, overlay_img, alpha):
    """Re-blend the Engine's heatmap overlay at another opacity, keeping its in-patch Grad-CAM detail.

    overlay = (1 - a) * roi + a * colour with a = ENGINE_ALPHA * sqrt(heat); since a is proportional to the
    opacity, roi + (alpha / ENGINE_ALPHA) * (overlay - roi) is the same overlay drawn at opacity alpha
    (up to 8-bit rounding)."""
    if overlay_img is None:
        return roi_img
    if roi_img is None:
        return overlay_img
    base = np.asarray(roi_img.convert("RGB"), dtype=np.float32)
    over = np.asarray(overlay_img.convert("RGB").resize(roi_img.size), dtype=np.float32)
    out = base + (float(alpha) / ENGINE_ALPHA) * (over - base)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def plot_patch_grid(contract):
    fig = Figure(figsize=(4.4, 4.4))
    ax = fig.subplots()
    scores = (contract.get("maps") or {}).get("patch_scores")
    if not scores:
        ax.text(0.5, 0.5, "No patch scores", ha="center", va="center")
        ax.axis("off")
        return fig
    arr = np.asarray(scores, dtype=np.float32).reshape(5, 5)
    top = {e["patch_index"]: e for e in contract.get("evidence", [])}
    vmax = max(float(arr.max()), 1e-6)
    im = ax.imshow(np.clip(arr, 0, None), cmap="YlOrRd", vmin=0, vmax=vmax)
    for r in range(5):
        for c in range(5):
            e = top.get(r * 5 + c)
            label = f"{e['evidence_id']}{'*' if e['verified'] else ''}\n" if e else ""
            ax.text(c, r, f"{label}{arr[r, c]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if arr[r, c] > 0.6 * vmax else "black", fontweight="bold" if e else "normal")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_title(f"Patch scores ({(contract.get('maps') or {}).get('method')}); * = verified")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_deletion_curve(contract):
    fig = Figure(figsize=(4.8, 3.6))
    ax = fig.subplots()
    faith = contract.get("faithfulness")
    if not faith or not faith.get("deletion_curve"):
        ax.text(0.5, 0.5, "No deletion curve", ha="center", va="center")
        ax.axis("off")
        return fig
    curve = faith["deletion_curve"]
    ax.plot(np.linspace(0, 1, len(curve)), curve, marker="o", linewidth=2, markersize=4,
            label=f"deletion AUC = {faith['deletion_auc']:.3f}")
    if faith.get("random_deletion_auc") is not None:
        ax.axhline(faith["random_deletion_auc"], linestyle="--", color="gray",
                   label=f"random order AUC = {faith['random_deletion_auc']:.3f}")
    ax.set_xlabel("Fraction of patches blurred (k / 25)")
    ax.set_ylabel("Calibrated P(predicted class)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(f"Deletion curve (tau = {faith['tau']:.4f})")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def format_summary(contract):
    p, q, ev = contract["prediction"], contract["quality"], contract.get("evidence", [])
    n_ver = sum(1 for item in ev if item.get("verified"))
    lines = [f"### Kết quả: **{p['label'].upper()}** — `{p['decision'].upper()}`",
             f"- **Xác suất đã hiệu chỉnh:** `{p['prob_calibrated']:.4f}` (chưa hiệu chỉnh `{p['prob_raw']:.4f}`)",
             f"- **Lý do từ chối:** `{p['abstain_reason'] or 'không'}`",
             f"- **Tỉ lệ mô ROI:** `{q['tissue_fraction']:.3f}`",
             f"- **Bằng chứng đã kiểm chứng:** `{n_ver}/{len(ev)}`",
             f"- **Thời gian xử lý:** `{contract['provenance']['seconds']:.1f} s` (`{contract['provenance']['device']}`)"]
    if contract.get("warnings"):
        lines.append("- **Cảnh báo:** " + "; ".join(contract["warnings"]))
    return "\n".join(lines)


def evidence_gallery(contract, load_asset):
    items = []
    for e in contract.get("evidence", []):
        img = load_asset(e.get("crop_uri"))
        if img is not None:
            status = "đã kiểm chứng" if e["verified"] else "chưa đạt tau"
            items.append((img, f"{e['evidence_id']} (patch {e['patch_index']}) | Δp={e['delta_p_blur']:.4f} | {status}"))
    return items


def save_temp_json(contract):
    fd, path = tempfile.mkstemp(prefix=f"{contract['case_id']}_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)
    return path


def discover_samples(samples_dir):
    """{case_id: (contract json, ROI image)} for every <case_id>.json with a <case_id>.png next to it."""
    samples_dir = Path(samples_dir)
    if not samples_dir.is_dir():
        return {}
    found = {}
    for jf in sorted(samples_dir.glob("*.json")):
        image = next((samples_dir / f"{jf.stem}{ext}" for ext in (".png", ".jpg", ".jpeg")
                      if (samples_dir / f"{jf.stem}{ext}").is_file()), None)
        if image is not None:
            found[jf.stem] = (jf, image)
    return found


def build_demo(api_url=DEFAULT_API_URL, samples_dir=DEFAULT_SAMPLES_DIR):
    samples = discover_samples(samples_dir)
    api = api_url.rstrip("/")

    def render(roi_img, contract, alpha, load_asset):
        overlay = load_asset((contract.get("maps") or {}).get("heatmap_uri"))
        return (format_summary(contract), heatmap_at_alpha(roi_img, overlay, alpha), plot_patch_grid(contract),
                plot_deletion_curve(contract), evidence_gallery(contract, load_asset), save_temp_json(contract),
                roi_img, overlay)

    def analyze_live(image, alpha):
        if image is None:
            raise gr.Error("Hãy tải lên một ảnh ROI 1280x1280.")
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        try:
            roi_img = decode_roi(buf.getvalue())
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        try:
            with httpx.Client(timeout=900.0) as client:
                resp = client.post(f"{api}/v1/analyze", files={"file": ("roi.png", buf.getvalue(), "image/png")},
                                   data={"include_heatmap": "true"})
        except httpx.HTTPError as exc:
            raise gr.Error(f"Không kết nối được API ({api}): {exc}") from exc
        if resp.status_code != 200:
            raise gr.Error(f"API báo lỗi {resp.status_code}: {resp.text}")
        contract = resp.json()

        def load_asset(uri):
            if not uri:
                return None
            with httpx.Client(timeout=30.0) as client:
                r = client.get(f"{api}/v1/assets/{uri}")
            return Image.open(io.BytesIO(r.content)).convert("RGB") if r.status_code == 200 else None

        return render(roi_img, contract, alpha, load_asset)

    def load_sample(name, alpha):
        if name not in samples:
            raise gr.Error("Không tìm thấy ca mẫu.")
        jf, image = samples[name]
        contract = json.loads(jf.read_text(encoding="utf-8"))

        def load_asset(uri):
            p = jf.parent / uri if uri else None
            return Image.open(p).convert("RGB") if p is not None and p.is_file() else None

        return render(Image.open(image).convert("RGB"), contract, alpha, load_asset)

    with gr.Blocks(title="Patho-XAG Evidence Engine") as demo:
        gr.Markdown("# Patho-XAG — Evidence Engine")
        gr.Markdown(f"API: `{api}` · Ca mẫu tính sẵn (chạy không cần GPU): `{len(samples)}`")
        state_roi, state_overlay = gr.State(None), gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(label="Ảnh ROI (1280x1280 RGB)", type="pil")
                alpha = gr.Slider(0.0, 1.0, value=ENGINE_ALPHA, step=0.05, label="Độ trong suốt heatmap")
                run_btn = gr.Button("Phân tích ROI (qua API)", variant="primary")
                if samples:
                    sample_dd = gr.Dropdown(choices=list(samples), value=next(iter(samples)), label="Ca mẫu tính sẵn")
                    sample_btn = gr.Button("Xem ca mẫu")
                summary = gr.Markdown()
                json_file = gr.File(label="Evidence Contract (.json)")
            with gr.Column(scale=2):
                with gr.Row():
                    heatmap = gr.Image(label="Heatmap phân cấp trên ROI", type="pil")
                    grid_plot = gr.Plot(label="Lưới 25 patch")
                with gr.Row():
                    gallery = gr.Gallery(label="Bằng chứng (top-k patch)", columns=5, height=220)
                    deletion = gr.Plot(label="Đường deletion")
        outputs = [summary, heatmap, grid_plot, deletion, gallery, json_file, state_roi, state_overlay]
        run_btn.click(analyze_live, inputs=[input_img, alpha], outputs=outputs)
        alpha.change(heatmap_at_alpha, inputs=[state_roi, state_overlay, alpha], outputs=[heatmap])
        if samples:
            sample_btn.click(load_sample, inputs=[sample_dd, alpha], outputs=outputs)
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="0.0.0.0", server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
                        show_api=False)
