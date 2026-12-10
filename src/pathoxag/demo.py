"""Gradio web demo for the Patho-XAG Evidence Engine (việc 31).

Live mode sends the ROI to the FastAPI backend (PATHOXAG_API_URL). Sample mode shows precomputed results from
PATHOXAG_SAMPLES_DIR (made by scripts/build_demo_samples.py), so the demo works without a GPU or the API.
Shows: label, calibrated probability, decision, hierarchical heatmap with an opacity slider, 25-patch grid,
evidence gallery with delta_p and "verified", the ROI's deletion curve, current image name, 10-item clickable
history taskbar, and the contract JSON to download — all in a single-screen layout.

Run: python -m pathoxag.demo   (port GRADIO_SERVER_PORT, default 7860)
"""
from datetime import datetime
import html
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
MAX_HISTORY = 10

_ABSTAIN_REASONS_VI = {
    "insufficient_tissue": "Vùng mô trong ảnh quá ít (phần lớn là nền trắng)",
    "uncertain": "Ảnh nằm ở vùng ranh giới, hệ thống chưa đủ chắc chắn để tự kết luận",
}

_WARNING_LABELS_VI = {
    "no_verified_evidence": "Chưa có vùng bằng chứng nào đạt ngưỡng kiểm chứng mạnh; nên đối chiếu thêm bằng mắt.",
}

_GALAXY_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.sky,
    secondary_hue=gr.themes.colors.indigo,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_md,
    spacing_size=gr.themes.sizes.spacing_sm,
    font=(gr.themes.GoogleFont("Be Vietnam Pro"), "Segoe UI", "system-ui", "sans-serif"),
).set(
    body_background_fill="linear-gradient(145deg, #f0f8ff 0%, #e1f0fe 45%, #e7ecff 78%, #f1ecff 100%)",
    body_background_fill_dark="linear-gradient(145deg, #f0f8ff 0%, #e1f0fe 45%, #e7ecff 78%, #f1ecff 100%)",
    body_text_color="#0f172a",
    body_text_color_dark="#0f172a",
    body_text_color_subdued="#475569",
    body_text_color_subdued_dark="#475569",
    background_fill_primary="#f8fbff",
    background_fill_primary_dark="#f8fbff",
    background_fill_secondary="#eef6ff",
    background_fill_secondary_dark="#eef6ff",
    block_background_fill="rgba(255, 255, 255, 0.90)",
    block_background_fill_dark="rgba(255, 255, 255, 0.90)",
    block_border_color="rgba(125, 211, 252, 0.45)",
    block_border_color_dark="rgba(125, 211, 252, 0.45)",
    block_border_width="1px",
    block_label_background_fill="#e0f2fe",
    block_label_background_fill_dark="#e0f2fe",
    block_label_text_color="#0c4a6e",
    block_label_text_color_dark="#0c4a6e",
    block_title_text_color="#0c4a6e",
    block_title_text_color_dark="#0c4a6e",
    block_info_text_color="#475569",
    block_info_text_color_dark="#475569",
    input_background_fill="#ffffff",
    input_background_fill_dark="#ffffff",
    input_background_fill_hover="#f0f9ff",
    input_background_fill_hover_dark="#f0f9ff",
    button_primary_background_fill="linear-gradient(135deg, #0ea5e9 0%, #2563eb 55%, #4f46e5 100%)",
    button_primary_background_fill_dark="linear-gradient(135deg, #0ea5e9 0%, #2563eb 55%, #4f46e5 100%)",
    button_primary_background_fill_hover="linear-gradient(135deg, #0284c7 0%, #1d4ed8 55%, #4338ca 100%)",
    button_primary_background_fill_hover_dark="linear-gradient(135deg, #0284c7 0%, #1d4ed8 55%, #4338ca 100%)",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    button_secondary_background_fill="linear-gradient(135deg, #e0f2fe 0%, #e0e7ff 100%)",
    button_secondary_background_fill_dark="linear-gradient(135deg, #e0f2fe 0%, #e0e7ff 100%)",
    button_secondary_background_fill_hover="linear-gradient(135deg, #bae6fd 0%, #c7d2fe 100%)",
    button_secondary_background_fill_hover_dark="linear-gradient(135deg, #bae6fd 0%, #c7d2fe 100%)",
    button_secondary_text_color="#0c4a6e",
    button_secondary_text_color_dark="#0c4a6e",
    table_even_background_fill="#f8fbff",
    table_even_background_fill_dark="#f8fbff",
    table_odd_background_fill="#eef6ff",
    table_odd_background_fill_dark="#eef6ff",
    table_text_color="#0f172a",
    table_text_color_dark="#0f172a",
    slider_color="#0284c7",
)

_GALAXY_CSS = """
html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
}

.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    min-height: 100dvh !important;
    margin: 0 !important;
    padding: 8px 12px !important;
    box-sizing: border-box !important;
    background:
        radial-gradient(circle at 10% 8%, rgba(125, 211, 252, 0.34), transparent 32%),
        radial-gradient(circle at 90% 10%, rgba(165, 180, 252, 0.30), transparent 34%),
        radial-gradient(circle at 50% 95%, rgba(103, 232, 249, 0.22), transparent 38%),
        radial-gradient(rgba(99, 102, 241, 0.14) 1px, transparent 1px),
        linear-gradient(145deg, #f2f9ff 0%, #e2f1ff 42%, #e6ecff 74%, #efeafe 100%) !important;
    background-size: auto, auto, auto, 26px 26px, auto !important;
}

footer {
    display: none !important;
}

@media (min-width: 1024px) {
    html, body {
        overflow: hidden !important;
    }

    gradio-app,
    .gradio-container,
    .gradio-container > .main,
    .gradio-container > .main > .wrap,
    .gradio-container > .main > .wrap > .contain {
        height: 100dvh !important;
        max-height: 100dvh !important;
        display: flex !important;
        flex-direction: column !important;
        overflow: hidden !important;
    }

    .gradio-container > .main > .wrap > .contain > .gap {
        flex: 1 1 0 !important;
        min-height: 0 !important;
        display: flex !important;
        flex-direction: column !important;
        gap: 8px !important;
    }

    .workspace-row {
        flex: 1 1 0 !important;
        min-height: 0 !important;
        height: 100% !important;
        overflow: hidden !important;
    }

    .history-sidebar,
    .control-col,
    .visual-col {
        height: 100% !important;
        min-height: 0 !important;
        display: flex !important;
        flex-direction: column !important;
    }

    .history-sidebar,
    .control-col {
        overflow-y: auto !important;
        overflow-x: hidden !important;
    }

    .visual-col {
        overflow: hidden !important;
    }
}

.patho-topbar {
    flex: 0 0 auto;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    background: linear-gradient(125deg, rgba(224, 242, 254, 0.95) 0%, rgba(224, 231, 255, 0.93) 56%, rgba(237, 233, 254, 0.93) 100%);
    border: 1px solid rgba(56, 189, 248, 0.42);
    border-radius: 12px;
    padding: 7px 14px;
    box-shadow: 0 6px 20px rgba(30, 64, 175, 0.07), inset 0 1px 0 rgba(255, 255, 255, 0.85);
}

.topbar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
}

.topbar-badge {
    padding: 3px 10px;
    border-radius: 999px;
    background: linear-gradient(135deg, #0ea5e9 0%, #4f46e5 100%);
    color: #ffffff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.02em;
}

.topbar-title {
    font-size: clamp(14px, 1.15vw, 17px);
    font-weight: 700;
    background: linear-gradient(120deg, #0c4a6e 0%, #1d4ed8 58%, #4f46e5 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.topbar-steps {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: #1e3a8a;
}

.mini-step {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: rgba(255, 255, 255, 0.84);
    border: 1px solid rgba(125, 211, 252, 0.55);
    border-radius: 999px;
    padding: 2px 9px;
    font-weight: 600;
    color: #0c4a6e;
}

.mini-step span {
    width: 16px;
    height: 16px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 10px;
    font-weight: 700;
    color: #ffffff;
    background: linear-gradient(135deg, #0ea5e9, #4f46e5);
}

.workspace-row {
    gap: 10px !important;
    align-items: stretch !important;
}

.galaxy-panel {
    background: rgba(255, 255, 255, 0.84) !important;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(125, 211, 252, 0.45) !important;
    border-radius: 14px !important;
    padding: 9px !important;
    box-shadow: 0 8px 24px rgba(30, 64, 175, 0.06) !important;
    gap: 6px !important;
}

.history-sidebar {
    flex: 0 0 clamp(210px, 15.5vw, 275px) !important;
    max-width: 280px !important;
    min-width: 205px !important;
    background: linear-gradient(180deg, rgba(224, 242, 254, 0.88) 0%, rgba(238, 242, 255, 0.88) 100%) !important;
    border: 1px solid rgba(56, 189, 248, 0.45) !important;
    border-radius: 14px !important;
    padding: 9px !important;
    box-shadow: 0 8px 24px rgba(30, 64, 175, 0.07) !important;
    gap: 5px !important;
}

.control-col {
    flex: 0 0 clamp(295px, 24.5vw, 400px) !important;
    min-width: 285px !important;
}

.visual-col {
    flex: 1 1 0 !important;
    min-width: 0 !important;
}

.upload-box {
    flex: 1 1 130px !important;
    min-height: 115px !important;
}

.upload-box .image-container,
.upload-box .image-frame,
.upload-box img {
    max-height: 100% !important;
    object-fit: contain !important;
}

.sample-row {
    align-items: end !important;
    gap: 6px !important;
}

.vis-row-top {
    flex: 1.25 1 0 !important;
    min-height: 0 !important;
    gap: 8px !important;
    align-items: stretch !important;
}

.vis-row-bottom {
    flex: 1 1 0 !important;
    min-height: 0 !important;
    gap: 8px !important;
    align-items: stretch !important;
}

.vis-card {
    flex: 1 1 0 !important;
    min-width: 0 !important;
    min-height: 0 !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    overflow: hidden !important;
}

.vis-card .image-container,
.vis-card .image-frame {
    flex: 1 1 0 !important;
    min-height: 0 !important;
    height: 100% !important;
}

.vis-card img {
    max-height: 100% !important;
    max-width: 100% !important;
    object-fit: contain !important;
}

.plot-card > div:last-child,
.plot-card .wrap,
.plot-card .plot-container {
    flex: 1 1 0 !important;
    min-height: 0 !important;
    height: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    padding-top: 22px !important;
    box-sizing: border-box !important;
}

.plot-card img {
    width: auto !important;
    height: 100% !important;
    max-width: 100% !important;
    max-height: 100% !important;
    object-fit: contain !important;
}

.gallery-card .grid-wrap {
    flex: 1 1 0 !important;
    min-height: 0 !important;
    height: 100% !important;
    overflow: hidden !important;
    padding-top: 22px !important;
}

.gallery-card .grid-container {
    display: grid !important;
    grid-template-columns: repeat(5, minmax(0, 1fr)) !important;
    gap: 6px !important;
    height: 100% !important;
    overflow: hidden !important;
}

.gallery-card .thumbnail-item {
    min-width: 0 !important;
    width: 100% !important;
    height: 100% !important;
}

.compact-file {
    flex: 0 0 auto !important;
}

.compact-file table,
.compact-file thead,
.compact-file tbody,
.compact-file tr,
.compact-file td {
    background: #f0f9ff !important;
    color: #0c4a6e !important;
    border-color: rgba(125, 211, 252, 0.5) !important;
}

.compact-file a {
    color: #1d4ed8 !important;
    font-weight: 600 !important;
}

.history-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 6px;
    border-bottom: 1px dashed rgba(56, 189, 248, 0.50);
    font-size: 13.5px;
    font-weight: 700;
    color: #0c4a6e;
}

.history-count {
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(14, 165, 233, 0.16);
    color: #0369a1;
}

.history-empty {
    font-size: 12px;
    color: #475569;
    line-height: 1.45;
    padding: 10px 8px;
    background: rgba(255, 255, 255, 0.68);
    border: 1px dashed rgba(125, 211, 252, 0.6);
    border-radius: 10px;
}

.hist-item button {
    width: 100% !important;
    text-align: left !important;
    justify-content: flex-start !important;
    white-space: pre-line !important;
    line-height: 1.32 !important;
    font-size: 11.5px !important;
    font-weight: 600 !important;
    padding: 6px 9px !important;
    min-height: 44px !important;
    border-radius: 10px !important;
    border: 1px solid rgba(125, 211, 252, 0.55) !important;
    background: rgba(255, 255, 255, 0.88) !important;
    color: #0f172a !important;
    transition: all 0.14s ease !important;
}

.hist-item button:hover {
    border-color: #38bdf8 !important;
    background: #f0f9ff !important;
    transform: translateX(2px);
}

.hist-item.hist-active button {
    background: linear-gradient(135deg, #0ea5e9 0%, #3b82f6 60%, #4f46e5 100%) !important;
    color: #ffffff !important;
    border-color: transparent !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28) !important;
}

.current-file-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 6px 10px;
    border-radius: 10px;
    background: linear-gradient(135deg, rgba(224, 242, 254, 0.92), rgba(224, 231, 255, 0.88));
    border: 1px solid rgba(56, 189, 248, 0.45);
    font-size: 12px;
    color: #0c4a6e;
}

.current-file-name {
    font-weight: 700;
    color: #1e3a8a;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.current-file-time {
    flex-shrink: 0;
    font-size: 11px;
    color: #475569;
    background: rgba(255, 255, 255, 0.78);
    padding: 2px 7px;
    border-radius: 999px;
}

.btn-primary-galaxy button {
    font-weight: 700 !important;
    font-size: 13.5px !important;
    min-height: 36px !important;
    border-radius: 10px !important;
    box-shadow: 0 5px 14px rgba(37, 99, 235, 0.24) !important;
}

.btn-sample-galaxy button {
    font-weight: 600 !important;
    font-size: 12.5px !important;
    min-height: 38px !important;
    border-radius: 10px !important;
    border: 1px solid rgba(56, 189, 248, 0.5) !important;
}

.result-card {
    background: linear-gradient(160deg, rgba(240, 249, 255, 0.96) 0%, rgba(238, 242, 255, 0.94) 100%);
    border: 1px solid rgba(56, 189, 248, 0.42);
    border-radius: 11px;
    padding: 9px 10px;
    color: #0f172a;
}

.result-empty {
    background: rgba(240, 249, 255, 0.72);
    border: 1px dashed rgba(56, 189, 248, 0.55);
    border-radius: 11px;
    padding: 10px 11px;
    color: #334155;
    font-size: 12px;
    line-height: 1.45;
}

.result-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 6px;
}

.result-label {
    font-size: 13.5px;
    font-weight: 700;
    color: #0c4a6e;
}

.status-pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
}

.pill-adenoma {
    background: rgba(244, 63, 94, 0.13);
    color: #be123c;
    border: 1px solid rgba(244, 63, 94, 0.30);
}

.pill-normal {
    background: rgba(16, 185, 129, 0.14);
    color: #047857;
    border: 1px solid rgba(16, 185, 129, 0.32);
}

.pill-abstain {
    background: rgba(245, 158, 11, 0.16);
    color: #b45309;
    border: 1px solid rgba(245, 158, 11, 0.35);
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 5px;
}

.metric-box {
    background: rgba(255, 255, 255, 0.88);
    border: 1px solid rgba(186, 230, 253, 0.75);
    border-radius: 8px;
    padding: 4px 8px;
}

.metric-k {
    font-size: 10.5px;
    color: #64748b;
}

.metric-v {
    font-size: 12.5px;
    font-weight: 700;
    color: #0f172a;
}

.note-box {
    margin-top: 6px;
    padding: 5px 8px;
    border-radius: 8px;
    background: rgba(224, 242, 254, 0.74);
    border-left: 3px solid #0ea5e9;
    font-size: 11px;
    color: #1e293b;
    line-height: 1.35;
}

.compact-slider {
    flex: 0 0 auto !important;
    padding: 5px 10px !important;
}

@media (max-width: 1023px) {
    .history-sidebar,
    .control-col,
    .visual-col {
        flex: 1 1 100% !important;
        max-width: 100% !important;
    }

    .vis-card {
        height: auto !important;
    }

    .gallery-card .grid-container {
        grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    }
}
"""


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
    fig = Figure(figsize=(4.0, 2.95), facecolor="#f5f9ff")
    ax = fig.subplots()
    ax.set_facecolor("#ffffff")
    scores = (contract.get("maps") or {}).get("patch_scores")
    if not scores:
        ax.text(0.5, 0.5, "Chưa có dữ liệu điểm từng ô", ha="center", va="center", color="#475569", fontsize=9.5)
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
            ax.text(c, r, f"{label}{arr[r, c]:.3f}", ha="center", va="center", fontsize=7.2,
                    color="white" if arr[r, c] > 0.6 * vmax else "#0f172a", fontweight="bold" if e else "normal")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.tick_params(colors="#334155", labelsize=8)
    ax.set_title("Mức độ chú ý 25 ô (* = đã kiểm chứng)", fontsize=9, fontweight="bold", color="#0c4a6e", pad=5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5, colors="#334155")
    fig.tight_layout(pad=0.6)
    return fig


def plot_deletion_curve(contract):
    fig = Figure(figsize=(4.2, 2.35), facecolor="#f5f9ff")
    ax = fig.subplots()
    ax.set_facecolor("#ffffff")
    faith = contract.get("faithfulness")
    if not faith or not faith.get("deletion_curve"):
        ax.text(0.5, 0.5, "Không có biểu đồ kiểm chứng cho ảnh này", ha="center", va="center",
                color="#475569", fontsize=9)
        ax.axis("off")
        return fig
    curve = faith["deletion_curve"]
    xs = np.linspace(0, 1, len(curve))
    ax.plot(xs, curve, marker="o", color="#2563eb", markerfacecolor="#0ea5e9", markeredgecolor="#1e3a8a",
            linewidth=2.0, markersize=3.8, label=f"Vùng chọn (AUC={faith['deletion_auc']:.3f})")
    ax.fill_between(xs, curve, 0, color="#bae6fd", alpha=0.35)
    if faith.get("random_deletion_auc") is not None:
        ax.axhline(faith["random_deletion_auc"], linestyle="--", color="#6366f1", linewidth=1.3,
                   label=f"Ngẫu nhiên (AUC={faith['random_deletion_auc']:.3f})")
    ax.set_xlabel("Tỉ lệ vùng quan trọng đã che thử", fontsize=8, color="#334155")
    ax.set_ylabel("Độ tin cậy", fontsize=8, color="#334155")
    ax.set_ylim(-0.02, 1.05)
    ax.tick_params(colors="#334155", labelsize=7.5)
    ax.set_title(f"Kiểm chứng vùng chọn (tau = {faith['tau']:.4f})",
                 fontsize=8.8, fontweight="bold", color="#0c4a6e", pad=4)
    ax.legend(loc="best", fontsize=7.2, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")
    ax.grid(color="#cbd5e1", alpha=0.45, linestyle=":")
    fig.tight_layout(pad=0.55)
    return fig


def _translate_reason(reason):
    if not reason:
        return "Không có (ảnh đạt điều kiện phân tích)"
    return _ABSTAIN_REASONS_VI.get(reason, html.escape(str(reason)))


def _translate_warnings(warnings):
    out = []
    for w in warnings or []:
        text = str(w)
        if text.startswith("no_verified_evidence"):
            out.append(_WARNING_LABELS_VI["no_verified_evidence"])
        else:
            out.append(_WARNING_LABELS_VI.get(text, html.escape(text)))
    return out


def format_summary(contract):
    p, q, ev = contract["prediction"], contract["quality"], contract.get("evidence", [])
    n_ver = sum(1 for item in ev if item.get("verified"))
    raw_label = str(p["label"]).lower()
    upper_label = raw_label.upper()
    decision = str(p["decision"]).lower()

    if raw_label == "adenoma":
        heading = f"Nghi ngờ bất thường ({upper_label})"
    elif raw_label == "normal":
        heading = f"Mô bình thường ({upper_label})"
    else:
        heading = f"Kết quả: {upper_label}"

    if decision == "accept":
        pill_cls = "pill-adenoma" if raw_label == "adenoma" else "pill-normal"
        pill_text = "Đủ tin cậy"
    else:
        pill_cls = "pill-abstain"
        pill_text = "Cần bác sĩ xem lại"

    reason_text = _translate_reason(p.get("abstain_reason"))
    warnings_list = _translate_warnings(contract.get("warnings"))

    notes = []
    if decision != "accept" or p.get("abstain_reason"):
        notes.append(f"<strong>Lý do cần xem lại:</strong> {reason_text}")
    if warnings_list:
        notes.append("<strong>Lưu ý:</strong> " + "; ".join(warnings_list))
    note_html = f"<div class='note-box'>{'<br>'.join(notes)}</div>" if notes else ""

    return (
        "<div class='result-card'>"
        "<div class='result-top'>"
        f"<div class='result-label'>{html.escape(heading)}</div>"
        f"<span class='status-pill {pill_cls}'>{pill_text}</span>"
        "</div>"
        "<div class='metric-grid'>"
        "<div class='metric-box'><div class='metric-k'>Khả năng là Adenoma</div>"
        f"<div class='metric-v'>{p['prob_calibrated'] * 100:.1f}% "
        f"<span style='font-size:10.5px;font-weight:500;color:#64748b;'>({p['prob_calibrated']:.3f})</span></div></div>"
        "<div class='metric-box'><div class='metric-k'>Tỉ lệ mô trong ảnh</div>"
        f"<div class='metric-v'>{q['tissue_fraction'] * 100:.1f}%</div></div>"
        "<div class='metric-box'><div class='metric-k'>Bằng chứng đạt chuẩn</div>"
        f"<div class='metric-v'>{n_ver} / {len(ev)} vùng</div></div>"
        "<div class='metric-box'><div class='metric-k'>Thời gian xử lý</div>"
        f"<div class='metric-v'>{contract['provenance']['seconds']:.1f} giây</div></div>"
        "</div>"
        f"{note_html}"
        "</div>"
    )


def _topbar_html(n_samples):
    step1 = "Chọn ảnh hoặc ảnh mẫu" if n_samples else "Tải ảnh cần kiểm tra"
    return (
        "<div class='patho-topbar'>"
        "<div class='topbar-brand'>"
        "<span class='topbar-badge'>✦ Patho-XAG</span>"
        "<span class='topbar-title'>Hỗ trợ Phân tích &amp; Giải thích Ảnh Mô bệnh học</span>"
        "</div>"
        "<div class='topbar-steps'>"
        f"<span class='mini-step'><span>1</span>{step1}</span>"
        "<span class='mini-step'><span>2</span>Bấm phân tích</span>"
        "<span class='mini-step'><span>3</span>Xem kết quả &amp; lịch sử</span>"
        "</div>"
        "</div>"
    )


def _empty_summary_html(has_samples=True):
    sample_hint = " hoặc bấm <strong>Xem kết quả mẫu</strong>" if has_samples else ""
    return (
        "<div class='result-empty'>"
        "<strong>Chưa có kết quả.</strong> Chọn ảnh phía trên rồi bấm <strong>Bắt đầu phân tích</strong>"
        f"{sample_hint} để xem kết luận ngay tại đây."
        "</div>"
    )


def format_current_image_html(image_name=None, timestamp=None, status_prefix="Ảnh đang kiểm tra"):
    if not image_name:
        return (
            "<div class='current-file-bar'>"
            "<span>Ảnh đang kiểm tra: <span class='current-file-name'>Chưa chọn ảnh</span></span>"
            "</div>"
        )
    safe_name = html.escape(str(image_name))
    time_badge = f"<span class='current-file-time'>{html.escape(str(timestamp))}</span>" if timestamp else ""
    return (
        "<div class='current-file-bar'>"
        f"<span style='min-width:0;display:flex;gap:5px;align-items:center;'>"
        f"<span style='flex-shrink:0;'>{html.escape(status_prefix)}:</span>"
        f"<span class='current-file-name' title='{safe_name}'>{safe_name}</span></span>"
        f"{time_badge}"
        "</div>"
    )


def format_history_header_html(count):
    return (
        "<div class='history-header'>"
        "<span>Lịch sử kiểm tra</span>"
        f"<span class='history-count'>{count}/{MAX_HISTORY}</span>"
        "</div>"
    )


def format_history_button(entry, active=False):
    name = str(entry.get("image_name") or "anh_kiem_tra.png")
    short_name = name if len(name) <= 24 else f"{name[:14]}...{name[-7:]}"
    ts = entry.get("timestamp", "")
    decision = str(entry.get("decision", "")).lower()
    label = str(entry.get("label", "")).upper()
    tag = "Cần xem lại" if decision != "accept" else ("Bất thường" if label == "ADENOMA" else "Bình thường")
    prefix = "● " if active else ""
    return f"{prefix}{short_name}\n{ts} · {tag}"


def push_history(history, entry, max_items=MAX_HISTORY):
    """Prepend a new history record and keep at most max_items (dropping the oldest)."""
    items = list(history or [])
    items.insert(0, entry)
    return items[:max_items]


def extract_image_and_name(image_input):
    """Accept a file path (from gr.Image type='filepath') or a PIL Image; return (PIL.Image, filename)."""
    if image_input is None:
        return None, None
    if isinstance(image_input, (str, Path)):
        p = Path(image_input)
        return Image.open(p).convert("RGB"), p.name
    if isinstance(image_input, Image.Image):
        fname = getattr(image_input, "filename", None)
        return image_input.convert("RGB"), (Path(fname).name if fname else "anh_tai_len.png")
    raise ValueError("Định dạng ảnh đầu vào không hợp lệ.")


def evidence_gallery(contract, load_asset):
    items = []
    for e in contract.get("evidence", []):
        img = load_asset(e.get("crop_uri"))
        if img is not None:
            status = "Đã kiểm chứng" if e["verified"] else "Chưa đạt ngưỡng"
            items.append((img, f"Vùng {e['evidence_id']} (ô {e['patch_index']}) · Δp={e['delta_p_blur']:.3f} · {status}"))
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

    def history_ui_updates(history, active_idx=0):
        header = format_history_header_html(len(history))
        empty_vis = gr.update(visible=(len(history) == 0))
        btn_updates = []
        for i in range(MAX_HISTORY):
            if i < len(history):
                is_active = (i == active_idx)
                btn_updates.append(
                    gr.update(
                        value=format_history_button(history[i], active=is_active),
                        visible=True,
                        elem_classes=["hist-item", "hist-active"] if is_active else ["hist-item"],
                    )
                )
            else:
                btn_updates.append(gr.update(value="", visible=False, elem_classes=["hist-item"]))
        return [header, empty_vis, *btn_updates]

    def render_entry(entry, alpha, history, active_idx=0):
        json_path = entry.get("json_path")
        if not json_path or not Path(json_path).is_file():
            json_path = save_temp_json(entry["contract"])
            entry["json_path"] = json_path
        preview_src = entry.get("image_path")
        if not preview_src or not Path(preview_src).is_file():
            preview_src = entry["roi_img"]
        return (
            preview_src,
            format_current_image_html(entry["image_name"], entry["timestamp"]),
            format_summary(entry["contract"]),
            heatmap_at_alpha(entry["roi_img"], entry["overlay_img"], alpha),
            plot_patch_grid(entry["contract"]),
            plot_deletion_curve(entry["contract"]),
            entry["gallery_items"],
            json_path,
            entry["roi_img"],
            entry["overlay_img"],
            history,
            *history_ui_updates(history, active_idx=active_idx),
        )

    def build_and_store(roi_img, contract, alpha, load_asset, image_name, history, image_path=None):
        overlay = load_asset((contract.get("maps") or {}).get("heatmap_uri"))
        gallery_items = evidence_gallery(contract, load_asset)
        json_path = save_temp_json(contract)
        now_str = datetime.now().strftime("%d/%m/%Y %H:%M")
        entry = {
            "image_name": image_name,
            "image_path": str(image_path) if image_path else None,
            "timestamp": now_str,
            "label": str(contract["prediction"]["label"]).upper(),
            "decision": str(contract["prediction"]["decision"]).lower(),
            "contract": contract,
            "roi_img": roi_img,
            "overlay_img": overlay,
            "gallery_items": gallery_items,
            "json_path": json_path,
        }
        new_history = push_history(history, entry, max_items=MAX_HISTORY)
        return render_entry(entry, alpha, new_history, active_idx=0)

    def on_image_selected(image_input):
        if not image_input:
            return format_current_image_html(None)
        if isinstance(image_input, (str, Path)):
            name = Path(image_input).name
        else:
            name = getattr(image_input, "filename", None) or "anh_tai_len.png"
        return format_current_image_html(name, status_prefix="Ảnh đã chọn")

    def on_sample_selected(name):
        if name not in samples:
            return gr.update(), format_current_image_html(None)
        _jf, image = samples[name]
        return str(image), format_current_image_html(image.name, status_prefix="Ảnh mẫu đã chọn")

    def analyze_live(image_input, alpha, history):
        if image_input is None:
            raise gr.Error("Bạn chưa chọn ảnh. Hãy tải lên một ảnh kích thước 1280×1280 trước khi phân tích.")
        pil_img, image_name = extract_image_and_name(image_input)
        buf = io.BytesIO()
        pil_img.convert("RGB").save(buf, format="PNG")
        try:
            roi_img = decode_roi(buf.getvalue())
        except ValueError as exc:
            raise gr.Error(f"Ảnh chưa đúng định dạng yêu cầu (1280×1280 RGB): {exc}") from exc
        try:
            with httpx.Client(timeout=900.0) as client:
                resp = client.post(
                    f"{api}/v1/analyze",
                    files={"file": (image_name, buf.getvalue(), "image/png")},
                    data={"include_heatmap": "true"},
                )
        except httpx.HTTPError as exc:
            raise gr.Error(
                f"Hiện chưa kết nối được với máy chủ phân tích ({api}). "
                f"Bạn có thể dùng thử ảnh mẫu có sẵn hoặc kiểm tra lại dịch vụ nền."
            ) from exc
        if resp.status_code != 200:
            raise gr.Error(f"Máy chủ phân tích báo lỗi ({resp.status_code}): {resp.text}")
        contract = resp.json()

        def load_asset(uri):
            if not uri:
                return None
            with httpx.Client(timeout=30.0) as client:
                r = client.get(f"{api}/v1/assets/{uri}")
            return Image.open(io.BytesIO(r.content)).convert("RGB") if r.status_code == 200 else None

        src_path = str(image_input) if isinstance(image_input, (str, Path)) else None
        return build_and_store(roi_img, contract, alpha, load_asset, image_name, history, image_path=src_path)

    def load_sample(name, alpha, history):
        if name not in samples:
            raise gr.Error("Không tìm thấy ảnh mẫu đã chọn.")
        jf, image = samples[name]
        contract = json.loads(jf.read_text(encoding="utf-8"))

        def load_asset(uri):
            p = jf.parent / uri if uri else None
            return Image.open(p).convert("RGB") if p is not None and p.is_file() else None

        return build_and_store(
            Image.open(image).convert("RGB"),
            contract,
            alpha,
            load_asset,
            image.name,
            history,
            image_path=image,
        )

    def make_history_handler(idx):
        def _select(alpha, history):
            if not history or idx >= len(history):
                raise gr.Error("Mục lịch sử này không còn tồn tại.")
            return render_entry(history[idx], alpha, history, active_idx=idx)

        return _select

    with gr.Blocks(
        title="Patho-XAG — Phân tích Ảnh Mô bệnh học",
        theme=_GALAXY_THEME,
        css=_GALAXY_CSS,
        fill_width=True,
        fill_height=True,
    ) as demo:
        gr.HTML(_topbar_html(len(samples)))
        state_roi = gr.State(None)
        state_overlay = gr.State(None)
        state_history = gr.State([])

        with gr.Row(equal_height=False, elem_classes=["workspace-row"]):
            # Left Taskbar: History (up to 10 cached runs)
            with gr.Column(scale=0, min_width=205, elem_classes=["history-sidebar"]):
                hist_header = gr.HTML(format_history_header_html(0))
                hist_empty = gr.HTML(
                    "<div class='history-empty'>Chưa có lịch sử kiểm tra.<br>"
                    "Mỗi ảnh bạn chạy sẽ tự lưu tại đây (tối đa 10 ca). Nhấn vào để xem lại ngay mà không cần chạy lại.</div>"
                )
                hist_btns = [
                    gr.Button("", visible=False, size="sm", elem_classes=["hist-item"])
                    for _ in range(MAX_HISTORY)
                ]

            # Middle Column: Upload + Actions + Current Image Name + Summary + JSON
            with gr.Column(scale=2, min_width=285, elem_classes=["galaxy-panel", "control-col"]):
                current_img_banner = gr.HTML(format_current_image_html(None))
                input_img = gr.Image(
                    label="Tải ảnh mô bệnh học (1280 × 1280)",
                    type="filepath",
                    sources=["upload"],
                    elem_classes=["upload-box"],
                )
                run_btn = gr.Button("Bắt đầu phân tích", variant="primary", elem_classes=["btn-primary-galaxy"])
                if samples:
                    with gr.Row(elem_classes=["sample-row"]):
                        sample_dd = gr.Dropdown(
                            choices=list(samples),
                            value=next(iter(samples)),
                            label="Ảnh mẫu có sẵn",
                            scale=2,
                        )
                        sample_btn = gr.Button(
                            "Xem kết quả mẫu",
                            variant="secondary",
                            scale=1,
                            elem_classes=["btn-sample-galaxy"],
                        )
                summary = gr.HTML(_empty_summary_html(bool(samples)))
                json_file = gr.File(
                    label="Tải hồ sơ kết quả chi tiết (.json)",
                    height=54,
                    elem_classes=["compact-file"],
                )

            # Right Column: Visual Results (2x2 adaptive full-height grid)
            with gr.Column(scale=4, min_width=460, elem_classes=["galaxy-panel", "visual-col"]):
                alpha = gr.Slider(
                    0.0,
                    1.0,
                    value=ENGINE_ALPHA,
                    step=0.05,
                    label="Độ đậm lớp màu vùng nghi ngờ (kéo trái: rõ ảnh gốc · kéo phải: tô đậm vùng nghi ngờ)",
                    elem_classes=["compact-slider"],
                )
                with gr.Row(elem_classes=["vis-row-top"]):
                    heatmap = gr.Image(
                        label="Ảnh gốc kèm lớp phủ vùng nghi ngờ",
                        type="pil",
                        elem_classes=["vis-card"],
                    )
                    grid_plot = gr.Plot(
                        label="Bản đồ mức độ chú ý 25 ô (5×5)",
                        elem_classes=["vis-card", "plot-card"],
                    )
                with gr.Row(elem_classes=["vis-row-bottom"]):
                    gallery = gr.Gallery(
                        label="Các vùng ảnh làm căn cứ chính (tối đa 5 vùng)",
                        columns=5,
                        rows=1,
                        object_fit="contain",
                        elem_classes=["vis-card", "gallery-card"],
                    )
                    deletion = gr.Plot(
                        label="Biểu đồ kiểm chứng độ tin cậy vùng chọn",
                        elem_classes=["vis-card", "plot-card"],
                    )

        outputs = [
            input_img,
            current_img_banner,
            summary,
            heatmap,
            grid_plot,
            deletion,
            gallery,
            json_file,
            state_roi,
            state_overlay,
            state_history,
            hist_header,
            hist_empty,
            *hist_btns,
        ]

        input_img.upload(on_image_selected, inputs=[input_img], outputs=[current_img_banner])
        input_img.clear(lambda: format_current_image_html(None), inputs=[], outputs=[current_img_banner])
        run_btn.click(analyze_live, inputs=[input_img, alpha, state_history], outputs=outputs)
        alpha.change(heatmap_at_alpha, inputs=[state_roi, state_overlay, alpha], outputs=[heatmap])
        if samples:
            sample_dd.select(on_sample_selected, inputs=[sample_dd], outputs=[input_img, current_img_banner])
            sample_btn.click(load_sample, inputs=[sample_dd, alpha, state_history], outputs=outputs)
        for idx, btn in enumerate(hist_btns):
            btn.click(make_history_handler(idx), inputs=[alpha, state_history], outputs=outputs)
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="0.0.0.0", server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
                        show_api=False)
