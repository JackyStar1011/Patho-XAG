"""FastAPI REST API for the Patho-XAG Evidence Engine (việc 30).

The Engine (bundle + 5 TransMIL + Virchow2) is loaded once at startup. Endpoints:
  GET  /health                      liveness and whether the model is loaded
  GET  /v1/models                   bundle, encoder, decision rule and RQ4 evidence settings
  POST /v1/analyze                  one ROI image (multipart field "file") -> Evidence Contract v1
  POST /v1/analyze/batch            several ROI images (multipart field "files") -> list of contracts
  GET  /v1/assets/{case_id}/{name}  heatmap / evidence crops referenced by crop_uri and heatmap_uri
Images that are not readable or not 1280x1280 are rejected with HTTP 400 before any model runs.

Run: uvicorn pathoxag.api:app --host 0.0.0.0 --port 8000
Environment: PATHOXAG_BUNDLE (bundle folder), PATHOXAG_DEVICE (cpu / cuda), PATHOXAG_OUT_DIR (assets),
PATHOXAG_MAX_BATCH (default 16).
"""
from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from . import __version__
from .engine import EvidenceEngine, decode_roi
from .predictor import safe_case_id


def _default_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def create_app(engine=None, bundle_dir=None, device=None, out_dir=None, analyze_kwargs=None, max_batch=None):
    """FastAPI app. The Engine is loaded once at startup unless one is injected (tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.engine is None:
            app.state.engine = EvidenceEngine(
                bundle=bundle_dir or os.environ.get("PATHOXAG_BUNDLE"),
                device=device or os.environ.get("PATHOXAG_DEVICE") or _default_device())
        yield

    app = FastAPI(title="Patho-XAG Evidence Engine API", version=__version__, lifespan=lifespan)
    app.state.engine = engine
    app.state.out_dir = Path(out_dir or os.environ.get("PATHOXAG_OUT_DIR", "outputs/api"))
    app.state.analyze_kwargs = dict(analyze_kwargs or {})
    app.state.max_batch = int(max_batch or os.environ.get("PATHOXAG_MAX_BATCH", "16"))
    # One analysis at a time: the Engine is not thread-safe (Grad-CAM hooks on the shared Virchow2 model)
    # and a CPU/GPU cannot run two ROIs faster than one after the other anyway.
    app.state.lock = threading.Lock()

    def loaded_engine():
        if app.state.engine is None:
            raise HTTPException(status_code=503, detail="model engine not loaded")
        return app.state.engine

    def checked_bytes(upload):
        """Read an upload and reject it (HTTP 400) unless it is a readable 1280x1280 image."""
        data = upload.file.read()
        name = upload.filename or "upload"
        if not data:
            raise HTTPException(status_code=400, detail=f"{name}: empty file")
        try:
            decode_roi(data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"{name}: invalid ROI image: {exc}") from exc
        return data

    def run(eng, data, case_id, source_name, include_heatmap):
        with app.state.lock:
            return eng.analyze_bytes(data, case_id=case_id, source_name=source_name, out_dir=app.state.out_dir,
                                     include_heatmap=include_heatmap, **app.state.analyze_kwargs)

    # Endpoints are plain functions: FastAPI runs them in a worker thread, so /health keeps answering while
    # an ROI is analysed (minutes on CPU).
    @app.get("/health")
    def health():
        eng = app.state.engine
        return {"status": "ok", "model_loaded": eng is not None, "device": eng.device if eng is not None else None,
                "busy": app.state.lock.locked(), "package_version": __version__}

    @app.get("/v1/models")
    def models():
        eng = loaded_engine()
        b, ev = eng.bundle, eng.ev_meta
        return {"name": b.name, "version": b.version, "bundle_sha256": b.sha256, "encoder": b.encoder,
                "seeds": b.seeds, "decision_rule": eng.rule_file, "evidence_mode": eng.evidence_mode,
                "evidence": {k: ev[k] for k in ("winner", "tau", "top_k", "min_patch_tissue", "protocol")},
                "device": eng.device, "package_version": __version__}

    @app.post("/v1/analyze")
    def analyze(file: UploadFile = File(...), case_id: Optional[str] = Form(None), include_heatmap: bool = Form(True)):
        eng = loaded_engine()
        data = checked_bytes(file)
        cid = safe_case_id(case_id or (Path(file.filename).stem if file.filename else "roi"))
        return run(eng, data, cid, file.filename, include_heatmap)

    @app.post("/v1/analyze/batch")
    def analyze_batch(files: List[UploadFile] = File(...), include_heatmap: bool = Form(False)):
        eng = loaded_engine()
        if len(files) > app.state.max_batch:
            raise HTTPException(status_code=400, detail=f"at most {app.state.max_batch} images per batch request")
        uploads = [(f, checked_bytes(f)) for f in files]  # reject the whole request before running any model
        cids = [safe_case_id(Path(f.filename).stem if f.filename else f"roi_{i + 1}") for i, (f, _) in enumerate(uploads)]
        if len(set(cids)) != len(cids):
            raise HTTPException(status_code=400, detail="duplicate file names in one batch (case_id must be unique)")
        contracts = [run(eng, data, cid, f.filename, include_heatmap) for (f, data), cid in zip(uploads, cids)]
        return {"count": len(contracts), "contracts": contracts}

    @app.get("/v1/assets/{case_id}/{filename}")
    def get_asset(case_id: str, filename: str):
        base = app.state.out_dir.resolve()
        target = (base / case_id / filename).resolve()
        if base not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="asset not found")
        return FileResponse(target)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("pathoxag.api:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
