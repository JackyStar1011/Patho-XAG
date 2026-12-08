"""RQ4 per-ROI computation (GPU for the full run, CPU for the 4-ROI trial). Resumable: finished ROIs are skipped.

Phases (default: all, in this order):
  main          val + test: original features from the RQ3 cache (checked against Phần B logits), each patch
                blurred and re-encoded with Virchow2, then pathoxag.evidence.explain()  -> rois/<split>/<roi>.npz
                (the blurred features are stored too, so later analyses need no GPU)
  sigma         same on a val sample with the other blur sigmas (sensitivity only)       -> sigma/<sigma>/<roi>.npz
  pixel         Grad-CAM inside each patch through Virchow2 for the illustrative cases and a test sample
                                                                                        -> pixel/test/<roi>.npz
  encode-check  re-encode the original images of a few test ROIs and compare with the RQ3 cache
                                                                                        -> encode_check.json
"""
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

import rcommon as R
from rcommon import C

PHASES = ["main", "sigma", "pixel", "encode-check"]


def load_image(args, meta, roi):
    from pathoxag import grid
    from pathoxag.ensemble import sha256_file
    path = args.data / meta.loc[roi, "path"]
    if sha256_file(path) != meta.loc[roi, "file_sha256"]:
        raise SystemExit(f"Stop: {path} differs from the frozen manifest.")
    image = grid.load_roi(path)
    return image, grid.crop_patches(image)


def prefetch(args, meta, rois):
    """Yield (roi, image, patches) while the next images load in background threads."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(load_image, args, meta, r) for r in rois[:4]]
        for i, roi in enumerate(rois):
            image, patches = futures[i].result()
            if i + 4 < len(rois):
                futures.append(pool.submit(load_image, args, meta, rois[i + 4]))
            futures[i] = None
            yield roi, image, patches


def check_reference(log, scorer, cache, rois, reference, tol):
    """Ensemble logit from the cached features must equal Phần B's logit_ens."""
    worst = 0.0
    for roi in rois:
        z = scorer.seed_logits(cache.get(roi)[None])[:, 0].mean()
        worst = max(worst, abs(z - reference[roi]))
    if worst > tol:
        raise SystemExit(f"Stop: cached features do not reproduce Phan B (max |logit diff| {worst:.2e} > {tol}).")
    return worst


def run_explain(args, ctx, kind, split, rois, sigma, log):
    from pathoxag import evidence as E
    todo = [r for r in rois if not R.is_done(R.result_path(args.run_dir, kind, split, r))]
    log(f"{kind}/{split}: {len(rois)} ROI, {len(rois) - len(todo)} already done, sigma {sigma}")
    if not todo:
        return
    progress = R.Progress(log, len(todo), every=1 if len(todo) <= 20 else 25)
    cfg = R.CONFIG
    for roi, _image, patches in prefetch(args, ctx["meta"], todo):
        started = time.perf_counter()
        features = ctx["cache"].get(roi)
        blurred = ctx["encoder"].encode(E.blur_patches(patches, sigma, args.device, cfg["blur"]["truncate"]))
        result = E.explain(ctx["scorer"], features, blurred, roi, cfg["methods"]["X1"]["transmil_layer"],
                           cfg["faithfulness"]["random_orders"], cfg["faithfulness"]["random_seed"])
        meta = ctx["meta"].loc[roi]
        # blurred: the 25 single-patch-blurred Virchow2 features, kept so that any later analysis of this run
        # (Phần G) needs only TransMIL on a CPU, never Virchow2 or a GPU again (about 0.25 MB per ROI)
        R.save_npz(R.result_path(args.run_dir, kind, split, roi), **R.pack_result(result), split=np.array(split),
                   label=np.array(int(meta["label"])), wsi_id=np.array(str(meta["wsi_id"])), tissue=ctx["tissue"][roi],
                   sigma=np.array(float(sigma)), seconds=np.array(time.perf_counter() - started),
                   blurred=np.asarray(blurred, dtype=np.float32))
        progress.step()


def run_pixel(args, ctx, rois, log):
    from pathoxag import evidence as E
    from pathoxag.tissue import tissue_ratios
    todo = [r for r in rois if not R.is_done(R.result_path(args.run_dir, "pixel", "test", r))]
    log(f"pixel/test: {len(rois)} ROI, {len(rois) - len(todo)} already done")
    if not todo:
        return
    chunk = R.CONFIG["pixel_gradcam"]["chunk_gpu" if args.device.startswith("cuda") else "chunk_cpu"]
    progress = R.Progress(log, len(todo), every=1 if len(todo) <= 20 else 25)
    for roi, image, patches in prefetch(args, ctx["meta"], todo):
        main = R.result_path(args.run_dir, "rois", "test", roi)
        if not R.is_done(main):
            raise SystemExit(f"Stop: run the main phase for {roi} first.")
        adenoma = R.unpack_result(main)["predicted_adenoma"]
        started = time.perf_counter()
        cams = E.virchow2_gradcam(ctx["encoder"], ctx["scorer"], patches, ctx["cache"].get(roi), adenoma, chunk)
        # share of each patch's Grad-CAM mass on background pixels (saturation <= the ROI's Otsu threshold)
        saturation = np.asarray(image.convert("HSV"))[:, :, 1]
        _, threshold = tissue_ratios(image)
        background = []
        from PIL import Image
        for i, cam in enumerate(cams):
            r, c = divmod(i, 5)
            bg = saturation[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256] <= threshold
            up = np.asarray(Image.fromarray(cam.astype(np.float32)).resize((256, 256), Image.BILINEAR))
            total = float(up.sum())
            background.append(float((up * bg).sum() / total) if total > 0 else np.nan)
        R.save_npz(R.result_path(args.run_dir, "pixel", "test", roi), roi_id=np.array(roi), cams=cams.astype(np.float32),
                   cam_background_fraction=np.array(background), seconds=np.array(time.perf_counter() - started))
        progress.step()


def run_encode_check(args, ctx, rois, log):
    path = args.run_dir / "encode_check.json"
    worst_cos, worst_abs, rows = 1.0, 0.0, []
    for roi, _image, patches in prefetch(args, ctx["meta"], rois):
        fresh, cached = ctx["encoder"].encode(patches), ctx["cache"].get(roi)
        cos = np.sum(fresh * cached, 1) / (np.linalg.norm(fresh, axis=1) * np.linalg.norm(cached, axis=1))
        worst_cos, worst_abs = min(worst_cos, float(cos.min())), max(worst_abs, float(np.abs(fresh - cached).max()))
        rows.append(dict(roi_id=roi, min_cosine=float(cos.min()), max_abs_diff=float(np.abs(fresh - cached).max())))
    ok = worst_cos >= R.CONFIG["reproduction_check"]["cosine_min"]
    C.save_json(path, dict(rois=rows, min_cosine=worst_cos, max_abs_diff=worst_abs, passed=ok, device=args.device))
    log(f"encode-check: {len(rows)} ROI, min cosine {worst_cos:.6f}, max |diff| {worst_abs:.1e} -> "
        f"{'OK' if ok else 'DIFFERENT'}")
    if not ok:
        raise SystemExit("Stop: Virchow2 on this machine does not reproduce the RQ3 features.")


def main():
    args = R.parse_args(__doc__, lambda p: (
        p.add_argument("--phase", nargs="*", default=PHASES, choices=PHASES),
        p.add_argument("--batch", type=int, default=None, help="Virchow2 batch (default 25 on GPU, 5 on CPU)")))
    import torch
    from pathoxag.bundle import load as load_bundle
    from pathoxag.encoder import Virchow2Encoder
    from pathoxag import evidence as E
    log = R.Log(args.run_dir, "compute")
    if args.data is None:
        raise SystemExit("CAMEL_dedup folder unknown: set \"data\" in experiments/final/local_paths.json")
    lists = R.roi_lists(args.smoke)
    C.save_json(args.run_dir / "roi_lists.json", lists)
    bundle = load_bundle(args.bundle)
    rule = bundle.decision_rule["rule"]
    scorer = E.Scorer(bundle.ensemble(args.device), rule["temperature"], rule["threshold"])
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    log(f"bundle {bundle.name} OK ({bundle.sha256[:12]}), loading Virchow2 ...")
    encoder = Virchow2Encoder(bundle.encoder["revision"], expected=bundle.encoder, device=args.device,
                              batch=args.batch or (25 if args.device.startswith("cuda") else 5))
    C.save_json(args.run_dir / "provenance_compute.json", R.provenance(args, bundle))
    cache = R.FeatureCache(args.rq3_output, args.output_root / "feature_index.json")
    every = sorted(set(lists["val"]) | set(lists["test"]) | set(lists["sigma"]) | set(lists["pixel"]))
    ctx = dict(meta=R.manifest(), cache=cache, encoder=encoder, scorer=scorer, tissue=R.tissue_of(every))
    reference = {**R.predictions("val").set_index("roi_id").logit_ens.to_dict(),
                 **R.predictions("test").set_index("roi_id").logit_ens.to_dict()}
    worst = check_reference(log, scorer, cache, every, reference, R.CONFIG["reproduction_check"]["logit_tolerance"])
    log(f"cached features reproduce Phan B logits for {len(every)} ROI (max |diff| {worst:.1e})")
    sigma = R.CONFIG["blur"]["sigma_px"]
    if "main" in args.phase:
        for split in R.SPLITS:
            run_explain(args, ctx, "rois", split, lists[split], sigma, log)
    if "sigma" in args.phase:
        for s in R.CONFIG["sigma_sensitivity"]["sigmas_px"]:
            run_explain(args, ctx, f"sigma/{s:g}", "val", lists["sigma"], s, log)
    if "pixel" in args.phase:
        run_pixel(args, ctx, lists["pixel"], log)
    if "encode-check" in args.phase:
        run_encode_check(args, ctx, lists["encode_check"], log)
    log("compute finished")


if __name__ == "__main__":
    main()
