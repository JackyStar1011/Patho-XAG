"""Evidence for one ROI (RQ4 and the Evidence Engine use this same module).

Four patch-importance methods (proposal 7.5, contract names in brackets):
  X1 attention           [attention]            CLS -> patch attention of a TransMIL layer, mean over heads
  X2 Grad-CAM            [gradcam]              Grad-CAM on TransMIL's patch tokens (output of _fc1, 512 channels)
  X3 attention x Grad-CAM [attention_x_gradcam] product of the normalised X1 and X2
  X4 perturbation        [perturbation]         drop of the predicted-class probability when only that patch is blurred
Faithfulness: deletion / insertion curves (blur patches one by one in score order, or un-blur them from a fully
blurred ROI), AUC, AOPC, against random orders. Verification gate: among the top-k tissue patches, a patch is
"verified" when its single-patch blur drop delta_p >= tau. Inside a patch, Grad-CAM through Virchow2's last block
gives a 16x16 map used for the hierarchical heatmap.

All probabilities are the calibrated ensemble P(predicted class): p = sigmoid(mean_seed_logit / T), and
p_c = p for an adenoma prediction (p >= threshold), 1 - p otherwise. Model weights are frozen: gradients are taken
with respect to inputs and activations only, no parameter ever receives a gradient.
"""
import hashlib

import numpy as np

from . import grid

METHODS = {"X1": "attention", "X2": "gradcam", "X3": "attention_x_gradcam", "X4": "perturbation"}
STEPS = grid.N_PATCHES


# ---------------------------------------------------------------- blur
def gaussian_kernel(sigma, truncate=3.0):
    """Normalised 1-D Gaussian, radius int(truncate * sigma + 0.5) (as scipy.ndimage)."""
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def blur_patches(patches, sigma, device="cpu", truncate=3.0):
    """Gaussian blur of each PIL patch on its own (separable, reflect padding without repeating the edge pixel,
    i.e. scipy mode 'mirror'), rounded back to 8-bit RGB so it goes through the same Virchow2 transform."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    pixels = np.stack([np.asarray(p.convert("RGB")) for p in patches])
    if sigma <= 0:
        return [Image.fromarray(a, "RGB") for a in pixels]
    k = torch.tensor(gaussian_kernel(sigma, truncate), dtype=torch.float32, device=device)
    r = (len(k) - 1) // 2
    x = torch.from_numpy(pixels).to(device).permute(0, 3, 1, 2).float()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
    out = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(a, "RGB") for a in out]


def blur_patch(patch, sigma, truncate=3.0):
    return blur_patches([patch], sigma, truncate=truncate)[0]


def roi_seed(roi_id, seed=42):
    """Deterministic per-ROI random seed (same random orders on every machine)."""
    return [int(seed), int(hashlib.sha256(str(roi_id).encode()).hexdigest()[:8], 16)]


# ---------------------------------------------------------------- TransMIL internals
def _tokens(model, x):
    """TransMIL up to the first layer input: (_fc1 activations [B, 25, 512], H)."""
    import torch
    h = model._fc1(x.float())
    n = h.shape[1]
    side = int(np.ceil(np.sqrt(n)))
    add = side * side - n
    if add:
        h = torch.cat([h, h[:, :add, :]], dim=1)
    return h, side


def _forward_from_tokens(model, h, side, layer_for_attention=None):
    """Rest of TransMIL.forward from _fc1 output; optionally returns CLS->patch attention of layer 1 or 2."""
    import torch
    cls = model.cls_token.expand(h.shape[0], -1, -1).to(h.device)
    x = torch.cat((cls, h), dim=1)
    n_tokens = x.shape[1]
    attn = None
    for index, layer in ((1, model.layer1), (2, model.layer2)):
        if index == 2:
            x = model.pos_layer(x, side, side)
        if layer_for_attention == index:
            out, matrix = layer.attn(layer.norm(x), return_attn=True)
            cls_row = matrix.shape[-1] - n_tokens  # Nystrom pads at the front
            attn = matrix[:, :, cls_row, cls_row + 1:cls_row + 1 + grid.N_PATCHES].mean(dim=1)
            x = x + out
        else:
            x = layer(x)
    logits = model._fc2(model.norm(x)[:, 0])
    return logits, attn


def logit_difference(logits):
    return logits[:, 1] - logits[:, 0]


def _normalise(values):
    """Clip at 0 and divide by the sum over patches (all-zero rows stay zero)."""
    v = np.clip(np.asarray(values, dtype=np.float64), 0, None)
    total = v.sum(axis=-1, keepdims=True)
    return np.divide(v, total, out=np.zeros_like(v), where=total > 0)


class Scorer:
    """Frozen 5-seed TransMIL ensemble plus temperature and threshold."""

    def __init__(self, ensemble, temperature, threshold):
        import torch
        self.ensemble, self.temperature, self.threshold = ensemble, float(temperature), float(threshold)
        self.models = list(ensemble.models.values())
        self.seeds = list(ensemble.models)
        self.device = ensemble.device
        for model in self.models:
            model.eval().requires_grad_(False)
        self.torch = torch

    def seed_logits(self, bags, batch=512):
        """bags [N, 25, D] -> logit differences [S, N] (float64)."""
        torch = self.torch
        bags = torch.as_tensor(np.asarray(bags, dtype=np.float32))
        out = np.zeros((len(self.models), len(bags)))
        with torch.inference_mode():
            for start in range(0, len(bags), batch):
                chunk = bags[start:start + batch].to(self.device)
                for s, model in enumerate(self.models):
                    out[s, start:start + batch] = logit_difference(model(data=chunk)["logits"].float()).cpu().numpy()
        return out

    def calibrated(self, z):
        return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64) / self.temperature))

    def predicted_prob(self, bags, adenoma):
        """Calibrated P(predicted class): ensemble [N] and per seed [S, N]."""
        z = self.seed_logits(bags)
        p_seed, p = self.calibrated(z), self.calibrated(z.mean(axis=0))
        return (p, p_seed) if adenoma else (1 - p, 1 - p_seed)

    def attention(self, features, layer=2):
        """X1 per seed [S, 25]: CLS -> patch attention, mean over heads, clipped and normalised."""
        torch = self.torch
        x = torch.as_tensor(np.asarray(features, dtype=np.float32))[None].to(self.device)
        rows = []
        with torch.inference_mode():
            for model in self.models:
                h, side = _tokens(model, x)
                _, attn = _forward_from_tokens(model, h, side, layer)
                rows.append(attn[0].float().cpu().numpy())
        return _normalise(np.stack(rows))

    def gradcam(self, features, adenoma):
        """X2 per seed [S, 25]: Grad-CAM on the 25 patch tokens after _fc1 (ReLU, 512 channels)."""
        torch = self.torch
        sign = 1.0 if adenoma else -1.0
        rows = []
        with torch.enable_grad():
            for model in self.models:
                x = torch.as_tensor(np.asarray(features, dtype=np.float32)[None]).to(self.device).clone()
                h, side = _tokens(model, x.requires_grad_(True))
                h.retain_grad()
                logits, _ = _forward_from_tokens(model, h, side)
                (sign * logit_difference(logits)).sum().backward()
                a, g = h[0, :grid.N_PATCHES], h.grad[0, :grid.N_PATCHES]
                weights = g.mean(dim=0)
                rows.append(torch.relu((a * weights).sum(dim=-1)).detach().cpu().numpy())
        return _normalise(np.stack(rows))


# ---------------------------------------------------------------- one ROI
def replace_rows(base, source, rows):
    bag = np.array(base, copy=True)
    bag[list(rows)] = source[list(rows)]
    return bag


def curve_bags(features, blurred, order):
    """Deletion bags (blur the first k patches of order) and insertion bags (un-blur them), k = 0..25."""
    deletion = [replace_rows(features, blurred, order[:k]) for k in range(STEPS + 1)]
    insertion = [replace_rows(blurred, features, order[:k]) for k in range(STEPS + 1)]
    return np.stack(deletion), np.stack(insertion)


def auc(curve):
    """Area under a curve sampled at k = 0..25 patches, x scaled to [0, 1] (trapezoid)."""
    c = np.asarray(curve, dtype=np.float64)
    return float((c[:-1] + c[1:]).sum() / 2 / (len(c) - 1))


def aopc(curve, steps):
    """Mean drop from the unperturbed probability over k = 0..steps (Samek et al.)."""
    c = np.asarray(curve, dtype=np.float64)
    return float(np.mean(c[0] - c[:steps + 1]))


def order_of(scores):
    """Patch order by decreasing score; ties broken by patch index (stable)."""
    return list(np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable"))


def explain(scorer, features, blurred, roi_id, attention_layer=2, random_orders=10, seed=42):
    """Everything RQ4 measures for one ROI, from its features [25, D] and single-patch-blurred features [25, D]."""
    features, blurred = np.asarray(features, np.float32), np.asarray(blurred, np.float32)
    z0 = scorer.seed_logits(features[None])[:, 0]
    p0 = float(scorer.calibrated(z0.mean()))
    adenoma = p0 >= scorer.threshold
    single = np.stack([replace_rows(features, blurred, [i]) for i in range(STEPS)])
    pc, pc_seed = scorer.predicted_prob(np.concatenate([features[None], single]), adenoma)
    dp, dp_seed = pc[0] - pc[1:], pc_seed[:, :1] - pc_seed[:, 1:]
    x1, x2 = scorer.attention(features, attention_layer), scorer.gradcam(features, adenoma)
    per_seed = {"X1": x1, "X2": x2, "X3": _normalise(x1 * x2), "X4": dp_seed}
    scores = {"X1": x1.mean(axis=0), "X2": x2.mean(axis=0)}
    scores["X3"] = _normalise(scores["X1"] * scores["X2"])
    scores["X4"] = dp
    rng = np.random.default_rng(roi_seed(roi_id, seed))
    orders = {m: order_of(scores[m]) for m in METHODS}
    random = [list(rng.permutation(STEPS)) for _ in range(random_orders)]
    bags = [curve_bags(features, blurred, o) for o in [orders[m] for m in METHODS] + random]
    flat = np.concatenate([np.concatenate(pair) for pair in bags])
    probs = scorer.predicted_prob(flat, adenoma)[0].reshape(len(bags), 2, STEPS + 1)
    curves = {m: {"deletion": probs[i, 0], "insertion": probs[i, 1]} for i, m in enumerate(METHODS)}
    rand = {"deletion": probs[len(METHODS):, 0], "insertion": probs[len(METHODS):, 1]}
    return dict(roi_id=str(roi_id), z_seed=z0, prob_calibrated=p0, predicted_adenoma=bool(adenoma),
                p_predicted=float(pc[0]), p_all_blurred=float(probs[0, 0, -1]), delta_p=dp, delta_p_seed=dp_seed,
                scores=scores, per_seed=per_seed, orders=orders, random_orders=np.array(random), curves=curves,
                random_curves=rand)


def faithfulness(result, method, aopc_steps=5):
    """Per-ROI metrics of one method and of the random orders."""
    c, r = result["curves"][method], result["random_curves"]
    return dict(deletion_auc=auc(c["deletion"]), insertion_auc=auc(c["insertion"]),
                aopc=aopc(c["deletion"], aopc_steps),
                random_deletion_auc=float(np.mean([auc(x) for x in r["deletion"]])),
                random_insertion_auc=float(np.mean([auc(x) for x in r["insertion"]])),
                random_aopc=float(np.mean([aopc(x, aopc_steps) for x in r["deletion"]])))


# ---------------------------------------------------------------- gate and evidence
def top_tissue_patches(scores, tissue, k=5, min_patch_tissue=0.10):
    """Indices of the k highest-scoring patches whose tissue ratio is at least min_patch_tissue."""
    keep = [i for i in order_of(scores) if tissue[i] >= min_patch_tissue]
    return keep[:k]


def verify(scores, delta_p, tissue, tau, k=5, min_patch_tissue=0.10):
    top = top_tissue_patches(scores, tissue, k, min_patch_tissue)
    verified = [bool(delta_p[i] >= tau) for i in top]
    return top, verified, int(sum(verified))


def evidence_scores(scores, delta_p, top, tau, weight=0.5):
    """weight * s_i / max_j s_j + (1 - weight) * clip(dp_i / max(max_top dp, tau), 0, 1)."""
    s = np.clip(np.asarray(scores, dtype=np.float64), 0, None)
    s_max = s.max() if s.max() > 0 else 1.0
    dp_ref = max(max([float(delta_p[i]) for i in top], default=0.0), float(tau), 1e-12)
    return [float(weight * s[i] / s_max + (1 - weight) * np.clip(delta_p[i] / dp_ref, 0, 1)) for i in top]


def contract_blocks(result, method, tau, tissue, k=5, min_patch_tissue=0.10, weight=0.5, crop_uri=None,
                    heatmap_uri=None):
    """evidence, maps and faithfulness blocks of an Evidence Contract v1 for one explained ROI.

    crop_uri: optional function patch_index -> relative path of the patch crop. tau is clipped to [0, 1] (the
    contract's range) before verification, so 'verified' always equals delta_p_blur >= faithfulness.tau."""
    tau = float(np.clip(tau, 0, 1))
    scores = np.asarray(result["scores"][method], dtype=np.float64)
    top, verified, _ = verify(scores, result["delta_p"], tissue, tau, k, min_patch_tissue)
    ev_scores = evidence_scores(scores, result["delta_p"], top, tau, weight)
    items = []
    for rank, (i, ok, es) in enumerate(zip(top, verified, ev_scores), 1):
        items.append(dict(evidence_id=f"E{rank}", rank=rank, patch_index=int(i), grid=list(grid.grid_position(int(i))),
                          bbox=grid.patch_box(int(i)), importance=float(scores[i]), method=METHODS[method],
                          delta_p_blur=float(np.clip(result["delta_p"][i], -1, 1)), verified=ok,
                          evidence_score=float(np.clip(es, 0, 1)), crop_uri=crop_uri(int(i)) if crop_uri else None))
    metrics = faithfulness(result, method)
    faith = dict(tau=float(tau), deletion_auc=float(np.clip(metrics["deletion_auc"], 0, 1)),
                 random_deletion_auc=float(np.clip(metrics["random_deletion_auc"], 0, 1)),
                 deletion_curve=[float(np.clip(v, 0, 1)) for v in result["curves"][method]["deletion"]])
    maps = dict(method=METHODS[method], patch_scores=[float(v) for v in scores], heatmap_uri=heatmap_uri)
    return items, maps, faith


# ---------------------------------------------------------------- tau
def tau_from(delta_p_rows, tissue_rows, percentile=95, draws_per_roi=20, min_patch_tissue=0.10, seed=42):
    """tau = percentile of delta_p of a random tissue patch, every ROI weighted equally (draws_per_roi each)."""
    rng = np.random.default_rng(seed)
    values = []
    for dp, tissue in zip(delta_p_rows, tissue_rows):
        candidates = [i for i in range(len(dp)) if tissue[i] >= min_patch_tissue]
        if candidates:
            values.extend(np.asarray(dp)[rng.choice(candidates, draws_per_roi)])
    return float(np.percentile(values, percentile)), len(values)


# ---------------------------------------------------------------- inside the patch
def virchow2_gradcam(encoder, scorer, patches, features, adenoma, chunk=5):
    """Grad-CAM inside every patch: Virchow2's last block, patch tokens only, target = ensemble logit of the
    predicted class with the other patches' features fixed. Returns [25, g, g] (g = 16 for Virchow2)."""
    import torch
    from .encoder import pool, REGISTERS
    model, transform = encoder.model, encoder.transform
    sign = 1.0 if adenoma else -1.0
    store = {}

    def hook(_module, _inputs, output):
        output.retain_grad()
        store["tokens"] = output

    handle = model.blocks[-1].register_forward_hook(hook)
    cams = []
    try:
        base = torch.as_tensor(np.asarray(features, dtype=np.float32)).to(encoder.device)
        for start in range(0, len(patches), chunk):
            idx = list(range(start, min(start + chunk, len(patches))))
            with torch.enable_grad():
                x = torch.stack([transform(patches[i]) for i in idx]).to(encoder.device).requires_grad_(True)
                feats = pool(model(x)).float()
                bag = base.clone()
                bag[idx] = feats
                target = torch.stack([logit_difference(m(data=bag[None])["logits"].float()) for m in scorer.models])
                (sign * target.mean()).sum().backward()
            tokens = store["tokens"]
            a, g = tokens[:, 1 + REGISTERS:].detach(), tokens.grad[:, 1 + REGISTERS:]
            side = int(round(np.sqrt(a.shape[1])))
            weights = g.mean(dim=1, keepdim=True)
            cam = torch.relu((a * weights).sum(dim=-1)).reshape(len(idx), side, side)
            cams.append(cam.cpu().numpy())
            store.clear()
    finally:
        handle.remove()
    return np.concatenate(cams)


def hierarchical_map(patch_scores, cams=None):
    """1280 x 1280 map in [0, 1]: patch score (scaled to max 1) times the in-patch Grad-CAM scaled to [0, 1]."""
    from PIL import Image
    s = np.clip(np.asarray(patch_scores, dtype=np.float64), 0, None)
    s = s / s.max() if s.max() > 0 else s
    out = np.zeros((grid.ROI_SIZE, grid.ROI_SIZE), dtype=np.float32)
    for i in range(grid.N_PATCHES):
        x1, y1, x2, y2 = grid.patch_box(i)
        block = np.full((grid.PATCH_SIZE, grid.PATCH_SIZE), s[i], dtype=np.float32)
        if cams is not None:
            c = np.asarray(cams[i], dtype=np.float32)
            c = (c - c.min()) / (c.max() - c.min()) if c.max() > c.min() else np.ones_like(c)
            up = np.asarray(Image.fromarray(c).resize((grid.PATCH_SIZE, grid.PATCH_SIZE), Image.BILINEAR))
            block = block * up
        out[y1:y2, x1:x2] = block
    return out


def overlay(image, heat, alpha=0.55, cmap="jet"):
    """RGB PIL image with the heatmap blended on top; opacity grows with the heat (sqrt), so cold areas keep the
    original tissue visible."""
    import matplotlib
    from PIL import Image
    h = np.clip(np.asarray(heat, dtype=np.float32), 0, 1)
    colours = (matplotlib.colormaps[cmap](h)[..., :3] * 255).astype(np.float32)
    a = (alpha * np.sqrt(h))[..., None]
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    return Image.fromarray(np.clip((1 - a) * base + a * colours, 0, 255).astype(np.uint8), "RGB")
