"""Load the DinoV3-DETR-Seg-L (ViT-S+) COCO checkpoint, run instance-segmentation inference, or score it on COCO val2017.

The model is the stock `DinoV3DETRSegLarge` (RF-DETR Seg Large layout: 672 px, 42 x 42 patch grid, 5 decoder layers,
200 queries, 2 attention windows) with the DINOv3 ViT-S+/16 encoder `dinov3_windowed_splus`. No architecture patches are
needed, so the checkpoint loads into an unmodified build of this repository.

Weights (Hugging Face):
    https://huggingface.co/Sompote/DinoV3-DETR-Seg-L-splus-coco
    checkpoint_best_total.pth  best epoch (25), EMA weights
    last_ema.pth               final epoch (59), EMA weights

    python experiments/seglarge_splus/seglarge_splus.py detect --weights checkpoint_best_total.pth --image image.jpg
    python experiments/seglarge_splus/seglarge_splus.py eval --weights checkpoint_best_total.pth \
        --coco /path/to/coco2017 [--n 5000] [--device cuda]

Needs the repo installed (pip install -e .) and Hugging Face access to the gated DINOv3 ViT-S+/16 weights
(facebook/dinov3-vits16plus-pretrain-lvd1689m): the model builder loads them before the checkpoint overwrites them.
The checkpoint includes a fine-tuned DINOv3 encoder, so DINOv3 licence terms apply.

Preprocessing is the same as the r3_full pycocotools evaluation (experiments/r3_full/scripts/pcoco_eval5.py): square
bilinear resize to 672, ImageNet normalisation, top-k (query, class) pairs by sigmoid score, boxes scaled to the original
image, mask logits bilinearly upsampled to the original size and thresholded at 0. Class ids are COCO category ids.
"""
import argparse
import contextlib
import io
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RESOLUTION = 672
ENCODER = "dinov3_windowed_splus"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build(weights, device="cuda"):
    """Return the eval-mode DinoV3-DETR-Seg-L (ViT-S+) network (a torch.nn.Module) with `weights` loaded."""
    from rfdetr import DinoV3DETRSegLarge

    model = DinoV3DETRSegLarge(
        num_classes=90, encoder=ENCODER, resolution=RESOLUTION, pretrain_weights=str(weights), device="cpu"
    )
    return model.model.model.eval().to(device).float()


@torch.no_grad()
def _forward(net, image):
    dev = next(net.parameters()).device
    w, h = image.size
    x = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None].float().to(dev) / 255
    x = F.interpolate(x, size=(RESOLUTION, RESOLUTION), mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    return net((x - mean) / std), w, h


@torch.no_grad()
def detect(net, image, threshold=0.5, topk=100):
    """image: PIL.Image or path. Returns dict(boxes xyxy in pixels, scores, labels (COCO ids), masks bool (N, H, W))."""
    from PIL import Image

    if not hasattr(image, "convert"):
        image = Image.open(image)
    out, w, h = _forward(net, image)
    dev = out["pred_logits"].device
    prob = out["pred_logits"][0].sigmoid()
    scores, idx = prob.flatten().topk(topk)
    query, label = idx // prob.shape[-1], idx % prob.shape[-1]
    keep = scores >= threshold
    scores, query, label = scores[keep], query[keep], label[keep]
    b = out["pred_boxes"][0][query]
    boxes = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    boxes = boxes * torch.tensor([w, h, w, h], device=dev)
    masks = F.interpolate(out["pred_masks"][0][query].float()[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0] > 0
    return {"boxes": boxes.cpu().numpy(), "scores": scores.cpu().numpy(), "labels": label.cpu().numpy(), "masks": masks.cpu().numpy()}


@torch.no_grad()
def coco_eval(net, coco_dir, n=5000, topk=100):
    """pycocotools bbox + segm AP on the first `n` val2017 images (sorted ids). Returns {"bbox": stats, "segm": stats}."""
    from PIL import Image
    from pycocotools import mask as mu
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_dir = Path(coco_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco_dir / "annotations" / "instances_val2017.json"))
    ids = sorted(gt.getImgIds())[:n]
    valid = set(gt.getCatIds())
    dets = {"bbox": [], "segm": []}
    t0 = time.time()
    for j, iid in enumerate(ids):
        info = gt.loadImgs(iid)[0]
        out, w, h = _forward(net, Image.open(coco_dir / "val2017" / info["file_name"]))
        dev = out["pred_logits"].device
        prob = out["pred_logits"][0].sigmoid()
        sc, idx = prob.flatten().topk(topk)
        q, lab = idx // prob.shape[-1], idx % prob.shape[-1]
        b = out["pred_boxes"][0][q]
        xy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        xy = (xy * torch.tensor([w, h, w, h], device=dev)).clamp(min=0)
        xy[:, 0::2].clamp_(max=w)
        xy[:, 1::2].clamp_(max=h)
        full = F.interpolate(out["pred_masks"][0][q].float()[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0] > 0
        rles = mu.encode(np.asfortranarray(full.permute(1, 2, 0).cpu().numpy().astype(np.uint8)))
        for k in range(topk):
            c, s = int(lab[k]), float(sc[k])
            if c not in valid:
                continue
            x0, y0, x1, y1 = (float(v) for v in xy[k])
            dets["bbox"].append({"image_id": iid, "category_id": c, "score": s, "bbox": [x0, y0, x1 - x0, y1 - y0]})
            dets["segm"].append({"image_id": iid, "category_id": c, "score": s,
                                 "segmentation": {"size": rles[k]["size"], "counts": rles[k]["counts"].decode()}})
        if j % 500 == 499:
            print(f"  {j + 1}/{len(ids)} images, {(time.time() - t0) / (j + 1):.3f} s/img", flush=True)
    stats = {}
    for kind, d in dets.items():
        with contextlib.redirect_stdout(io.StringIO()):
            E = COCOeval(gt, gt.loadRes(d), kind)
            E.params.imgIds = ids
            E.evaluate()
            E.accumulate()
            E.summarize()
        stats[kind] = E.stats
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect", help="run on one image and print the detections")
    d.add_argument("--image", required=True)
    d.add_argument("--threshold", type=float, default=0.5)
    e = sub.add_parser("eval", help="pycocotools bbox + segm AP on COCO val2017")
    e.add_argument("--coco", required=True, help="directory with val2017/ and annotations/instances_val2017.json")
    e.add_argument("--n", type=int, default=5000)
    for p in (d, e):
        p.add_argument("--weights", required=True)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    net = build(a.weights, a.device)
    if a.cmd == "detect":
        det = detect(net, a.image, a.threshold)
        for bx, s, c, m in zip(det["boxes"], det["scores"], det["labels"], det["masks"]):
            print(f"class {int(c):3d}  score {s:.3f}  box {[round(float(v), 1) for v in bx]}  mask pixels {int(m.sum())}")
    else:
        names = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
        for kind, st in coco_eval(net, a.coco, a.n).items():
            print(f"{kind:4s} " + " ".join(f"{n}={v:.4f}" for n, v in zip(names, st[:6])), flush=True)
