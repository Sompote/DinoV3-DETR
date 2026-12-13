"""Load the DinoV3-DETR r3_full COCO checkpoint and run instance-segmentation inference.

r3_full is DinoV3DETRSegSmall at 512 px with the architecture variant
b1+sta+detail+rf64+tapln5+g2581+fastrope+cudnn. The variant is applied as in-process
class-level patches (experiments/r3_full/patches/arch_patches5.py), so it must be installed BEFORE the model is built.

Primary weights (Hugging Face):
    https://huggingface.co/Sompote/DinoV3-DETR-Seg-S-r3-full
    https://huggingface.co/Sompote/DinoV3-DETR-Seg-S-r3-full/resolve/main/r3_full_last_raw.pth

    python experiments/r3_full/r3_full.py --weights r3_full_last_raw.pth --image image.jpg --device cuda

Needs the repo installed (pip install -e .) and Hugging Face access to the DINOv3 ViT-S/16 weights
(facebook/dinov3-vits16-pretrain-lvd1689m): the model builder loads them before the checkpoint overwrites them.
The checkpoint includes a fine-tuned DINOv3 encoder, so DINOv3 licence terms apply.
Preprocessing is identical to the verified COCO evaluation (scripts/pcoco_eval5.py): square bilinear resize to 512,
ImageNet normalisation, top-100 (query, class) pairs by sigmoid score. Class ids are COCO category ids (91-way head).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "patches"))

VARIANT = "b1+sta+detail+rf64+tapln5+g2581+fastrope+cudnn"
RESOLUTION = 512


def build(weights, device="cuda"):
    """Return the eval-mode r3_full network (a torch.nn.Module) with `weights` loaded."""
    import arch_patches5

    arch_patches5.install(VARIANT)
    from rfdetr import DinoV3DETRSegSmall

    model = DinoV3DETRSegSmall(num_classes=90, resolution=RESOLUTION, pretrain_weights=str(weights), device="cpu")
    return model.model.model.eval().to(device).float()


@torch.no_grad()
def detect(net, image, threshold=0.5, topk=100):
    """image: PIL.Image or path. Returns dict(boxes xyxy in pixels, scores, labels (COCO ids), masks bool (N, H, W))."""
    from PIL import Image

    if not hasattr(image, "convert"):
        image = Image.open(image)
    image = image.convert("RGB")
    dev = next(net.parameters()).device
    w, h = image.size
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float().to(dev) / 255
    x = F.interpolate(x, size=(RESOLUTION, RESOLUTION), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = net((x - mean) / std)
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    det = detect(build(a.weights, a.device), a.image, a.threshold)
    for bx, s, c, m in zip(det["boxes"], det["scores"], det["labels"], det["masks"]):
        print(f"category_id={int(c):3d} score={float(s):.3f} box={[round(float(v), 1) for v in bx]} mask_px={int(m.sum())}")
    print(f"{len(det['scores'])} detections >= {a.threshold}")
