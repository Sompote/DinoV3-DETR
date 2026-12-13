"""[arch_patches4 version of pcoco_eval.py]"""
"""pycocotools eval on COCO val2017, same protocol as arch_notes_fable/diag.py `eval` (copied, not modified there):
square bilinear resize (no antialias) to the model resolution, ImageNet normalisation, top-100 (query, class) pairs by
sigmoid score, boxes scaled to the original image, mask logits bilinearly upsampled to the original size and thresholded
at 0, pycocotools against the official instances_val2017.json. Also reports `segm_rescored`
(score x mean sigmoid mask probability inside the predicted mask), exactly as diag.py.

Additions: --weights, --device (cuda runs fp32 with TF32 disabled to stay close to the CPU numbers), --variant
(configs/arch_patches.py, applied before the model is built).
Usage: pcoco_eval.py --kind ours --weights X.pth --tag NAME [--res 512] [--n 5000] [--device cuda] [--variant grid96]
"""
import argparse, contextlib, io, os, sys, time

import numpy as np, torch, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["ours", "rf"], default="ours")
ap.add_argument("--weights", default=None)
ap.add_argument("--tag", required=True)
ap.add_argument("--res", type=int, default=None)
ap.add_argument("--n", type=int, default=5000)
ap.add_argument("--device", default="cuda")
ap.add_argument("--variant", default="control")
a = ap.parse_args()

P = "/scratch/sompote.you/dinov3detr"
sys.path.insert(0, f"{P}/configs")
import arch_patches5 as arch_patches

arch_patches.install(a.variant)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device(a.device)

from rfdetr import DinoV3DETRSegSmall, RFDETRSegSmall

if a.kind == "ours":
    m = DinoV3DETRSegSmall(num_classes=90, **({"resolution": a.res} if a.res else {}), pretrain_weights=a.weights, device="cpu")
else:
    m = RFDETRSegSmall(device="cpu")
net = m.model.model.eval().to(dev).float()
res = a.res or m.model.resolution
print(f"[{a.tag}] kind={a.kind} weights={a.weights} res={res} device={dev} variant={a.variant} "
      f"classes_out={net.class_embed.out_features} {arch_patches.describe(net) if a.kind == 'ours' else ''}", flush=True)

from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mu

with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(f"{P}/data/coco2017/annotations/instances_val2017.json")
ids = sorted(gt.getImgIds())[: a.n]
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
K = 100
out = {"bbox": [], "segm": [], "segm_rescored": []}
t0 = time.time()
grid_logged = False
with torch.no_grad():
    for j, iid in enumerate(ids):
        info = gt.loadImgs(iid)[0]
        im = Image.open(f"{P}/data/coco2017/val2017/" + info["file_name"]).convert("RGB")
        w, h = im.size
        x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)[None].float().to(dev) / 255
        x = (F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False) - mean) / std
        o = net(x)
        if not grid_logged:
            print(f"  pred_masks grid {tuple(o['pred_masks'].shape[-2:])}", flush=True); grid_logged = True
        prob = o["pred_logits"][0].sigmoid()
        C = prob.shape[-1]
        sc, idx = prob.flatten().topk(K)
        q, lab = idx // C, idx % C
        b = o["pred_boxes"][0][q]
        xy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        xy = (xy * torch.tensor([w, h, w, h], device=dev)).clamp(min=0); xy[:, 0::2].clamp_(max=w); xy[:, 1::2].clamp_(max=h)
        ml = o["pred_masks"][0][q].float()
        pos = ml > 0
        mq = (ml.sigmoid() * pos).flatten(1).sum(1) / pos.flatten(1).sum(1).clamp(min=1)
        full = F.interpolate(ml[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0] > 0
        rles = mu.encode(np.asfortranarray(full.permute(1, 2, 0).cpu().numpy().astype(np.uint8)))
        sc, lab, xy, mq = sc.cpu(), lab.cpu(), xy.cpu(), mq.cpu()
        for k in range(K):
            c = int(lab[k]); s = float(sc[k])
            r = {"size": rles[k]["size"], "counts": rles[k]["counts"].decode()}
            x0, y0, x1, y1 = [float(v) for v in xy[k]]
            out["bbox"].append({"image_id": iid, "category_id": c, "score": s, "bbox": [x0, y0, x1 - x0, y1 - y0]})
            out["segm"].append({"image_id": iid, "category_id": c, "score": s, "segmentation": r})
            out["segm_rescored"].append({"image_id": iid, "category_id": c, "score": s * float(mq[k]), "segmentation": r})
        if j % 500 == 499:
            print(f"  {j+1}/{len(ids)} imgs, {(time.time()-t0)/(j+1):.3f} s/img", flush=True)
valid = set(gt.getCatIds())
names = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
for key, dets in out.items():
    dets = [d for d in dets if d["category_id"] in valid]
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        E = COCOeval(gt, dt, "bbox" if key == "bbox" else "segm"); E.params.imgIds = ids
        E.evaluate(); E.accumulate(); E.summarize()
    print(f"RESULT {a.tag} res={res} n={len(ids)} {key:14s} " + " ".join(f"{n}={v:.4f}" for n, v in zip(names, E.stats[:6])) + f" AR100={E.stats[8]:.4f}", flush=True)
print(f"[{a.tag}] done in {(time.time()-t0)/60:.1f} min", flush=True)
