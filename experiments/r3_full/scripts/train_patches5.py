"""Round-3 training-side fixes (2026-12-12). No tracked repo file is edited.
Import this module at the TOP of the training script: DataLoader workers re-import the main script (forkserver) but do
not run main(), so the dataset fix must be installed at import time.

  crop fix (upstream #1792 behaviour, torchvision backend = the one our runs use): after cropping, instances whose mask
    lost all foreground are removed, and the boxes of surviving instances are recomputed as the tight box of the cropped
    mask (exclusive upper edge), instead of keeping clipped boxes that can be much larger than the visible mask.
  matcher point sampling: the Hungarian matcher samples H*W/8 points instead of H*W/16 (matcher only; the criterion's
    own ratio stays 16). 1024 -> 2048 points at 128x128.
  long EMA: a second EMA track (decay 0.99912, tau 100, one update per optimizer step) next to the repo's 0.993 track;
    saved every epoch as <out>/last_ema_long.pth ({"model": state_dict}).
  post-load init: arch_patches5.post_load_init() is called right after the training module has loaded its weights.
"""
import functools
import math

import torch

_installed: list[str] = []


def install_crop_fix():
    from rfdetr.datasets import _torchvision as tv
    if getattr(tv, "_ap5_crop", False):
        return
    orig = tv.crop

    @functools.wraps(orig)
    def crop(image, target, top, left, height, width):
        image, t = orig(image, target, top, left, height, width)
        if t is None or "masks" not in t or "boxes" not in t:
            return image, t
        m = t["masks"]
        if m.ndim != 3 or m.shape[0] == 0:
            return image, t
        mb = m.bool() if m.dtype != torch.bool else m
        fg = mb.flatten(1).any(1)
        rows, cols = mb.any(2), mb.any(1)                        # (N, H), (N, W)
        H, W = mb.shape[-2], mb.shape[-1]
        ymin = rows.float().argmax(1); ymax = H - rows.flip(1).float().argmax(1)
        xmin = cols.float().argmax(1); xmax = W - cols.flip(1).float().argmax(1)
        b = t["boxes"]
        new = torch.stack([xmin, ymin, xmax, ymax], 1).to(b.dtype if torch.is_floating_point(b) else torch.float32)
        boxes = b.clone() if hasattr(b, "clone") else b
        boxes[fg] = new[fg].to(boxes.dtype)                      # tight boxes from surviving masks (type preserved)
        t = dict(t); t["boxes"] = boxes
        if not bool(fg.all()):
            t = tv._filter_per_instance_fields(t, fg, boxes[fg])
        return image, t

    tv.crop = crop
    tv._ap5_crop = True
    _installed.append("crop_fix")


def install_matcher_ratio(r: int = 8):
    from rfdetr.models.matcher import HungarianMatcher
    oi = HungarianMatcher.__init__

    @functools.wraps(oi)
    def init(self, *a, **k):
        oi(self, *a, **k)
        self.mask_point_sample_ratio = r

    HungarianMatcher.__init__ = init
    _installed.append(f"matcher_ratio{r}")


def install_post_load_init():
    import arch_patches5
    from rfdetr.training.module_model import RFDETRModelModule
    oi = RFDETRModelModule.__init__

    @functools.wraps(oi)
    def init(self, model_config, train_config, *a, **k):
        oi(self, model_config, train_config, *a, **k)
        path = getattr(model_config, "pretrain_weights", None)
        keys = []
        if path:
            keys = list(torch.load(path, map_location="cpu", weights_only=False)["model"].keys())
        done = arch_patches5.post_load_init(self.model, keys)
        print(f"[train-patch5] post_load_init from {path}: {done or 'nothing to initialise'}", flush=True)

    RFDETRModelModule.__init__ = init
    _installed.append("post_load_init")


def install_long_ema(out_dir: str, decay: float = 0.99912, tau: float = 100.0):
    import pytorch_lightning as pl
    import rfdetr.training as rt

    class LongEMA(pl.Callback):
        def __init__(self):
            self.shadow = None; self.names = None; self.last_step = -1

        def on_fit_start(self, trainer, pl_module):
            named = [(n, p) for n, p in pl_module.model.named_parameters()]
            self.names = [n for n, _ in named]
            self.params = [p for _, p in named]
            self.shadow = [p.detach().float().clone() for p in self.params]

        @torch.no_grad()
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            gs = trainer.global_step
            if gs == self.last_step:
                return                                           # no optimizer step this micro-batch
            self.last_step = gs
            d = decay * (1.0 - math.exp(-gs / tau))
            torch._foreach_mul_(self.shadow, d)
            torch._foreach_add_(self.shadow, [p.detach().float() for p in self.params], alpha=1.0 - d)

        def on_train_epoch_end(self, trainer, pl_module):
            if trainer.global_rank != 0 or self.shadow is None:
                return
            sd = pl_module.model.state_dict()
            for n, s in zip(self.names, self.shadow):
                sd[n] = s.to(sd[n].dtype)
            torch.save({"model": {k: v.detach().cpu() for k, v in sd.items()}, "epoch": trainer.current_epoch,
                        "ema_decay": decay, "ema_tau": tau}, f"{out_dir}/last_ema_long.pth")

    ob = rt.build_trainer

    @functools.wraps(ob)
    def build(*a, **k):
        t = ob(*a, **k)
        t.callbacks.append(LongEMA())
        return t

    rt.build_trainer = build
    _installed.append(f"long_ema{decay}")


install_crop_fix()   # at import: also active in DataLoader workers
