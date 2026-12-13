"""Architecture redesign variants for DinoV3DETRSegSmall (2026-12-10), applied in-process at CLASS level before any
model is built, so the training model, its EMA deepcopy and inference copies all match. No tracked repo file is edited.
See ARCH_REDESIGN_FROM_RESULTS.md for the evidence behind each variant.

Variants (combine with '+', e.g. "tapnorm+lora16+detailfast+lateglobal"):
  tapnorm    Per-tap conditioning of the encoder taps. Today every tap (after blocks 3, 6, 9, 12) goes through the ONE
             final DINOv3 LayerNorm, and taps 3/6/9 are dominated by a few outlier channels (diag D4). Each tap gets a
             learnable per-channel pre-scale s_t (init 1) and an affine delta (a_t, b_t init 0):
             tap_t = norm(h * s_t) * (1 + a_t) + b_t. Exact identity at init. +4*3*384 params.
  lora16     Low-rank residual adapters (rank 16, alpha 16) on every Linear inside the 12 encoder blocks (q/k/v/o
             projections and both MLP linears). B is zero-initialised (exact identity at init); the base weights stay
             trainable as before. The adapters get the TOP encoder LR (no layer decay), which addresses the measured
             under-adaptation of the lower blocks (diag D2). merge_lora(net) folds them into the weights for export,
             so deployed latency is unchanged.
  detail     A slim conv stem on the input pixels (stride 2-4-8-16, 32/64/128/256 ch, LayerNorm+GELU). Its stride-16
             output is added to the projector output P4 (feeds decoder, two-stage head and mask head); its stride-4
             output is added to the mask-head features before the mask logits. Both injections go through
             zero-initialised 1x1 convs (exact identity at init, 'zero-conv').
  detailfast `detail` + the mask head's 4 depthwise blocks run at image/8 instead of image/4; the stride-4 detail is
             added after a bilinear 2x upsample, and mask logits stay at image/4. Cuts the mask-head block cost ~4x.
             (Not identical at init: the blocks see a coarser map.)
  lateglobal encoder blocks 10-11 global: windowed = [0,1,2,4,5,7,8] (measured +0.22 mask / +0.24 box in 3 epochs)
  allglobal  every encoder block global (no windows), as RF-DETR-Seg-N does.
"""
import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_CUR: dict = {}
_installed: list[str] = []


# ---------------------------------------------------------------- attention schedule
def _install_windows(windowed, flag):
    from rfdetr.models.backbone import dinov3
    cls = dinov3.DinoV3
    if getattr(cls, "_ap2_windows", None):
        raise RuntimeError(f"window schedule already patched: {cls._ap2_windows}")
    orig = cls.__init__

    @functools.wraps(orig)
    def init(self, *a, **k):
        orig(self, *a, **k)
        self.window_block_indexes = set(windowed) if self.num_windows > 1 else set()

    cls.__init__ = init
    cls._ap2_windows = flag
    _installed.append(flag)


# ---------------------------------------------------------------- tapnorm
def install_tapnorm():
    from rfdetr.models.backbone import dinov3
    cls = dinov3.DinoV3
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def init(self, *a, **k):
        orig_init(self, *a, **k)
        c = self._out_feature_channels[0]
        n = len(self.out_feature_indexes)
        self.tapnorm_scale = nn.Parameter(torch.ones(n, c))
        self.tapnorm_weight = nn.Parameter(torch.zeros(n, c))
        self.tapnorm_bias = nn.Parameter(torch.zeros(n, c))

    def forward(self, x):  # copy of DinoV3.forward with per-tap conditioning
        block_size = self.patch_size * self.num_windows
        assert x.shape[2] % block_size == 0 and x.shape[3] % block_size == 0
        b = x.shape[0]
        h, w = x.shape[2] // self.patch_size, x.shape[3] // self.patch_size
        x = x.to(self.model.embeddings.patch_embeddings.weight.dtype)
        rope = self.model.rope_embeddings(x)
        windowed_rope = None
        if self.window_block_indexes:
            windowed_rope = (self._window_rope(rope[0], b, h, w), self._window_rope(rope[1], b, h, w))
        hidden = self.model.embeddings(x)
        feats = []
        last = self.out_feature_indexes[-1]
        t = 0
        for i, layer in enumerate(self.blocks[:last]):
            if i in self.window_block_indexes:
                hidden = self._window_partition(hidden, h, w)
                hidden = self._run_layer(layer, hidden, windowed_rope)
                hidden = self._window_merge(hidden, b, h, w)
            else:
                hidden = self._run_layer(layer, hidden, rope)
            if i + 1 in self.out_feature_indexes:
                hp = hidden[:, self.num_prefix_tokens:] * self.tapnorm_scale[t].to(hidden.dtype)
                patches = self.model.norm(hp)
                patches = patches * (1 + self.tapnorm_weight[t].to(patches.dtype)) + self.tapnorm_bias[t].to(patches.dtype)
                feats.append(patches.transpose(1, 2).reshape(b, -1, h, w).contiguous())
                t += 1
        return feats

    cls.__init__ = init
    cls.forward = forward
    _installed.append("tapnorm")


# ---------------------------------------------------------------- lora16
class LoRALinear(nn.Linear):
    """nn.Linear + zero-initialised low-rank residual. Keeps the base `weight`/`bias` keys, adds `lora_A`/`lora_B`."""

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        if getattr(self, "lora_merged", False):
            return out
        return out + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.lora_scale


def _add_lora(lin: nn.Linear, r: int, alpha: float):
    lin.__class__ = LoRALinear
    lin.lora_A = nn.Parameter(torch.empty(r, lin.in_features))
    nn.init.kaiming_uniform_(lin.lora_A, a=math.sqrt(5))
    lin.lora_B = nn.Parameter(torch.zeros(lin.out_features, r))
    lin.lora_scale = alpha / r
    lin.lora_merged = False


def install_lora(r=16, alpha=16.0):
    from rfdetr.models.backbone import backbone as bb
    from rfdetr.models.backbone import dinov3
    cls = dinov3.DinoV3
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def init(self, *a, **k):
        orig_init(self, *a, **k)
        n = 0
        for layer in self.blocks:
            for name, mod in list(layer.named_modules()):
                if type(mod) is nn.Linear:
                    _add_lora(mod, r, alpha); n += 1
        self._lora_count = n

    cls.__init__ = init
    # adapters get the top encoder LR (no layer decay); everything else unchanged
    orig_rate = bb.get_dinov2_lr_decay_rate

    def rate(name, lr_decay_rate=1.0, num_layers=12):
        if ".lora_" in name:
            return 1.0
        return orig_rate(name, lr_decay_rate=lr_decay_rate, num_layers=num_layers)

    bb.get_dinov2_lr_decay_rate = rate
    _installed.append(f"lora{r}")


@torch.no_grad()
def merge_lora(net):
    """Fold every LoRA residual into its base weight (for export / latency). Returns the number merged."""
    n = 0
    for m in net.modules():
        if isinstance(m, LoRALinear) and not m.lora_merged:
            m.weight += (m.lora_B @ m.lora_A) * m.lora_scale
            m.lora_merged = True; n += 1
    return n


# ---------------------------------------------------------------- detail stem
def _ln2d(c):
    from rfdetr.models.backbone.projector import LayerNorm
    return LayerNorm(c)


class DetailStem(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        chs = [3, 32, 64, 128, 256]
        self.stages = nn.ModuleList(
            nn.Sequential(nn.Conv2d(chs[i], chs[i + 1], 3, stride=2, padding=1, bias=False), _ln2d(chs[i + 1]), nn.GELU())
            for i in range(4))
        self.to_mask = nn.Conv2d(64, out_dim, 1)    # stride-4 detail -> mask features (zero-conv)
        self.to_p4 = nn.Conv2d(256, out_dim, 1)     # stride-16 detail -> P4 (zero-conv)
        for c in (self.to_mask, self.to_p4):
            nn.init.zeros_(c.weight); nn.init.zeros_(c.bias)

    def forward(self, img):
        x = img
        outs = []
        for s in self.stages:
            x = s(x); outs.append(x)
        return self.to_mask(outs[1]), self.to_p4(outs[3])


def install_detail(fast=False):
    from rfdetr.models import lwdetr as L
    from rfdetr.models.backbone.projector import MultiScaleProjector
    from rfdetr.models.heads.segmentation import SegmentationHead
    from rfdetr.utilities.tensors import NestedTensor, nested_tensor_from_tensor_list

    if getattr(L.LWDETR, "_ap2_detail", False):
        return
    orig_init, orig_fwd, orig_exp = L.LWDETR.__init__, L.LWDETR.forward, L.LWDETR.forward_export

    @functools.wraps(orig_init)
    def init(self, *a, **k):
        orig_init(self, *a, **k)
        self.detail_stem = DetailStem(256)

    @functools.wraps(orig_fwd)
    def fwd(self, samples, targets=None):
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)
        _CUR["s4"], _CUR["s16"] = self.detail_stem(samples.tensors)
        try:
            return orig_fwd(self, samples, targets)
        finally:
            _CUR.clear()

    @functools.wraps(orig_exp)
    def exp(self, tensors):
        _CUR["s4"], _CUR["s16"] = self.detail_stem(tensors)
        try:
            return orig_exp(self, tensors)
        finally:
            _CUR.clear()

    L.LWDETR.__init__, L.LWDETR.forward, L.LWDETR.forward_export = init, fwd, exp
    L.LWDETR._ap2_detail = True

    orig_proj = MultiScaleProjector.forward

    @functools.wraps(orig_proj)
    def proj(self, x):
        out = orig_proj(self, x)
        s16 = _CUR.pop("s16", None)
        if s16 is not None:
            out = list(out)
            p4 = out[0]
            if s16.shape[-2:] != p4.shape[-2:]:
                s16 = F.interpolate(s16, size=p4.shape[-2:], mode="bilinear", align_corners=False)
            out[0] = p4 + s16.to(p4.dtype)
        return out

    MultiScaleProjector.forward = proj

    def _detail(sf, size):
        s4 = _CUR.get("s4")
        if sf.shape[-2:] != size:
            sf = F.interpolate(sf, size=size, mode="bilinear", align_corners=False)
        if s4 is not None:
            if s4.shape[-2:] != size:
                s4 = F.interpolate(s4, size=size, mode="bilinear", align_corners=False)
            sf = sf + s4.to(sf.dtype)
        return sf

    def _sizes(self, image_size):
        final = (image_size[0] // self.downsample_ratio, image_size[1] // self.downsample_ratio)
        blocks = (image_size[0] // (2 * self.downsample_ratio), image_size[1] // (2 * self.downsample_ratio)) if fast else final
        return final, blocks

    def forward(self, spatial_features, query_features, image_size, skip_blocks=False):
        final, bsz = _sizes(self, image_size)
        sf = F.interpolate(spatial_features, size=bsz, mode="bilinear", align_corners=False)
        out = []
        if not skip_blocks:
            for block, qf in zip(self.blocks, query_features):
                sf = block(sf)
                p = self.spatial_features_proj(_detail(sf, final))
                q = self.query_features_proj(self.query_features_block(qf))
                out.append(torch.einsum("bchw,bnc->bnhw", p, q) + self.bias)
        else:
            p = self.spatial_features_proj(_detail(sf, final))
            q = self.query_features_proj(self.query_features_block(query_features[0]))
            out.append(torch.einsum("bchw,bnc->bnhw", p, q) + self.bias)
        return out

    def sparse_forward(self, spatial_features, query_features, image_size, skip_blocks=False):
        final, bsz = _sizes(self, image_size)
        sf = F.interpolate(spatial_features, size=bsz, mode="bilinear", align_corners=False)
        out = []
        if not skip_blocks:
            for block, qf in zip(self.blocks, query_features):
                sf = block(sf)
                out.append({"spatial_features": self.spatial_features_proj(_detail(sf, final)),
                            "query_features": self.query_features_proj(self.query_features_block(qf)), "bias": self.bias})
        else:
            out.append({"spatial_features": self.spatial_features_proj(_detail(sf, final)),
                        "query_features": self.query_features_proj(self.query_features_block(query_features[0])),
                        "bias": self.bias})
        return out

    def forward_export(self, spatial_features, query_features, image_size, skip_blocks=False):
        final, bsz = _sizes(self, image_size)
        sf = F.interpolate(spatial_features, size=bsz, mode="bilinear", align_corners=False)
        if not skip_blocks:
            for block in self.blocks:
                sf = block(sf)
        p = self.spatial_features_proj(_detail(sf, final))
        q = self.query_features_proj(self.query_features_block(query_features[0]))
        b, n = q.shape[:2]
        h, w = p.shape[-2:]
        return [torch.matmul(q, p.flatten(2)).view(b, n, h, w) + self.bias]

    SegmentationHead.forward = forward
    SegmentationHead.sparse_forward = sparse_forward
    SegmentationHead.forward_export = forward_export
    _installed.append("detailfast" if fast else "detail")


def install(variant: str) -> None:
    parts = [v for v in variant.split("+") if v and v != "control"]
    if "detail" in parts and "detailfast" in parts:
        raise ValueError("choose detail or detailfast")
    for v in parts:
        if v == "tapnorm": install_tapnorm()
        elif v.startswith("lora"): install_lora(int(v[4:] or 16), float(v[4:] or 16))
        elif v == "detail": install_detail(fast=False)
        elif v == "detailfast": install_detail(fast=True)
        elif v == "lateglobal": _install_windows([0, 1, 2, 4, 5, 7, 8], "lateglobal")
        elif v == "allglobal": _install_windows([], "allglobal")
        else: raise ValueError(f"unknown variant {v}")
    print(f"[arch-patch2] installed: {_installed}", flush=True)


def describe(net) -> str:
    enc = net.backbone[0].encoder
    new = sum(p.numel() for n, p in net.named_parameters() if any(s in n for s in ("tapnorm_", "lora_", "detail_stem")))
    return (f"windowed={sorted(enc.window_block_indexes)} lora_linears={getattr(enc, '_lora_count', 0)} "
            f"new_params={new} patches={_installed}")
