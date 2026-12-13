"""Proposal A (2026-12-11): 512 px / patch 16 / 32x32 tokens, speed from a cheaper mask head.
Class-level in-process patches; no tracked repo file is edited. See ARCH_REDESIGN_PROPOSAL_A.md. Combine with '+'.

  lite2    Mask head: 2 depthwise blocks at stride 8 (64x64 @512) instead of 4 at stride 4. Decoder layers 3-4 reuse the
           2nd block's output, so every decoder layer keeps a mask output (aux losses unchanged). The 2 blocks start
           from the trained blocks 0-1. Pixel embedding = 64-ch 1x1 projection at stride 8, bilinear x2 to stride 4
           (a 1x1 conv commutes with bilinear upsampling), dot product with 64-ch query embeddings at 128x128.
           The 64-ch projections start from a rank-64 truncated SVD of the trained 256-ch pair (lazy, after the
           checkpoint has loaded): f.(Ws^T Wq) q ~ (P f).(Q q). Biases start at 0.
  sta      DEIMv2-style spatial tuning adapter: conv stem 3->16 (s2) ->16 (s4) ->32 (s8) ->64 (s16), LayerNorm+GELU.
           s4 (16 ch) -> zero-init 1x1 -> added to the stride-4 pixel embedding (needs lite2);
           s16 (64 ch) -> zero-init 1x1 -> added to P4 (decoder, two-stage head, mask head).
  tapln    Per-tap LayerNorm: the encoder emits raw taps 3/6/9/12; the projector applies its own LayerNorm per tap,
           initialised from the trained final norm on the first forward (identical function at init). The LNs live in
           the projector, so they train at the head LR (not the layer-decayed encoder LR).
  lateglobal  encoder blocks 10-11 global (windowed = [0,1,2,4,5,7,8]).
  fastrope exact-math DINOv3 attention (from arch_patches3).
  cl       Inference-only runtime trick: DepthwiseConvBlock in channels-last memory with cuDNN depthwise conv (the repo
           disables cuDNN for that conv, for T4/P100, issue #731). Training path unchanged. Applies to RF-DETR-Seg-S's
           identical block too, so time Seg-S with it as well.
"""
import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_CUR: dict = {}
_installed: list[str] = []


# ------------------------------------------------------------------------------------------ STA stem
def _ln2d(c):
    from rfdetr.models.backbone.projector import LayerNorm
    return LayerNorm(c)


class STAStem(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1, bias=False), _ln2d(o), nn.GELU())
        self.s2, self.s4, self.s8, self.s16 = blk(3, 16), blk(16, 16), blk(16, 32), blk(32, 64)
        self.to_p4 = nn.Conv2d(64, out_dim, 1)
        nn.init.zeros_(self.to_p4.weight); nn.init.zeros_(self.to_p4.bias)

    def forward(self, img):
        x4 = self.s4(self.s2(img))
        x16 = self.s16(self.s8(x4))
        return x4, self.to_p4(x16)


def install_sta():
    from rfdetr.models import lwdetr as L
    from rfdetr.models.backbone.projector import MultiScaleProjector
    from rfdetr.utilities.tensors import NestedTensor, nested_tensor_from_tensor_list
    oi, of, oe = L.LWDETR.__init__, L.LWDETR.forward, L.LWDETR.forward_export

    @functools.wraps(oi)
    def init(self, *a, **k):
        oi(self, *a, **k); self.sta_stem = STAStem(256)

    @functools.wraps(of)
    def fwd(self, samples, targets=None):
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)
        _CUR["s4"], _CUR["s16"] = self.sta_stem(samples.tensors)
        try:
            return of(self, samples, targets)
        finally:
            _CUR.pop("s4", None); _CUR.pop("s16", None)

    @functools.wraps(oe)
    def exp(self, tensors):
        _CUR["s4"], _CUR["s16"] = self.sta_stem(tensors)
        try:
            return oe(self, tensors)
        finally:
            _CUR.pop("s4", None); _CUR.pop("s16", None)

    L.LWDETR.__init__, L.LWDETR.forward, L.LWDETR.forward_export = init, fwd, exp
    op = MultiScaleProjector.forward

    @functools.wraps(op)
    def proj(self, x):
        out = op(self, x)
        s16 = _CUR.pop("s16", None)
        if s16 is not None:
            out = list(out)
            if s16.shape[-2:] != out[0].shape[-2:]:
                s16 = F.interpolate(s16, size=out[0].shape[-2:], mode="bilinear", align_corners=False)
            out[0] = out[0] + s16.to(out[0].dtype)
        return out

    MultiScaleProjector.forward = proj
    _installed.append("sta")


# ------------------------------------------------------------------------------------------ lite mask head
def install_lite(nblocks=2, emb=64):
    from rfdetr.models.heads.segmentation import SegmentationHead
    oi = SegmentationHead.__init__

    @functools.wraps(oi)
    def init(self, in_dim, num_blocks, *a, **k):
        oi(self, in_dim, num_blocks, *a, **k)
        self.blocks = nn.ModuleList(list(self.blocks)[:nblocks])
        self.pix_proj = nn.Conv2d(in_dim, emb, 1)
        self.q_proj64 = nn.Linear(in_dim, emb)
        self.detail_in = nn.Conv2d(16, emb, 1)
        nn.init.zeros_(self.detail_in.weight); nn.init.zeros_(self.detail_in.bias)
        self.register_buffer("lite_initialised", torch.zeros((), dtype=torch.uint8))

    @torch.no_grad()
    def lazy_init(self):
        if int(self.lite_initialised) == 1:
            return
        # float64 with autocast off: under bf16 autocast the matmul would be bf16, and CUDA SVD has no bf16 kernel
        with torch.autocast(device_type=self.pix_proj.weight.device.type, enabled=False):
            Ws = self.spatial_features_proj.weight.view(self.spatial_features_proj.out_channels, -1).double()  # (c, in)
            Wq = self.query_features_proj.weight.double()                                                         # (c, in)
            U, S, Vh = torch.linalg.svd(Ws.T @ Wq)            # A = Ws^T Wq, (in, in)
        k = self.pix_proj.out_channels
        r = S[:k].sqrt()
        self.pix_proj.weight.copy_((U[:, :k] * r).T.reshape_as(self.pix_proj.weight).to(self.pix_proj.weight.dtype))
        self.q_proj64.weight.copy_((Vh[:k].T * r).T.to(self.q_proj64.weight.dtype))
        self.pix_proj.bias.zero_(); self.q_proj64.bias.zero_()
        self.lite_initialised.fill_(1)

    def _pix(self, sf8, final):
        p = self.pix_proj(sf8)
        p = F.interpolate(p, size=final, mode="bilinear", align_corners=False)
        s4 = _CUR.get("s4")
        if s4 is not None:
            if s4.shape[-2:] != final:
                s4 = F.interpolate(s4, size=final, mode="bilinear", align_corners=False)
            p = p + self.detail_in(s4.to(p.dtype))
        return p

    def _run(self, spatial_features, query_features, image_size, skip_blocks):
        lazy_init(self)
        final = (image_size[0] // self.downsample_ratio, image_size[1] // self.downsample_ratio)
        s8 = (final[0] // 2, final[1] // 2)
        sf = F.interpolate(spatial_features, size=s8, mode="bilinear", align_corners=False)
        pix, qs = [], []
        if not skip_blocks:
            feats = []
            for blk in self.blocks:
                sf = blk(sf); feats.append(sf)
            cache = {}
            for i, qf in enumerate(query_features):
                j = min(i, len(feats) - 1)
                if j not in cache:
                    cache[j] = self._pix(feats[j], final)
                pix.append(cache[j]); qs.append(self.q_proj64(self.query_features_block(qf)))
        else:
            pix.append(self._pix(sf, final)); qs.append(self.q_proj64(self.query_features_block(query_features[0])))
        return pix, qs

    def forward(self, spatial_features, query_features, image_size, skip_blocks=False):
        pix, qs = _run(self, spatial_features, query_features, image_size, skip_blocks)
        return [torch.einsum("bchw,bnc->bnhw", p, q) + self.bias for p, q in zip(pix, qs)]

    def sparse_forward(self, spatial_features, query_features, image_size, skip_blocks=False):
        pix, qs = _run(self, spatial_features, query_features, image_size, skip_blocks)
        return [{"spatial_features": p, "query_features": q, "bias": self.bias} for p, q in zip(pix, qs)]

    def forward_export(self, spatial_features, query_features, image_size, skip_blocks=False):
        lazy_init(self)
        final = (image_size[0] // self.downsample_ratio, image_size[1] // self.downsample_ratio)
        sf = F.interpolate(spatial_features, size=(final[0] // 2, final[1] // 2), mode="bilinear", align_corners=False)
        if not skip_blocks:
            for blk in self.blocks:
                sf = blk(sf)
        p = self._pix(sf, final)
        q = self.q_proj64(self.query_features_block(query_features[0]))
        b, n = q.shape[:2]
        return [torch.matmul(q, p.flatten(2)).view(b, n, *p.shape[-2:]) + self.bias]

    SegmentationHead.__init__ = init
    SegmentationHead._pix = _pix
    SegmentationHead.forward = forward
    SegmentationHead.sparse_forward = sparse_forward
    SegmentationHead.forward_export = forward_export
    _installed.append(f"lite{nblocks}")


# ------------------------------------------------------------------------------------------ per-tap LayerNorm
def install_tapln():
    from rfdetr.models.backbone import dinov3
    from rfdetr.models.backbone.projector import MultiScaleProjector
    cls = dinov3.DinoV3
    oi, of = cls.__init__, cls.forward

    @functools.wraps(oi)
    def init(self, *a, **k):
        oi(self, *a, **k); self._ap4_rawtaps = True

    def forward(self, x):  # DinoV3.forward with raw (un-normed) taps when _ap4_rawtaps
        if not getattr(self, "_ap4_rawtaps", False):
            return of(self, x)
        _CUR["enc_norm"] = self.model.norm
        saved = self.model.norm
        try:
            self.model.norm = nn.Identity()  # the taps leave the encoder un-normed; the projector normalises them
            return of(self, x)
        finally:
            self.model.norm = saved

    cls.__init__, cls.forward = init, forward
    opi, opf = MultiScaleProjector.__init__, MultiScaleProjector.forward

    @functools.wraps(opi)
    def pinit(self, in_channels, *a, **k):
        opi(self, in_channels, *a, **k)
        self.tap_ln = nn.ModuleList(nn.LayerNorm(c, eps=1e-5) for c in in_channels)
        self.register_buffer("tap_ln_initialised", torch.zeros((), dtype=torch.uint8))

    @functools.wraps(opf)
    def pfwd(self, x):
        if not hasattr(self, "tap_ln") or len(x) != len(self.tap_ln):
            return opf(self, x)
        if int(self.tap_ln_initialised) == 0 and "enc_norm" in _CUR:
            with torch.no_grad():
                for ln in self.tap_ln:
                    ln.weight.copy_(_CUR["enc_norm"].weight); ln.bias.copy_(_CUR["enc_norm"].bias)
                    ln.eps = _CUR["enc_norm"].eps
            self.tap_ln_initialised.fill_(1)
        x = [ln(t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) for ln, t in zip(self.tap_ln, x)]
        return opf(self, x)

    MultiScaleProjector.__init__, MultiScaleProjector.forward = pinit, pfwd
    _installed.append("tapln")


# ------------------------------------------------------------------------------------------ runtime trick: channels-last + cuDNN dw
def install_cl():
    from rfdetr.models.heads.segmentation import DepthwiseConvBlock
    of = DepthwiseConvBlock.forward

    @functools.wraps(of)
    def forward(self, x):
        if self.training or not x.is_cuda:
            return of(self, x)
        inp = x.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(inp, self.dwconv.weight, self.dwconv.bias, padding=1, groups=self.dwconv.groups)
        t = y.permute(0, 2, 3, 1)                       # NHWC view, no copy for channels-last memory
        t = self.act(self.pwconv1(self.norm(t)))
        if self.gamma is not None:
            t = self.gamma * t
        return t.permute(0, 3, 1, 2) + inp

    DepthwiseConvBlock.forward = forward
    _installed.append("cl")


def _install_windows(windowed, flag):
    from rfdetr.models.backbone import dinov3
    cls = dinov3.DinoV3
    oi = cls.__init__

    @functools.wraps(oi)
    def init(self, *a, **k):
        oi(self, *a, **k)
        self.window_block_indexes = set(windowed) if self.num_windows > 1 else set()

    cls.__init__ = init
    _installed.append(flag)


def install(variant: str) -> None:
    parts = [v for v in variant.split("+") if v and v != "control"]
    if "sta" in parts and not any(p.startswith("lite") for p in parts):
        raise ValueError("sta needs lite2 (the stride-4 detail feeds the 64-ch pixel embedding)")
    for v in parts:
        if v.startswith("lite"): install_lite(int(v[4:] or 2))
        elif v == "sta": install_sta()
        elif v == "tapln": install_tapln()
        elif v == "lateglobal": _install_windows([0, 1, 2, 4, 5, 7, 8], "lateglobal")
        elif v == "fastrope":
            import arch_patches3; arch_patches3.install_fastrope(); _installed.append("fastrope")
        elif v == "cl": install_cl()
        else: raise ValueError(f"unknown variant {v}")
    print(f"[arch-patch4] installed: {_installed}", flush=True)


def describe(net) -> str:
    enc = net.backbone[0].encoder
    sh = net.segmentation_head
    new = sum(p.numel() for n, p in net.named_parameters() if any(s in n for s in ("sta_stem", "pix_proj", "q_proj64", "detail_in", "tap_ln")))
    return (f"windowed={sorted(enc.window_block_indexes)} mask_blocks={len(sh.blocks)} rawtaps={getattr(enc, '_ap4_rawtaps', False)} "
            f"new_params={new} patches={_installed}")
