"""Round 3 (2026-12-12): Proposal A cleanup + full-rank coarse mask head. Class-level in-process patches; no tracked repo
file is edited. Combine with '+'. See ARCH_REDESIGN_ROUND3.md.

  b1       Mask head: the 4 trained depthwise blocks run at stride 8 (64x64 @512), one block per decoder layer as in the
           original. Full 256-d query-pixel interaction with the ORIGINAL projections and biases. Inference folds the spatial
           projection onto the queries: (W_s f + b_s).u = f.(W_s^T u) + b_s.u, computed at 64x64, then the 100 logit maps
           are bilinearly upsampled to 128x128 (exact: bilinear interpolation is linear and preserves constants).
           Training keeps the unfolded form (projected features upsampled to stride 4) so the criterion is unchanged.
  detail   (needs b1 + sta) STA stride-4 detail d4 (16 ch) -> zero-init 1x1 to 256 added to the pixel embedding;
           folded at inference as d4.(W_d^T u) + b_d.u.
  rfC      (needs b1) narrow nonlinear stride-4 refinement: g = DWBlock_C(up2(1x1(f8)) [+ 1x1(d4)]), contribution g.(W_g u)
           with W_g zero-initialised (identical function at init). C = channels, e.g. rf64.
  sta      DEIMv2-style stem, as in arch_patches4 (s4 -> mask detail, s16 -> P4, zero-init fusions).
  tapln5   per-tap LayerNorm applied in token space inside the encoder (no NCHW permutes); eps taken from the encoder
           norm at construction; LR pinned to the head LR, no weight decay; initialised from the final norm after the
           checkpoint has loaded (post_load_init), only if the checkpoint does not already contain it.
  wincache encoder forward with patch tokens kept in window-major order from embedding to the taps (global attention uses
           RoPE permuted to the same order), cached global/window RoPE per (b, h, w, device, dtype), and prefix (CLS +
           registers) averaged across windows in place after every windowed block, which is what partition/merge did.
  g2581    global attention blocks [2, 5, 8, 11] (windowed [0,1,3,4,6,7,9,10]); every tap follows a global block.
  lateglobal  windowed [0,1,2,4,5,7,8] (Proposal A).
  fastrope exact-math DINOv3 attention (arch_patches3).
  cudnn    depthwise convs use cuDNN (self.dwconv) for training and inference, as upstream does for sm>=8.0.
  cl       inference only: channels-last memory in DepthwiseConvBlock (with cuDNN). Apply to Seg-S too when timing.
"""
import functools

import torch
import torch.nn as nn
import torch.nn.functional as F

_installed: list[str] = []
_CFG = {"detail": False, "refine": 0, "tapln": False}


def _cur():
    import arch_patches4
    return arch_patches4._CUR


# ------------------------------------------------------------------------------------------------ depthwise runtime
def install_cudnn():
    from rfdetr.models.heads.segmentation import DepthwiseConvBlock
    def dw(self, x):
        return self.dwconv(x)
    DepthwiseConvBlock._depthwise_conv = dw
    _installed.append("cudnn")


def install_cl():
    import arch_patches4
    arch_patches4.install_cl(); _installed.append("cl")


# ------------------------------------------------------------------------------------------------ encoder
def _install_encoder(windowed):
    from rfdetr.models.backbone import dinov3
    cls = dinov3.DinoV3
    if getattr(cls, "_ap5_enc", False):
        if windowed is not None:
            cls._ap5_windowed = windowed
        return
    cls._ap5_enc = True
    cls._ap5_windowed = windowed
    oi = cls.__init__

    @functools.wraps(oi)
    def init(self, *a, **k):
        oi(self, *a, **k)
        if cls._ap5_windowed is not None:
            self.window_block_indexes = set(cls._ap5_windowed) if self.num_windows > 1 else set()
        if _CFG["tapln"]:
            c, n, eps = self._out_feature_channels[0], len(self.out_feature_indexes), self.model.norm.eps
            self.tap_ln = nn.ModuleList(nn.LayerNorm(c, eps=eps) for _ in range(n))
            with torch.no_grad():
                for ln in self.tap_ln:
                    ln.weight.copy_(self.model.norm.weight); ln.bias.copy_(self.model.norm.bias)
        self._ap5_cache = {}

    def _geom(self, b, h, w, dev, dt, rope):
        key = (b, h, w, str(dev), dt)
        c = self._ap5_cache.get(key)
        if c is None:
            n = self.num_windows
            idx = torch.arange(h * w, device=dev).view(n, h // n, n, w // n).permute(0, 2, 1, 3).reshape(-1)  # wm -> raster
            inv = torch.empty_like(idx); inv[idx] = torch.arange(h * w, device=dev)
            g = (rope[0][idx], rope[1][idx])                                   # global RoPE in window-major order
            nw = n * n
            wr = tuple(t.view(nw, 1, (h * w) // nw, t.shape[-1]).repeat(b, 1, 1, 1) for t in g)
            c = self._ap5_cache[key] = (idx, inv, g, wr)
            if len(self._ap5_cache) > 32: self._ap5_cache.clear()
        return c

    def forward(self, x):
        bs = self.patch_size * self.num_windows
        assert x.shape[2] % bs == 0 and x.shape[3] % bs == 0, (x.shape, bs)
        b = x.shape[0]
        h, w = x.shape[2] // self.patch_size, x.shape[3] // self.patch_size
        x = x.to(self.model.embeddings.patch_embeddings.weight.dtype)
        P = self.num_prefix_tokens
        n = self.num_windows; nw = n * n; hw = h * w
        last = self.out_feature_indexes[-1]
        win = self.window_block_indexes
        key = (b, h, w, str(x.device), x.dtype)
        rope = self.model.rope_embeddings(x) if key not in self._ap5_cache else None
        if win:
            idx, inv, grope, wrope = _geom(self, b, h, w, x.device, x.dtype, rope if rope is not None else self.model.rope_embeddings(x))
        else:
            idx = inv = None; grope = rope if rope is not None else self.model.rope_embeddings(x); wrope = None
        hidden = self.model.embeddings(x)                                     # (b, P+hw, C), raster
        if win:
            hidden = torch.cat([hidden[:, :P], hidden[:, P:][:, idx]], 1)     # patches -> window-major, once
        state = "G"
        feats, t = [], 0
        for i, layer in enumerate(self.blocks[:last]):
            if i in win:
                if state == "G":
                    pre = hidden[:, :P].repeat_interleave(nw, 0)
                    hidden = torch.cat([pre, hidden[:, P:].reshape(b * nw, hw // nw, -1)], 1); state = "W"
                hidden = self._run_layer(layer, hidden, wrope)
                pre = hidden[:, :P].reshape(b, nw, P, -1).mean(1)              # average prefix copies (as merge did)
                hidden = torch.cat([pre.repeat_interleave(nw, 0), hidden[:, P:]], 1) if self.training else \
                    hidden.index_copy_(1, torch.arange(P, device=hidden.device), pre.repeat_interleave(nw, 0))
            else:
                if state == "W":
                    pre = hidden[:, :P].reshape(b, nw, P, -1)[:, 0]               # copies are equal after averaging
                    hidden = torch.cat([pre, hidden[:, P:].reshape(b, hw, -1)], 1); state = "G"
                hidden = self._run_layer(layer, hidden, grope)
            if (i + 1) in self.out_feature_indexes:
                pt = hidden[:, P:].reshape(b, hw, -1) if state == "W" else hidden[:, P:]
                pt = self.tap_ln[t](pt) if _CFG["tapln"] else self.model.norm(pt)
                if inv is not None:
                    pt = pt[:, inv]
                feats.append(pt.transpose(1, 2).reshape(b, -1, h, w).contiguous()); t += 1
        return feats

    cls.__init__, cls.forward = init, forward


def install_tapln5():
    _CFG["tapln"] = True
    _install_encoder(None)
    from rfdetr.models.backbone import backbone as bb
    og = bb.Backbone.get_named_param_lr_pairs

    @functools.wraps(og)
    def pairs(self, args, prefix="backbone.0"):
        d = og(self, args, prefix)
        for n_, v in d.items():
            if ".tap_ln." in n_:
                v["lr"] = args.lr; v["weight_decay"] = 0.0
        return d

    bb.Backbone.get_named_param_lr_pairs = pairs
    _installed.append("tapln5")


@torch.no_grad()
def post_load_init(net, ckpt_keys) -> list[str]:
    """Initialise new modules that the loaded checkpoint did not contain. Returns what was initialised."""
    done = []
    enc = net.backbone[0].encoder
    if hasattr(enc, "tap_ln") and not any(".tap_ln." in k for k in ckpt_keys):
        for ln in enc.tap_ln:
            ln.weight.copy_(enc.model.norm.weight); ln.bias.copy_(enc.model.norm.bias); ln.eps = enc.model.norm.eps
        done.append("tap_ln<-final norm")
    return done


# ------------------------------------------------------------------------------------------------ mask head
def install_b1():
    from rfdetr.models.heads.segmentation import DepthwiseConvBlock, SegmentationHead
    oi = SegmentationHead.__init__

    @functools.wraps(oi)
    def init(self, in_dim, num_blocks, *a, **k):
        oi(self, in_dim, num_blocks, *a, **k)
        d = self.interaction_dim
        if _CFG["detail"]:
            self.detail_proj = nn.Conv2d(16, d, 1)
            nn.init.zeros_(self.detail_proj.weight); nn.init.zeros_(self.detail_proj.bias)
        C = _CFG["refine"]
        if C:
            self.refine_in = nn.Conv2d(in_dim, C, 1)
            if _CFG["detail"]:
                self.refine_d = nn.Conv2d(16, C, 1)
            self.refine_block = DepthwiseConvBlock(C)
            self.refine_q = nn.Linear(d, C, bias=False)
            nn.init.zeros_(self.refine_q.weight)

    def _d4(self, final):
        if not _CFG["detail"]:
            return None
        d4 = _cur().get("s4")
        if d4 is not None and d4.shape[-2:] != final:
            d4 = F.interpolate(d4, size=final, mode="bilinear", align_corners=False)
        return d4

    def _refine(self, f8, final, d4):
        z = F.interpolate(self.refine_in(f8), size=final, mode="bilinear", align_corners=False)
        if d4 is not None and hasattr(self, "refine_d"):
            z = z + self.refine_d(d4.to(z.dtype))
        return self.refine_block(z)

    def _blocks(self, spatial_features, image_size, skip_blocks):
        final = (image_size[0] // self.downsample_ratio, image_size[1] // self.downsample_ratio)
        sf = F.interpolate(spatial_features, size=(final[0] // 2, final[1] // 2), mode="bilinear", align_corners=False)
        if skip_blocks:
            return [sf], final
        outs = []
        for blk in self.blocks:
            sf = blk(sf); outs.append(sf)
        return outs, final

    def _u(self, qf):
        return self.query_features_proj(self.query_features_block(qf))

    def _fold(self, f8, qf, final, d4):
        u = _u(self, qf)                                                      # (B, N, d) = W_q q' + b_q
        Ws = self.spatial_features_proj.weight.view(self.spatial_features_proj.out_channels, -1)
        v = u @ Ws.to(u.dtype)                                                # u^T W_s, (B, N, in)
        c = u @ self.spatial_features_proj.bias.to(u.dtype)                   # u . b_s, (B, N)
        l8 = torch.einsum("bchw,bnc->bnhw", f8, v) + c[..., None, None]
        logits = F.interpolate(l8, size=final, mode="bilinear", align_corners=False)
        if d4 is not None and hasattr(self, "detail_proj"):
            Wd = self.detail_proj.weight.view(self.detail_proj.out_channels, -1)
            logits = logits + torch.einsum("bchw,bnc->bnhw", d4.to(u.dtype), u @ Wd.to(u.dtype)) \
                + (u @ self.detail_proj.bias.to(u.dtype))[..., None, None]
        if _CFG["refine"]:
            logits = logits + torch.einsum("bchw,bnc->bnhw", _refine(self, f8, final, d4), self.refine_q(u))
        return logits + self.bias

    def forward(self, spatial_features, query_features, image_size, skip_blocks=False):
        outs, final = _blocks(self, spatial_features, image_size, skip_blocks)
        d4 = _d4(self, final)
        return [_fold(self, outs[min(i, len(outs) - 1)], qf, final, d4) for i, qf in enumerate(query_features)]

    def sparse_forward(self, spatial_features, query_features, image_size, skip_blocks=False):
        outs, final = _blocks(self, spatial_features, image_size, skip_blocks)
        d4 = _d4(self, final)
        res = []
        for i, qf in enumerate(query_features):
            f8 = outs[min(i, len(outs) - 1)]
            u = _u(self, qf)
            sp = F.interpolate(self.spatial_features_proj(f8), size=final, mode="bilinear", align_corners=False)
            if d4 is not None and hasattr(self, "detail_proj"):
                sp = sp + self.detail_proj(d4.to(sp.dtype))
            q = u
            if _CFG["refine"]:
                sp = torch.cat([sp, _refine(self, f8, final, d4)], 1)
                q = torch.cat([u, self.refine_q(u)], -1)
            res.append({"spatial_features": sp, "query_features": q, "bias": self.bias})
        return res

    def forward_export(self, spatial_features, query_features, image_size, skip_blocks=False):
        outs, final = _blocks(self, spatial_features, image_size, skip_blocks)
        return [_fold(self, outs[-1], query_features[0], final, _d4(self, final))]

    SegmentationHead.__init__ = init
    SegmentationHead.forward = forward
    SegmentationHead.sparse_forward = sparse_forward
    SegmentationHead.forward_export = forward_export
    SegmentationHead._ap5_unfolded = sparse_forward   # for the fold-vs-unfolded smoke test
    _installed.append("b1")


def install(variant: str) -> None:
    parts = [v for v in variant.split("+") if v and v != "control"]
    for v in parts:
        if v == "detail": _CFG["detail"] = True
        elif v.startswith("rf") and v[2:].isdigit(): _CFG["refine"] = int(v[2:])
    if _CFG["detail"] and "sta" not in parts:
        raise ValueError("detail needs sta")
    for v in parts:
        if v == "b1": install_b1()
        elif v in ("detail",) or (v.startswith("rf") and v[2:].isdigit()):
            if "b1" not in parts: raise ValueError(f"{v} needs b1")
            _installed.append(v)
        elif v == "sta":
            import arch_patches4; arch_patches4.install_sta(); _installed.append("sta")
        elif v == "tapln5": install_tapln5()
        elif v == "wincache": _install_encoder(None); _installed.append("wincache")
        elif v == "g2581": _install_encoder([0, 1, 3, 4, 6, 7, 9, 10]); _installed.append("g2581")
        elif v == "lateglobal": _install_encoder([0, 1, 2, 4, 5, 7, 8]); _installed.append("lateglobal")
        elif v == "fastrope":
            import arch_patches3; arch_patches3.install_fastrope(); _installed.append("fastrope")
        elif v == "cudnn": install_cudnn()
        elif v == "cl": install_cl()
        else: raise ValueError(f"unknown variant {v}")
    print(f"[arch-patch5] installed: {_installed} cfg={_CFG}", flush=True)


def describe(net) -> str:
    enc = net.backbone[0].encoder
    sh = net.segmentation_head
    new = sum(p.numel() for n, p in net.named_parameters() if any(s in n for s in ("sta_stem", "detail_proj", "refine_", "tap_ln")))
    return (f"windowed={sorted(enc.window_block_indexes)} mask_blocks={len(sh.blocks)} tap_ln={hasattr(enc, 'tap_ln')} "
            f"new_params={new} patches={_installed}")
