"""Round-2 architecture variants (2026-12-11), class-level in-process patches, no tracked repo file edited.
Target: beat RF-DETR-Seg-S on box and mask AP at matched latency (~0.96 ms/img, batch 32, fp16, eager).
See ARCH_REDESIGN_ROUND2.md. Combine with '+'.

  p12      Patch-12 tokenisation of DINOv3 (native 16). The stored 16x16 patch-embedding kernel stays the trained
           parameter (checkpoints load unchanged); the forward uses its FlexiViT pseudo-inverse resize to 12x12, a
           fixed linear map (w12 = pinv(B^T) w16, B = bilinear 16->12 resize), so <x12, w12> ~= <x16, w16> for a patch
           x12 that is the downsampled x16. RoPE coordinates are normalised by the patch count, so a 32x32 grid gets
           the same coordinates at 384 px / patch 12 as at 512 px / patch 16. Use with model patch_size=12
           (the DinoV3 builder's patch-16 check is bypassed only for 12). 384 px -> 32x32 tokens, 96x96 mask grid.
  winfuse  Consecutive windowed blocks stay in window layout: partition once per run of windowed blocks and merge
           once (before a global block or a tap) instead of around every block. 4 partition/merge pairs instead of
           9 with the default schedule. Patch-token math is unchanged; the prefix tokens (CLS + 4 registers) are
           no longer averaged across windows between consecutive windowed blocks. Speed lever.
  grid3x   Mask-head grid = 3x the token grid (96x96 at 512 px with patch 16), i.e. Seg-S's mask cost.
  lorahiN  Round-1 rank-16 encoder adapters (B zero-init, mergeable) with LR = N x the top encoder LR
           (round 1 used N=1 and the adapters barely moved: ||BA||/||W|| ~ 0.0015).
  tapnorm  Round-1 per-tap conditioning (identity at init).
  fastrope Exact-math re-implementation of DINOv3 attention for speed: one fused q/k/v matmul; RoPE applied with
           cos/sin padded by identity rows for the 5 prefix tokens (no split/concat of prefix and patches); rotate_half
           done as a 64x64 signed-permutation matmul instead of a concat. Same function up to float rounding.
  tapnormhiN  tapnorm with LR = N x the top encoder LR (round 1: the tap scales moved only 0.1-0.3%).
"""
import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_installed: list[str] = []
_PI_CACHE: dict = {}


# ----------------------------------------------------------------------------------------------- p12
def _pi_matrix(old: int, new: int, device, dtype=torch.float32):
    key = (old, new, str(device))
    if key not in _PI_CACHE:
        eye = torch.eye(old * old, dtype=torch.float64).view(old * old, 1, old, old)
        B = F.interpolate(eye, size=(new, new), mode="bilinear", align_corners=False).view(old * old, new * new).T  # (new^2, old^2)
        M = torch.linalg.pinv(B.T)  # (new^2, old^2): w_new = M @ w_old
        _PI_CACHE[key] = M.to(device=device, dtype=dtype)
    return _PI_CACHE[key]


def resize_patch_kernel(w: torch.Tensor, new: int) -> torch.Tensor:
    o, c, k, _ = w.shape
    M = _pi_matrix(k, new, w.device)
    return (w.float().reshape(o * c, k * k) @ M.T).reshape(o, c, new, new).to(w.dtype)


def install_p12():
    from transformers.models.dinov3_vit import modeling_dinov3_vit as hf
    from rfdetr.models.backbone import dinov3

    emb_cls = hf.DINOv3ViTEmbeddings
    orig_emb = emb_cls.forward

    @functools.wraps(orig_emb)
    def emb_forward(self, pixel_values, bool_masked_pos=None):
        p = self.config.patch_size
        k = self.patch_embeddings.kernel_size[0]
        if p == k:
            return orig_emb(self, pixel_values, bool_masked_pos)
        b = pixel_values.shape[0]
        w = resize_patch_kernel(self.patch_embeddings.weight, p)
        pe = F.conv2d(pixel_values.to(w.dtype), w, self.patch_embeddings.bias, stride=p).flatten(2).transpose(1, 2)
        cls_token = self.cls_token.expand(b, -1, -1)
        reg = self.register_tokens.expand(b, -1, -1)
        return torch.cat([cls_token, reg, pe], dim=1)

    emb_cls.forward = emb_forward

    bb_cls = dinov3.DinoV3Backbone
    orig_build = bb_cls._build_encoder

    @functools.wraps(orig_build)
    def build(self, name, *, patch_size, **kw):
        if patch_size != 12:
            return orig_build(self, name, patch_size=patch_size, **kw)
        enc = orig_build(self, name, patch_size=16, **kw)
        enc.patch_size = 12
        enc.model.config.patch_size = 12  # shared by embeddings and RoPE
        return enc

    bb_cls._build_encoder = build
    _installed.append("p12")


# ----------------------------------------------------------------------------------------------- unified encoder forward
def _install_forward():
    from rfdetr.models.backbone import dinov3
    cls = dinov3.DinoV3
    if getattr(cls, "_ap3_forward", False):
        return

    def forward(self, x):
        block_size = self.patch_size * self.num_windows
        assert x.shape[2] % block_size == 0 and x.shape[3] % block_size == 0, (x.shape, block_size)
        b = x.shape[0]
        h, w = x.shape[2] // self.patch_size, x.shape[3] // self.patch_size
        x = x.to(self.model.embeddings.patch_embeddings.weight.dtype)
        rope = self.model.rope_embeddings(x)
        wrope = None
        if self.window_block_indexes:
            wrope = (self._window_rope(rope[0], b, h, w), self._window_rope(rope[1], b, h, w))
        hidden = self.model.embeddings(x)
        fuse = getattr(self, "_ap3_winfuse", False)
        windowed = False
        feats, t = [], 0
        last = self.out_feature_indexes[-1]
        for i, layer in enumerate(self.blocks[:last]):
            want_win = i in self.window_block_indexes
            if want_win and not windowed:
                hidden = self._window_partition(hidden, h, w); windowed = True
            elif not want_win and windowed:
                hidden = self._window_merge(hidden, b, h, w); windowed = False
            hidden = self._run_layer(layer, hidden, wrope if want_win else rope)
            is_tap = (i + 1) in self.out_feature_indexes
            if windowed and (not fuse or is_tap or (i + 1) not in self.window_block_indexes):
                hidden = self._window_merge(hidden, b, h, w); windowed = False
            if is_tap:
                hp = hidden[:, self.num_prefix_tokens:]
                if hasattr(self, "tapnorm_scale"):
                    hp = hp * self.tapnorm_scale[t].to(hp.dtype)
                pt = self.model.norm(hp)
                if hasattr(self, "tapnorm_weight"):
                    pt = pt * (1 + self.tapnorm_weight[t].to(pt.dtype)) + self.tapnorm_bias[t].to(pt.dtype)
                feats.append(pt.transpose(1, 2).reshape(b, -1, h, w).contiguous())
                t += 1
        return feats

    cls.forward = forward
    cls._ap3_forward = True


def install_winfuse():
    from rfdetr.models.backbone import dinov3
    _install_forward()
    cls = dinov3.DinoV3
    orig = cls.__init__

    @functools.wraps(orig)
    def init(self, *a, **k):
        orig(self, *a, **k)
        self._ap3_winfuse = True

    cls.__init__ = init
    _installed.append("winfuse")


def install_tapnorm():
    from rfdetr.models.backbone import dinov3
    _install_forward()
    cls = dinov3.DinoV3
    orig = cls.__init__

    @functools.wraps(orig)
    def init(self, *a, **k):
        orig(self, *a, **k)
        c, n = self._out_feature_channels[0], len(self.out_feature_indexes)
        self.tapnorm_scale = nn.Parameter(torch.ones(n, c))
        self.tapnorm_weight = nn.Parameter(torch.zeros(n, c))
        self.tapnorm_bias = nn.Parameter(torch.zeros(n, c))

    cls.__init__ = init
    _installed.append("tapnorm")


# ----------------------------------------------------------------------------------------------- lora with LR multiplier
def install_lorahi(mult: float, r: int = 16):
    import arch_patches2 as ap2
    from rfdetr.models.backbone import backbone as bb
    ap2.install_lora(r, float(r))  # adds adapters + sets their LR factor to 1.0
    base_rate = bb.get_dinov2_lr_decay_rate

    def rate(name, lr_decay_rate=1.0, num_layers=12):
        v = base_rate(name, lr_decay_rate=lr_decay_rate, num_layers=num_layers)
        return v * mult if ".lora_" in name else v

    bb.get_dinov2_lr_decay_rate = rate
    _installed.append(f"lorahi{mult:g}")


def _lr_mult(tag: str, mult: float):
    from rfdetr.models.backbone import backbone as bb
    base_rate = bb.get_dinov2_lr_decay_rate

    def rate(name, lr_decay_rate=1.0, num_layers=12):
        v = base_rate(name, lr_decay_rate=lr_decay_rate, num_layers=num_layers)
        return v * mult if tag in name else v

    bb.get_dinov2_lr_decay_rate = rate
    _installed.append(f"{tag}lr x{mult:g}")


def merge_lora(net):
    import arch_patches2 as ap2
    return ap2.merge_lora(net)


# ----------------------------------------------------------------------------------------------- grid3x
def install_grid3x():
    import arch_patches
    arch_patches.install_grid96()  # image_size * 3/4 -> grid = 3x the patch-16 token grid
    _installed.append("grid3x")


def install_fastrope():
    from transformers.models.dinov3_vit import modeling_dinov3_vit as hf
    cls = hf.DINOv3ViTAttention
    _rot_cache, _pad_cache = {}, {}

    def rot_matrix(d, device, dtype):
        key = (d, str(device), dtype)
        if key not in _rot_cache:
            R = torch.zeros(d, d)
            h = d // 2
            R[h:, :h] = -torch.eye(h)   # out[:, :h] = -x[:, h:]
            R[:h, h:] = torch.eye(h)    # out[:, h:] =  x[:, :h]
            _rot_cache[key] = R.to(device=device, dtype=dtype)
        return _rot_cache[key]

    def padded(cos, sin, n_tok):
        key = (cos.data_ptr(), sin.data_ptr(), tuple(cos.shape), n_tok)
        if key not in _pad_cache:
            if len(_pad_cache) > 64: _pad_cache.clear()
            npre = n_tok - cos.shape[-2]
            shp = list(cos.shape); shp[-2] = npre
            c = torch.cat([cos.new_ones(shp), cos], dim=-2)
            s_ = torch.cat([sin.new_zeros(shp), sin], dim=-2)
            _pad_cache[key] = (c, s_, cos, sin)  # keep refs so data_ptrs stay valid
        return _pad_cache[key][:2]

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, **kwargs):
        b, n, _ = hidden_states.shape
        H, d = self.num_heads, self.head_dim
        w = torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], 0)
        bias = [self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]
        if any(x is not None for x in bias):
            bias = torch.cat([x if x is not None else w.new_zeros(self.embed_dim) for x in bias], 0)
        else:
            bias = None
        qkv = F.linear(hidden_states, w.to(hidden_states.dtype), None if bias is None else bias.to(hidden_states.dtype))
        q, k, v = qkv.view(b, n, 3, H, d).permute(2, 0, 3, 1, 4).unbind(0)
        cos, sin = position_embeddings
        c, s_ = padded(cos, sin, n)
        c, s_ = c.to(q.dtype), s_.to(q.dtype)
        R = rot_matrix(d, q.device, q.dtype)
        q = torch.addcmul(q * c, q @ R, s_)
        k = torch.addcmul(k * c, k @ R, s_)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0 if not self.training else self.dropout, scale=self.scaling)
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.o_proj(out), None

    cls.forward = forward
    _installed.append("fastrope")


def install(variant: str) -> None:
    for v in [x for x in variant.split("+") if x and x != "control"]:
        if v == "p12": install_p12()
        elif v == "winfuse": install_winfuse()
        elif v == "tapnorm": install_tapnorm()
        elif v.startswith("tapnormhi"): install_tapnorm(); _lr_mult("tapnorm_", float(v[9:] or 10))
        elif v.startswith("lorahi"): install_lorahi(float(v[6:] or 10))
        elif v == "grid3x": install_grid3x()
        elif v == "fastrope": install_fastrope()
        else: raise ValueError(f"unknown variant {v}")
    print(f"[arch-patch3] installed: {_installed}", flush=True)


def patch_size_for(variant: str) -> int:
    return 12 if "p12" in variant.split("+") else 16


def describe(net) -> str:
    enc = net.backbone[0].encoder
    new = sum(p.numel() for n, p in net.named_parameters() if any(s in n for s in ("tapnorm_", "lora_")))
    return (f"patch={enc.patch_size} cfg_patch={enc.model.config.patch_size} winfuse={getattr(enc, '_ap3_winfuse', False)} "
            f"windowed={sorted(enc.window_block_indexes)} new_params={new} patches={_installed}")
