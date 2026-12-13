"""In-process architecture variants for DinoV3DETRSegSmall. No repository file is edited.

Patches are applied at CLASS level before any model is built, so the training model, its EMA copy (a deepcopy) and
any inference copy all get the same behaviour.

  grid96     : the mask head computes logits on 3x the token grid instead of image/4.
               At 512 px that is 96x96 (was 128x128); at every multi-scale training size it is the same ratio
               (image * 3/16). Done by handing SegmentationHead.{forward,sparse_forward,forward_export} an
               image_size scaled by 3/4; target_size = image_size // downsample_ratio(4) inside the repo code.
               No new parameters: the head is convolutional (depthwise 3x3 blocks + 1x1), so weights carry over.
  grid96at576: Fable A1. The mask grid is image/6 instead of image/4: 96x96 at 576 px input (the 128x128 head
               at 512 px becomes 96x96 at 576 px). Same mechanism as grid96 with image_size scaled by 2/3; during
               multi-scale training the grid scales with the input size (image/6 at every size).
  lateglobal : DINOv3 encoder blocks 10 and 11 use global attention: windowed blocks = [0,1,2,4,5,7,8]
               (default derived set is [0,1,2,4,5,7,8,10,11]). Done by passing window_block_indexes to
               rfdetr.models.backbone.dinov3.DinoV3.__init__, which already accepts it. No new parameters.
"""
import functools

WINDOWED_LATE_GLOBAL = [0, 1, 2, 4, 5, 7, 8]
_installed: list[str] = []


def _scale_by(num, den):
    def f(size):
        h, w = int(size[0]), int(size[1])
        return (h * num // den, w * num // den)
    return f


_scaled = _scale_by(3, 4)


def _install_grid(scale, flag, msg) -> None:
    from rfdetr.models.heads.segmentation import SegmentationHead

    if getattr(SegmentationHead, "_mask_grid_patched", None):
        raise RuntimeError(f"mask grid already patched with {SegmentationHead._mask_grid_patched}")
    for name in ("forward", "sparse_forward", "forward_export"):
        orig = getattr(SegmentationHead, name)

        def make(orig):
            @functools.wraps(orig)
            def wrapped(self, spatial_features, query_features, image_size, skip_blocks=False):
                return orig(self, spatial_features, query_features, scale(image_size), skip_blocks)

            return wrapped

        setattr(SegmentationHead, name, make(orig))
    SegmentationHead._mask_grid_patched = flag
    _installed.append(flag)
    print(msg, flush=True)


def install_grid96at576() -> None:
    _install_grid(_scale_by(2, 3), "grid96at576", "[arch-patch] mask grid = image/6 (96x96 at 576 px)")


def install_grid96() -> None:
    from rfdetr.models.heads.segmentation import SegmentationHead

    if getattr(SegmentationHead, "_mask_grid_3x", False):
        return
    for name in ("forward", "sparse_forward", "forward_export"):
        orig = getattr(SegmentationHead, name)

        def make(orig):
            @functools.wraps(orig)
            def wrapped(self, spatial_features, query_features, image_size, skip_blocks=False):
                return orig(self, spatial_features, query_features, _scaled(image_size), skip_blocks)

            return wrapped

        setattr(SegmentationHead, name, make(orig))
    SegmentationHead._mask_grid_3x = True
    _installed.append("grid96")
    print("[arch-patch] mask grid = 3x token grid (96x96 at 512 px)", flush=True)


def install_lateglobal() -> None:
    from rfdetr.models.backbone import dinov3

    cls = dinov3.DinoV3
    if getattr(cls, "_late_global", False):
        return
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def init(self, *args, **kwargs):
        kwargs["window_block_indexes"] = list(WINDOWED_LATE_GLOBAL)
        orig_init(self, *args, **kwargs)

    cls.__init__ = init
    cls._late_global = True
    _installed.append("lateglobal")
    print(f"[arch-patch] DINOv3 windowed blocks = {WINDOWED_LATE_GLOBAL} (blocks 10-11 global)", flush=True)


def install(variant: str) -> None:
    for v in [x for x in variant.split("+") if x and x != "control"]:
        {"grid96": install_grid96, "grid96at576": install_grid96at576, "lateglobal": install_lateglobal}[v]()


def describe(net) -> str:
    enc = net.backbone[0].encoder
    return f"windowed={sorted(getattr(enc, 'window_block_indexes', []))} patches={_installed}"
