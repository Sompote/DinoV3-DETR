# DinoV3-DETR

DinoV3-DETR is a real-time model for object detection and instance segmentation built on [RF-DETR](https://github.com/roboflow/rf-detr) (Robinson et al., 2026). It adds two things to RF-DETR. The first is a new backbone, Meta's [DINOv3](https://github.com/facebookresearch/dinov3) vision transformer (Siméoni et al., 2025), in place of DINOv2. The second is an optional **mixture-of-experts (MoE) ordinal head** for label sets whose classes carry an ordered grade, such as rock-mass quality A to E or damage from slight to severe. The decoder, multi-scale projector, training loop and export path are RF-DETR's own, so the code base is a fork of RF-DETR rather than a new detector. We keep RF-DETR's licence, copyright headers and citation, and readers should treat this repository as derived work built on RF-DETR.

| Component        | RF-DETR                       | DinoV3-DETR                                                         |
| ---------------- | ----------------------------- | ------------------------------------------------------------------- |
| Backbone         | DINOv2 with registers         | DINOv3 (ViT-S/16 default, S+/B/L/H+ selectable)                     |
| Position encoding | learned absolute, interpolated | 2D RoPE, any input divisible by `16 × num_windows`                |
| Class head       | independent sigmoids          | independent sigmoids, plus an optional MoE ordinal head for graded classes |
| Decoder, projector, losses, export | RF-DETR          | unchanged                                                           |

## The DINOv3 backbone

The backbone change replaces RF-DETR's DINOv2-with-registers encoder with a DINOv3 ViT pretrained on LVD-1689M. DINOv3 differs from DINOv2 in three ways that the port has to handle. It uses 16-pixel patches, which matches the patch size that RF-DETR Nano, Small, Medium and Large already use, so the projector and decoder need no change. It carries four register tokens next to the CLS token. It encodes position with 2D rotary embeddings (RoPE) on the patch tokens instead of a learned absolute table, so the encoder accepts any input whose sides are divisible by `16 × num_windows` without interpolating weights, and export needs no position-table freeze.

We keep RF-DETR's windowed attention, in which layers that do not feed the decoder attend inside `num_windows × num_windows` windows while the output layers attend globally. Each window keeps its patches' global RoPE coordinates, so a windowed layer computes exactly the attention of the global layer restricted to that window, and the prefix tokens (CLS and registers) are copied into every window and averaged afterwards. We switch off DINOv3's RoPE coordinate augmentation (`pos_embed_rescale`) so that the detector sees the same patch coordinates in training and evaluation. The encoder plugs into RF-DETR through its backbone registry (`rfdetr.models.backbone.register_backbone`), so layer-wise learning-rate decay, the drop-path schedule, gradient checkpointing and LoRA work unchanged. The implementation is in `src/rfdetr/models/backbone/dinov3.py`.

## Models

DinoV3-DETR comes in two families, detection models that predict boxes and segmentation models that predict a box and a mask for every instance. Both families use a DINOv3 ViT-S/16 encoder by default.

### Object detection

Each detection model keeps the decoder, query count and resolution of the RF-DETR variant it is built from, because RF-DETR's detection models already use 16-pixel patches.

| Class              | Name                 | Built on       | Resolution | Default encoder         |
| ------------------ | -------------------- | -------------- | ---------- | ----------------------- |
| `DinoV3DETRNano`   | `dinov3-detr-nano`   | RF-DETR Nano   | 384        | `dinov3_windowed_small` |
| `DinoV3DETRSmall`  | `dinov3-detr-small`  | RF-DETR Small  | 512        | `dinov3_windowed_small` |
| `DinoV3DETRMedium` | `dinov3-detr-medium` | RF-DETR Medium | 576        | `dinov3_windowed_small` |
| `DinoV3DETRLarge`  | `dinov3-detr-large`  | RF-DETR Large  | 704        | `dinov3_windowed_small` |

### Instance segmentation

RF-DETR's segmentation models use 12-pixel patches, which DINOv3 cannot load, so each segmentation model switches to 16-pixel patches and raises the resolution to keep the patch grid, and with it the encoder cost, of the RF-DETR variant. The mask head, decoder and query count are unchanged.

| Class                 | Name                     | Built on           | Resolution (RF-DETR) | Patch grid | Queries |
| --------------------- | ------------------------ | ------------------ | -------------------- | ---------- | ------- |
| `DinoV3DETRSegNano`   | `dinov3-detr-seg-nano`   | RF-DETR Seg Nano   | 416 (312)            | 26 × 26    | 100     |
| `DinoV3DETRSegSmall`  | `dinov3-detr-seg-small`  | RF-DETR Seg Small  | 512 (384)            | 32 × 32    | 100     |
| `DinoV3DETRSegMedium` | `dinov3-detr-seg-medium` | RF-DETR Seg Medium | 576 (432)            | 36 × 36    | 200     |
| `DinoV3DETRSegLarge`  | `dinov3-detr-seg-large`  | RF-DETR Seg Large  | 672 (504)            | 42 × 42    | 200     |

### Encoder sizes

Any of the five LVD-1689M DINOv3 sizes can be selected through the `encoder` argument, and dropping `windowed_` from the name gives global attention in every layer. The parameter counts below were measured on the built encoders.

| Size   | Encoder name              | Hugging Face weights                           | Encoder parameters |
| ------ | ------------------------- | ---------------------------------------------- | ------------------ |
| ViT-S  | `dinov3_windowed_small`   | `facebook/dinov3-vits16-pretrain-lvd1689m`     | 21.6 M             |
| ViT-S+ | `dinov3_windowed_splus`   | `facebook/dinov3-vits16plus-pretrain-lvd1689m` | 28.7 M             |
| ViT-B  | `dinov3_windowed_base`    | `facebook/dinov3-vitb16-pretrain-lvd1689m`     | 85.7 M             |
| ViT-L  | `dinov3_windowed_large`   | `facebook/dinov3-vitl16-pretrain-lvd1689m`     | 303.1 M            |
| ViT-H+ | `dinov3_windowed_hplus`   | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | 840.6 M            |

## COCO checkpoint: `r3_full` (DinoV3-DETR-Seg-S, 512 px)

**Published COCO weights (primary download):** [Sompote/DinoV3-DETR-Seg-S-r3-full](https://huggingface.co/Sompote/DinoV3-DETR-Seg-S-r3-full) on Hugging Face — **48.85 Box AP**, **41.91 Mask AP** (42.13 rescored), **64.13 Mask AP50**, **0.918 ms/img** (bs32 FP16 eager +cuDNN, RTX 5090), **33.5M** params.

`r3_full` is a `DinoV3DETRSegSmall` trained on COCO 2017 instance segmentation at 512 px and tuned for latency. It keeps the DINOv3 ViT-S/16 encoder, the RF-DETR decoder and 100 queries, and changes the encoder schedule, the stem and the mask head. The weights start from the DINOv3 encoder and the RF-DETR Seg-S COCO decoder (see "Starting from RF-DETR COCO weights"), were trained further on COCO train2017, and used no distillation.

| Part (variant tag)            | What it does |
| ----------------------------- | ------------ |
| `sta`                         | DEIMv2-style convolutional stem. Its stride-16 output is added to P4 through a zero-initialised 1x1 convolution, and its stride-4 output feeds the mask head. |
| `b1`                          | Mask head runs its four depthwise blocks at stride 8 (64x64 at 512 px). The 100 mask logit maps are computed at stride 8 by folding the pixel projection onto the query embeddings, then bilinearly upsampled to 128x128. |
| `detail`                      | Stride-4 detail features (16 channels) enter the mask logits through a zero-initialised 1x1 projection. |
| `rf64`                        | A 64-channel depthwise refinement block at stride 4, with a zero-initialised query projection. |
| `tapln5`                      | A separate LayerNorm per encoder tap, applied in token space. |
| `g2581`                       | Global attention in encoder blocks 2, 5, 8 and 11 and windowed attention in the other eight, kept in window-major token order so no tensor is re-partitioned between blocks. |
| `fastrope`                    | Exact-math DINOv3 attention with cached RoPE. |
| `cudnn`                       | Depthwise convolutions go through cuDNN. |

The full variant string is `b1+sta+detail+rf64+tapln5+g2581+fastrope+cudnn`. It is applied as in-process class-level patches (`experiments/r3_full/patches/arch_patches5.py` and the earlier patch files it builds on), so no file under `src/rfdetr` changes and the stock models behave as before. The patches add 88,944 parameters to the stock `DinoV3DETRSegSmall`, and the checkpoint holds 33.5 M parameters in fp32.

### Results

COCO val2017, all 5,000 images, pycocotools, top 100 detections per image. Speed is milliseconds per image at batch 32, fp16, eager mode, on one RTX 5090, with "default" meaning the repository's own depthwise-convolution path and "+cuDNN" meaning the cuDNN path. The raw weights of the last epoch (`last_raw`) are scored.

| Model                          | Res. | Box AP | APs / APm / APl        | Mask AP (rescored) | Mask AP50 (rescored) | ms/img default | ms/img +cuDNN |
| ------------------------------ | ---- | ------ | ---------------------- | ------------------ | -------------------- | -------------- | ------------- |
| **`r3_full`** (`last_raw`)     | 512  | 48.85  | 25.31 / 53.95 / 70.91  | 41.91 (42.13)      | 64.13 (64.22)        | 1.029          | 0.918         |
| DinoV3-DETR-Seg-S, unmodified, same 12-epoch recipe (`pa_control`, EMA weights) | 512 | 48.71 | 25.87 / 54.38 / 70.30 | 41.92 (42.16) | 64.06 (64.19) | 1.459 | not measured |
| RF-DETR Seg-S (published model) | 384 | 51.07  | 29.60 / 56.64 / 71.41  | 42.96 (43.18)      | 66.24 (66.35)        | 0.964          | 0.767         |

Read the table as follows. Against the unmodified DinoV3-DETR-Seg-S trained the same way, `r3_full` gives the same accuracy (48.85 against 48.71 box AP, 41.91 against 41.92 mask AP) at 0.71 times the default-path latency (1.029 against 1.459 ms). Against RF-DETR Seg-S it is 2.2 box AP and 1.05 mask AP behind and about 7% slower with the default path (1.029 against 0.964 ms) and 20% slower with cuDNN (0.918 against 0.767 ms), so it does not beat RF-DETR Seg-S on this benchmark. Small objects are the largest gap (APs 25.31 against 29.60). RF-DETR Seg-S runs at 384 px with 12-px patches and `r3_full` at 512 px with 16-px patches, so both have a 32 x 32 patch grid. The timings come from separate runs on one card, and repeated timings of the same model differ by a few thousandths of a millisecond. The logs behind every number are in `experiments/r3_full/logs/`.

### Download and use

Weights are published on Hugging Face (primary source):

- **Model card:** [Sompote/DinoV3-DETR-Seg-S-r3-full](https://huggingface.co/Sompote/DinoV3-DETR-Seg-S-r3-full)
- **Direct weight download:** [r3_full_last_raw.pth](https://huggingface.co/Sompote/DinoV3-DETR-Seg-S-r3-full/resolve/main/r3_full_last_raw.pth)

| File | Size | Format | SHA-256 |
| ---- | ---- | ------ | ------- |
| [`r3_full_last_raw.pth`](https://huggingface.co/Sompote/DinoV3-DETR-Seg-S-r3-full/resolve/main/r3_full_last_raw.pth) | 134,314,061 bytes (~128 MiB) | fp32 | `b03f48282e178eec2d557b71642cfff7a39bbe2efd074f4c69ec3ef8957e274b` |

Verified COCO val2017 (`last_raw`): **48.85 Box AP**, **41.91 Mask AP** (42.13 rescored), **64.13 Mask AP50**, **0.918 ms/img** at batch 32 FP16 eager +cuDNN on one RTX 5090, **33.5M** parameters.

The file is `{"model": state_dict, "epoch": ..., "note": ...}` with inference weights only (no optimiser state). The model builder first loads the DINOv3 ViT-S/16 encoder weights from the gated Hugging Face repository `facebook/dinov3-vits16-pretrain-lvd1689m` and then the checkpoint overwrites them, so you need access to that repository. The checkpoint contains a fine-tuned copy of the DINOv3 encoder, so **DINOv3's own licence terms apply** to it as well as this repository's.

```bash
pip install -e .

# Download weights (Hugging Face — primary)
curl -L -o r3_full_last_raw.pth \
  https://huggingface.co/Sompote/DinoV3-DETR-Seg-S-r3-full/resolve/main/r3_full_last_raw.pth
# or: wget -O r3_full_last_raw.pth \
#   https://huggingface.co/Sompote/DinoV3-DETR-Seg-S-r3-full/resolve/main/r3_full_last_raw.pth

python experiments/r3_full/r3_full.py --weights r3_full_last_raw.pth --image image.jpg --device cuda
```

```python
from huggingface_hub import hf_hub_download

weights = hf_hub_download(
    repo_id="Sompote/DinoV3-DETR-Seg-S-r3-full",
    filename="r3_full_last_raw.pth",
)

import sys
sys.path.insert(0, "experiments/r3_full")
import r3_full

net = r3_full.build(weights, device="cuda")   # installs the variant, builds the model, loads the weights
det = r3_full.detect(net, "image.jpg", threshold=0.5)        # boxes (xyxy, pixels), scores, labels, boolean masks
```

A GitHub Release mirror under tag `r3-full-v1` may be added later; until then, use the Hugging Face links above (a pending GitHub asset URL would 404).

Labels are COCO category ids. The training and evaluation scripts, exactly as they were run on the lab machine, are in `experiments/r3_full/scripts/`, with the training configuration and per-epoch metrics in `experiments/r3_full/logs/`. `scripts/pcoco_eval5.py` reproduces the accuracy numbers above and `scripts/latency5.py` the timings. These scripts still carry the lab's absolute paths, so edit `P` before running them elsewhere.

## COCO checkpoint: `seglarge_splus` (DinoV3-DETR-Seg-L with ViT-S+, 672 px)

**Published COCO weights:** [Sompote/DinoV3-DETR-Seg-L-splus-coco](https://huggingface.co/Sompote/DinoV3-DETR-Seg-L-splus-coco) on Hugging Face. Best epoch (25, EMA): **52.54 Box AP**, **43.24 Mask AP**, **67.42 Mask AP50** by the trainer's evaluation (52.37 / 45.71 / 68.50 with pycocotools), **42.42 M** params. That is **about 3.9 mask AP below RF-DETR-Seg-L** (47.1 Mask AP, 70.5 Mask AP50, published) by the trainer's numbers, and 1.39 mask AP below it by pycocotools, so this model does not match RF-DETR-Seg-L.

`seglarge_splus` is the stock `DinoV3DETRSegLarge` with its encoder switched from ViT-S to the DINOv3 ViT-S+/16 encoder, trained on COCO 2017 instance segmentation. No architecture patches are used, so the checkpoint loads into an unmodified build of this repository.

| Setting | Value |
| --- | --- |
| Model | `DinoV3DETRSegLarge` (`dinov3-detr-seg-large`): RF-DETR Seg Large decoder and mask head, 5 decoder layers, 200 queries, 2 attention windows |
| Encoder | `dinov3_windowed_splus`, [`facebook/dinov3-vits16plus-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m), 28.69 M parameters |
| Resolution | 672 px with 16-px patches, a 42 × 42 patch grid, the same grid as RF-DETR-Seg-L at 504 px with 12-px patches |
| Parameters | 42.42 M (fp32 checkpoint, 170 MB) |
| Initialisation | DINOv3 ViT-S+ encoder weights; every other weight from the RF-DETR Seg-L COCO checkpoint `rf-detr-seg-large.pt` with its 223 encoder tensors dropped (see "Starting from RF-DETR COCO weights") |
| Data | COCO train2017 (118,287 images), evaluated on val2017 (5,000 images) |
| Schedule | 60 epochs, batch 8 × gradient accumulation 2 (effective 16), lr 1e-4, encoder lr 1.5e-4 (layer decay 0.8), weight decay 1e-4, step schedule with a ×0.1 drop at epoch 50, no warm-up, EMA decay 0.993, AMP, repository default augmentation (per-batch multi-scale) |
| Distillation | none |
| Hardware | one RTX 5090 (32 GB), about 63 min of training per epoch, 2026-12-13 to 2026-12-16 |

The run was launched once and resumed once. At the start of epoch 35 the lab's per-card RAM cap killed it, because 16 persistent data-loader workers had grown past the limit. It was resumed from `last.ckpt` (end of epoch 34) with 8 workers that restart every epoch (`--persistent-workers off`, a flag added to the training script for this). Batch size, accumulation, learning-rate schedule and epoch count did not change. `training_config.json` records the resumed run, so it shows `num_workers: 8`. The exact commands are in `experiments/seglarge_splus/logs/run_history.txt`.

### Results

COCO val2017, all 5,000 images, EMA weights. "Trainer" is the COCO evaluation the training loop runs after every epoch (`metrics.csv`, columns `val/ema_*`). "pycocotools" is `experiments/seglarge_splus/seglarge_splus.py eval`, the same protocol as the `r3_full` numbers: square resize to 672, top 100 (query, class) pairs, masks upsampled to the original image size, scored against the official annotations. On the earlier DinoV3-DETR-Seg-S run, the trainer's mask AP read about 1.5 AP lower than pycocotools while box AP agreed, so the two are listed separately.

| Model | Weights | Evaluation | Box AP | Mask AP | Mask AP50 |
| --- | --- | --- | --- | --- | --- |
| **`seglarge_splus`**, best epoch 25 | `checkpoint_best_total.pth` (EMA) | trainer | 52.54 | 43.24 | 67.42 |
| | | pycocotools | 52.37 | 45.71 | 68.50 |
| `seglarge_splus`, final epoch 59 | `last_ema.pth` (EMA) | trainer | 52.23 | 42.82 | 67.07 |
| | | pycocotools | 52.11 | 45.27 | 68.12 |
| RF-DETR-Seg-L | published model, 504 px | published | not compared here | 47.1 | 70.5 |

Read the table as follows. By the trainer's numbers the best checkpoint is 3.86 mask AP and 3.08 mask AP50 behind RF-DETR-Seg-L. By pycocotools it is 1.39 mask AP and 2.00 mask AP50 behind. Either way, **DinoV3-DETR-Seg-L with ViT-S+ does not reach RF-DETR-Seg-L on COCO**, even though both use a 42 × 42 patch grid. The RF-DETR-Seg-L figures are the published ones and were not re-measured with our scripts. The pycocotools protocol is the closer like-for-like comparison with published numbers: the same protocol scored the published RF-DETR-Seg-S checkpoint at 42.96 mask AP, close to its reported 43.1 (see `r3_full`), whereas the trainer's mask AP for this model is 2.47 AP lower than pycocotools. Accuracy peaked early: by the trainer's metric box AP stayed between 52.33 and 52.59 from epoch 25 to 34 (best box AP 52.59 at epoch 32, best mask AP 43.24 at epoch 25), then drifted down to 51.75 box AP / 42.49 mask AP at epoch 49. The learning-rate drop at epoch 50 recovered only part of that, so the final epoch is below epoch 25. Latency has not been measured for this model. `checkpoint_best_total.pth` is the checkpoint the trainer selected on validation mask AP, so its validation score is slightly optimistic. In this run the trainer's `val/mAP_*` columns equal the `val/ema_*` columns in every row.

### Download and use

| File | Size | SHA-256 | Contents |
| ---- | ---- | ------- | -------- |
| [`checkpoint_best_total.pth`](https://huggingface.co/Sompote/DinoV3-DETR-Seg-L-splus-coco/resolve/main/checkpoint_best_total.pth) | 170,038,153 bytes | `7c4270506bc8af8878601cb39a71b5a25446129927a39fff90f8cb409b9bc43d` | best epoch 25, EMA |
| [`last_ema.pth`](https://huggingface.co/Sompote/DinoV3-DETR-Seg-L-splus-coco/resolve/main/last_ema.pth) | 170,039,800 bytes | `b833ecbca17d8ddab0d90334735cec4180ee371f30b27c94fde11dc33a165e80` | final epoch 59, EMA |

Both files hold inference weights only (no optimiser state), under the key `model`, together with the model and training configuration. The model builder first loads the DINOv3 ViT-S+/16 encoder from the gated repository `facebook/dinov3-vits16plus-pretrain-lvd1689m` and the checkpoint then overwrites it, so you need access to that repository. The checkpoint contains a fine-tuned copy of the DINOv3 encoder, so **DINOv3's own licence terms apply** to it as well as this repository's.

```bash
pip install -e .
huggingface-cli download Sompote/DinoV3-DETR-Seg-L-splus-coco checkpoint_best_total.pth --local-dir .

python experiments/seglarge_splus/seglarge_splus.py detect --weights checkpoint_best_total.pth --image image.jpg
python experiments/seglarge_splus/seglarge_splus.py eval --weights checkpoint_best_total.pth --coco /path/to/coco2017
```

```python
from huggingface_hub import hf_hub_download

weights = hf_hub_download("Sompote/DinoV3-DETR-Seg-L-splus-coco", "checkpoint_best_total.pth")

import sys
sys.path.insert(0, "experiments/seglarge_splus")
import seglarge_splus

net = seglarge_splus.build(weights, device="cuda")              # stock DinoV3DETRSegLarge + ViT-S+, weights loaded
det = seglarge_splus.detect(net, "image.jpg", threshold=0.5)    # boxes (xyxy, pixels), scores, labels, boolean masks
```

The same checkpoint also loads through the regular API: `DinoV3DETRSegLarge(num_classes=90, encoder="dinov3_windowed_splus", pretrain_weights="checkpoint_best_total.pth")`. Labels are COCO category ids. The training script, run script and matcher shim, exactly as they were run on the lab machine, are in `experiments/seglarge_splus/scripts/`, with the training configuration, per-epoch metrics, run history and the two pycocotools evaluation logs in `experiments/seglarge_splus/logs/`. The scripts still carry the lab's absolute paths, so edit `P` before running them elsewhere. `matcher_scipy_shim.py` replaces the Triton Hungarian matcher with SciPy, because the lab image has no C compiler for Triton; it does not change the matching.

## Installation

The package installs as `rfdetr`, the same import name as upstream, so it should go into its own environment. It needs Python 3.10 or newer, PyTorch 2.5 or newer and transformers 5.x.

```bash
git clone https://github.com/Sompote/DinoV3-DETR.git
cd DinoV3-DETR
pip install -e ".[train]"
```

The DINOv3 weights are gated on the Hugging Face Hub. Accept the licence on the model page of the encoder you want (for ViT-S, [facebook/dinov3-vits16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)) and log in once before the first training run.

```bash
hf auth login
```

## Starting from RF-DETR COCO weights

Every DinoV3-DETR model starts from two pretrained sources by default. The encoder comes from the DINOv3 LVD-1689M weights, and everything after it (the multi-scale projector, the deformable decoder, the object queries and the class, box and mask heads) comes from the RF-DETR checkpoint of the same size trained on COCO. The loader drops the checkpoint's DINOv2 encoder, keeps the DINOv3 encoder, and reuses RF-DETR's own logic for aligning the class head and slicing the query groups, so fine-tuning on a custom dataset starts from a COCO-trained detector instead of a random decoder.

| Model                 | COCO checkpoint transferred |
| --------------------- | --------------------------- |
| `DinoV3DETRNano`      | `rf-detr-nano.pth`          |
| `DinoV3DETRSmall`     | `rf-detr-small.pth`         |
| `DinoV3DETRMedium`    | `rf-detr-medium.pth`        |
| `DinoV3DETRLarge`     | `rf-detr-large-2026.pth`    |
| `DinoV3DETRSegNano`   | `rf-detr-seg-nano.pt`       |
| `DinoV3DETRSegSmall`  | `rf-detr-seg-small.pt`      |
| `DinoV3DETRSegMedium` | `rf-detr-seg-medium.pt`     |
| `DinoV3DETRSegLarge`  | `rf-detr-seg-large.pt`      |

A 6-epoch fine-tune of `DinoV3DETRSegNano` on a synthetic segmentation set of 200 images (four shape classes, one seed, real DINOv3 and RF-DETR weights, RTX 5060 Ti) shows what the warm start buys early in training. Validation mAP50:95 of the EMA weights (`val/ema_mAP_50_95`) reached 0.289 after the second epoch and 0.759 after the sixth with the COCO transfer, against 0.0001 and 0.061 with a random decoder. The synthetic shapes are far easier than real data, so the size of this gap should not be carried over, but the direction is clear.

The checkpoint is downloaded from Roboflow on first use into the model cache (`~/.roboflow/models`, or the directory in `RF_HOME`). Another checkpoint is chosen with `coco_pretrain_weights`, and `coco_pretrain_weights=None` turns the transfer off so that the decoder starts from random weights. The transfer applies only when `pretrain_weights` is `None`, so a DinoV3-DETR checkpoint of your own, passed as `pretrain_weights`, loads in full as usual.

```python
from rfdetr import DinoV3DETRSmall

model = DinoV3DETRSmall()                                              # DINOv3 encoder + RF-DETR Small COCO decoder
model = DinoV3DETRSmall(coco_pretrain_weights="rf-detr-medium.pth")    # transfer from another RF-DETR checkpoint
model = DinoV3DETRSmall(coco_pretrain_weights=None)                    # random decoder
```

The transferred projector was trained on DINOv2 features, and the DINOv3 features it now receives have the same width (384 for ViT-S) but a different distribution, so the transfer is a warm start for fine-tuning, not a working COCO detector. Predictions before fine-tuning should not be expected to be meaningful. With a wider DINOv3 encoder (ViT-B, L or H+) the projector's input layers no longer match in shape, and the loader skips them with a warning while the decoder and heads still transfer. How much the warm start helps on real data has not been measured yet.

## Usage

Training follows the RF-DETR API. An object detection model trains on a dataset with box annotations in COCO or YOLO format.

```python
from rfdetr import DinoV3DETRSmall

model = DinoV3DETRSmall()
model.train(dataset_dir="<DATASET_PATH>", epochs=100, batch_size="auto", lr=1e-4)
```

An instance segmentation model trains the same way on a dataset with polygon annotations (COCO segmentation or YOLO segmentation format), and its predictions carry one mask per instance in `detections.mask`.

```python
from rfdetr import DinoV3DETRSegSmall

model = DinoV3DETRSegSmall()
model.train(dataset_dir="<SEGMENTATION_DATASET_PATH>", epochs=100, batch_size="auto", lr=1e-4)

detections = model.predict("image.jpg", threshold=0.5)
masks = detections.mask  # (num_instances, height, width) boolean array
```

A larger encoder is selected when the model is built, for detection and segmentation models alike, and inference works as in RF-DETR.

```python
from rfdetr import DinoV3DETRMedium

model = DinoV3DETRMedium(encoder="dinov3_windowed_base")
detections = model.predict("image.jpg", threshold=0.5)
```

## Command-line interface

Installing the package with the `cli` extra (`pip install -e ".[train,cli]"`) adds the `rfdetr` command, RF-DETR's Lightning CLI. It has four subcommands, `fit`, `validate`, `test` and `predict`, and reads a YAML file in which `class_path` selects the model configuration, so a DinoV3-DETR model is chosen by naming its config class. Three ready-made configurations ship in `configs/`.

| Config file                               | Model                                     | Task                                   |
| ----------------------------------------- | ----------------------------------------- | -------------------------------------- |
| `configs/dinov3_detr_small.yaml`          | `DinoV3DETRSmallConfig`                   | object detection                       |
| `configs/dinov3_detr_seg_small.yaml`      | `DinoV3DETRSegSmallConfig`                | instance segmentation                  |
| `configs/dinov3_detr_seg_medium_moe.yaml` | `DinoV3DETRSegMediumConfig` + MoE head    | graded instance segmentation (rock set) |

Any field of the model or training configuration can be overridden on the command line with a dotted path, so one file serves many runs. The dataset path, class count and number of GPUs are the usual overrides. The CLI stops training on `trainer.max_epochs`, not on `train_config.epochs` (which still sets the learning-rate schedule), and Lightning runs 1000 epochs when `max_epochs` is missing, so the three files set it and a change of one should be matched by the other.

```bash
# train object detection
rfdetr fit --config configs/dinov3_detr_small.yaml \
  --model.train_config.init_args.dataset_dir /data/my_dataset \
  --model.model_config.init_args.num_classes 5 \
  --model.train_config.init_args.epochs 50 --trainer.max_epochs 50 \
  --trainer.devices 4

# train instance segmentation with a larger DINOv3 encoder
rfdetr fit --config configs/dinov3_detr_seg_small.yaml \
  --model.train_config.init_args.dataset_dir /data/my_seg_dataset \
  --model.model_config.init_args.encoder dinov3_windowed_base

# train with the MoE ordinal head
rfdetr fit --config configs/dinov3_detr_seg_medium_moe.yaml \
  --model.train_config.init_args.dataset_dir /data/rock_dataset

# switch off the RF-DETR COCO transfer
rfdetr fit --config configs/dinov3_detr_small.yaml \
  --model.model_config.init_args.coco_pretrain_weights null

# evaluate a trained checkpoint
rfdetr validate --config configs/dinov3_detr_small.yaml \
  --ckpt_path output/dinov3_detr_small/lightning_logs/version_0/checkpoints/<checkpoint>.ckpt

# print the fully resolved configuration, including every default
rfdetr fit --config configs/dinov3_detr_small.yaml --print_config
```

Every model class in the tables above has a config class of the same name with a `Config` suffix (for example `rfdetr.config.DinoV3DETRSegLargeConfig`), so a configuration for any other size is a copy of one of these files with a different `class_path`. Segmentation models need `rfdetr.config.SegmentationTrainConfig` as the training configuration class, as in the segmentation files. The CLI writes its Lightning checkpoints to `<trainer.default_root_dir>/lightning_logs/version_<n>/checkpoints/`, and each file sets `default_root_dir` to the run's output folder. `rfdetr fit --help` lists every option.

All three files were run end to end with `rfdetr fit` for one epoch on a synthetic dataset (real DINOv3 and RF-DETR COCO weights), and the MoE checkpoint was then scored with `rfdetr validate`. These runs also exposed two problems in the upstream CLI that this repository fixes or works around. jsonargparse 4.52 rejected every `class_path` naming a `ModelConfig` subclass, RF-DETR's own example files included, which `rfdetr.training.cli` now allows explicitly. Lightning also ignores `train_config.epochs` when it decides when to stop, which is why the files set `trainer.max_epochs`.

## The mixture-of-experts ordinal head

### Why an ordinal head

Some label sets hide an ordered grade inside the class. The rock-mass codes `A01 … E03` grade rock quality from A to E with three sub-codes each, and damage classes run from slight to severe. RF-DETR's class head scores every class with an independent sigmoid, so its loss treats a one-grade error exactly like a four-grade error and has no notion that grade B lies between A and C. Building the ordinal model *into* the class head was tried in the rock study and cost detection, because the factorised scores couple sibling classes. The MoE ordinal head therefore sits *beside* the class head. It reads the same decoder query and predicts only the grade, so the class head still decides which objects exist and how confident they are, and the boxes and masks are untouched.

### Architecture

```mermaid
flowchart LR
    Q["decoder query q<br/>(every decoder layer)"] --> CH["class head<br/>(unchanged)"]
    Q --> BH["box and mask heads<br/>(unchanged)"]
    Q --> E1["expert 1<br/>CORN, Linear(256→T)"]
    Q --> E2["expert 2<br/>CORN"]
    Q --> E3["expert 3<br/>CORN"]
    Q --> G["gate<br/>Linear(256→K), softmax"]
    E1 --> M["mixture of<br/>P(L > k)"]
    E2 --> M
    E3 --> M
    G --> M
    M --> F["fusion with<br/>class-head grade evidence"]
    CH --> F
    F --> OUT["detection with<br/>its fused grade"]
```

The head has `K` experts (three by default) and a gate, all reading the decoder query $\mathbf{q}$. For `L` ordered grades there are $T = L - 1$ thresholds, and each expert $e$ is a CORN ordinal regressor (Shi et al., 2023) that builds the exceedance probabilities as a chain product of conditional sigmoids,

$$P_e(L > k) = \prod_{j=0}^{k} \sigma\left(\mathbf{w}_{e,j}^\top \mathbf{q} + b_{e,j}\right), \qquad k = 0, \dots, T-1.$$

Every factor lies between 0 and 1, so $P_e(L > k)$ can only fall as $k$ rises and the grade probabilities are never negative. The gate gives each expert a weight $g = \mathrm{softmax}(W_g \mathbf{q} + b_g)$, in the manner of the classical mixture of experts (Jacobs et al., 1991), and the experts are mixed on their cumulative probabilities,

$$C_k = \sum_{e=1}^{K} g_e\, P_e(L > k).$$

A convex combination of non-increasing sequences is non-increasing, so the mixture stays rank-consistent. The head returns the conditional logits of the mixture, $z_k = \mathrm{logit}(C_k / C_{k-1})$ with $C_{-1} = 1$, which lets the loss and the fusion be written once for a single CORN head and reuse it unchanged for the mixture. The grade probabilities follow as $P(A) = 1 - C_0$, $P(B) = C_0 - C_1$, and so on up to $P(E) = C_{T-1}$. The idea behind the gate is that images from different sources, such as close-up tunnel-boring-machine faces and drill-and-blast faces, may grade on different visual cues, and each expert can take one of them.

### Training and inference

The head trains only on the queries that the Hungarian matcher assigns to a graded object, so unmatched queries and ungraded classes never touch it. The loss is the CORN conditional binary cross-entropy, in which threshold $k$ is trained only on objects whose true grade is at least $k$, and it is added at every decoder layer with a weight equal to the classification loss weight. The matcher, the classification loss and the box, mask and IoU losses are unchanged. At inference the head multiplies its grade distribution with the grade evidence of the class head (the best class score within each grade), picks the grade with the largest product, and moves the detection's best score to that grade while keeping the sub-class the class head chose. The post-processor, mask painting and evaluation tools then run unchanged, and exported models carry the same fusion.

The threshold biases are set so that a zero query gives a uniform grade distribution, the gate starts at equal weights, and the expert weights start random so that the experts can specialise. With three experts on a 256-wide query the head adds 3,855 parameters, about 0.01 % of a medium model, and `ordinal_experts=1` reduces it to a single CORN head without a gate.

### Using it

The head is off by default and is switched on through five model arguments, and it works with every detection and segmentation model in this repository.

| Argument              | Default | Meaning                                                                    |
| --------------------- | ------- | -------------------------------------------------------------------------- |
| `ordinal_levels`      | `0`     | Number of ordered grades; `0` switches the head off                         |
| `ordinal_subclasses`  | `1`     | Classes per grade inside the graded block                                   |
| `ordinal_experts`     | `3`     | Number of experts mixed by the gate; `1` gives a single CORN head           |
| `ordinal_loss_weight` | `1.0`   | Grading loss weight relative to the classification loss                     |
| `ordinal_fuse`        | `True`  | Fuse the grade into the class scores at inference and in exported models    |

The graded classes must be the first `ordinal_levels × ordinal_subclasses` class ids, laid out level-major (every sub-class of grade A, then of grade B, and so on), and any class after that block, such as a shotcrete class, is left ungraded. The example below is the rock-mass label set, with five grades of three sub-codes each and one ungraded class.

```python
from rfdetr import DinoV3DETRSegMedium

model = DinoV3DETRSegMedium(num_classes=16, ordinal_levels=5, ordinal_subclasses=3, ordinal_experts=3)
model.train(dataset_dir="<ROCK_DATASET_PATH>", epochs=15, batch_size=8, grad_accum_steps=2, lr=1e-4)
```

### Cautions and evidence

After fusion each query carries a single graded class, whereas the stock post-processor emits two or three class hypotheses per query, which COCO mAP rewards. The validator's mAP therefore drops even when boxes and masks are identical, so judge the head on grading metrics such as exact-grade accuracy, within-one-grade accuracy or quadratic weighted kappa. The head trains on few queries, about two matched objects per image per query group, so it can over-fit on long schedules, and a short schedule or checkpoint selection on a validation grading metric is safer. Nothing forces the experts to differ, and no load-balancing term is used, so inspect the mean gate weights per image source before reading the experts as specialised.

The head comes from a rock-mass grading study on RF-DETR-Seg-M (401 test images, 15 epochs). At one training seed the three-expert head gave the largest grading gain of any variant over the stock model, with within-one-grade accuracy rising from 0.864 to 0.926 and quadratic weighted kappa from 0.705 to 0.785. At a second seed all variants sat within noise of each other, and the stock model itself moved by 0.03 in within-one accuracy between the two seeds. Treat the head as promising rather than proven until it has been compared over several seeds on your data. These figures come from RF-DETR with a DINOv2 backbone, and the head has not yet been measured on a DINOv3 backbone.

The [RF-DETR documentation](https://rfdetr.roboflow.com) covers dataset formats, training options, segmentation heads and export, and all of it applies here.

## Status and limitations

Two DinoV3-DETR checkpoints trained on COCO are published: `r3_full`, a latency-tuned DinoV3-DETR-Seg-S, and `seglarge_splus`, a DinoV3-DETR-Seg-L with the ViT-S+ encoder (see above). No other DinoV3-DETR model or encoder size has a COCO checkpoint, for detection or for segmentation. The other models start from the DINOv3 encoder weights and the RF-DETR COCO weights for everything else (see "Starting from RF-DETR COCO weights"), which is a warm start rather than a trained DinoV3 detector, so expect fine-tuning to be needed even for COCO classes. `r3_full` is 2.2 box AP and 1.05 mask AP behind RF-DETR Seg-S on COCO val2017 and is slower, and `seglarge_splus` is 3.86 mask AP (trainer evaluation) or 1.39 mask AP (pycocotools) behind RF-DETR-Seg-L, so do not assume that DinoV3-DETR is more accurate than RF-DETR; measure it on your data. Apart from the `r3_full` and `seglarge_splus` figures in their own sections, this README reports no accuracy or speed figures. Both have been benchmarked on COCO val2017 only, and `seglarge_splus` has no latency measurement.

The port has been checked with randomly initialised encoders on an RTX 3080 (PyTorch 2.8, transformers 5.19). With global attention, the encoder's feature maps match the Hugging Face `DINOv3ViTModel` hidden states exactly (maximum absolute difference 0.0). A windowed layer matches a per-window reference computation to 0.0, and gradient checkpointing reproduces the plain forward pass. All four detection models and all four segmentation models build, run a mixed-precision training step and predict, and the segmentation models return one full-resolution mask per query, and `tests/models/backbone/test_dinov3.py` holds these checks, which pass together with RF-DETR's 117 existing backbone tests. The pretrained DINOv3 weights themselves have not yet been loaded in a test, because that needs gated Hub access. Two RF-DETR features stay DINOv2-only: input channel counts other than three (`num_channels`), and the split-einsum attention rewrite in the Apple Neural Engine export, which is written for DINOv2 layers. ONNX, TensorRT and the other export formats have not yet been run on a DinoV3-DETR model.

Against unmodified RF-DETR, the model, inference, CLI, utility and weight-loading test suites give the same 16 failures in both trees (pre-existing, environment-related), and this repository passes 3,009 tests to RF-DETR's 2,968, the difference being the tests it adds.

The MoE ordinal head has been checked in the same way, on an RTX A4000. Its tests in `tests/models/heads/test_ordinal.py` confirm that the vectorised CORN loss equals the per-threshold reference loop, that the gated mixture stays monotone and equals the gate-weighted expert probabilities, that a single expert reduces to a plain CORN head, and that fusion keeps each detection's best score and sub-class while leaving ungraded classes untouched. A 3-epoch training run of `DinoV3DETRSegNano` with the head on a synthetic four-class segmentation set logged `loss_ordinal` at every decoder layer, moved the gate away from its zero start, saved and reloaded the head exactly, and predicted masks from the reloaded checkpoint. This run checks the wiring only, with a randomly initialised encoder, and says nothing about grading accuracy.

## Citation

DinoV3-DETR is based on RF-DETR. If you use this code, please cite RF-DETR and DINOv3, and cite CORN and the mixture-of-experts paper as well if you use the MoE ordinal head.

```bibtex
@inproceedings{robinson2026rfdetr,
  title     = {RF-DETR: Real-Time Detection Transformer},
  author    = {Robinson, Isaac and Robicheaux, Peter and Popov, Matvei and Ramanan, Deva and Peri, Neehar},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2511.09554}
}

@article{simeoni2025dinov3,
  title   = {{DINOv3}},
  author  = {Sim{\'e}oni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc and Yi, Seungeun and Ramamonjisoa, Micha{\"e}l and Massa, Francisco and Haziza, Daniel and Wehrstedt, Luca and Wang, Jianyuan and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and Sentana, Leonel and Roberts, Claire and Vedaldi, Andrea and Tolan, Jamie and Brandt, John and Couprie, Camille and Mairal, Julien and J{\'e}gou, Herv{\'e} and Labatut, Patrick and Bojanowski, Piotr},
  journal = {arXiv preprint arXiv:2508.10104},
  year    = {2025}
}

@article{shi2023corn,
  title   = {Deep Neural Networks for Rank-Consistent Ordinal Regression Based on Conditional Probabilities},
  author  = {Shi, Xintong and Cao, Wenzhi and Raschka, Sebastian},
  journal = {Pattern Analysis and Applications},
  volume  = {26},
  pages   = {941--955},
  year    = {2023}
}

@article{jacobs1991moe,
  title   = {Adaptive Mixtures of Local Experts},
  author  = {Jacobs, Robert A. and Jordan, Michael I. and Nowlan, Steven J. and Hinton, Geoffrey E.},
  journal = {Neural Computation},
  volume  = {3},
  number  = {1},
  pages   = {79--87},
  year    = {1991}
}
```

## Licence

The code is released under the Apache License 2.0, the licence of RF-DETR, and the original Roboflow, Baidu (LW-DETR), Microsoft (Conditional DETR) and Facebook (DETR) copyright notices are kept in the source files. The DINOv3 weights are distributed by Meta under the separate DINOv3 License, which you accept on the Hugging Face model page and which governs any use of the pretrained encoder.
