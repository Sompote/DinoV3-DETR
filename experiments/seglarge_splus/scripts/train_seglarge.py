"""COCO 2017 instance-segmentation training of DinoV3DETRSegLarge (RF-DETR Seg Large layout: 672 px, 42x42 grid,
dec_layers 5, 200 queries, num_windows 2) with a ViT-S+ backbone (dinov3_windowed_splus,
facebook/dinov3-vits16plus-pretrain-lvd1689m). Same recipe path as configs/train_coco_seg.py (repo Python API: EMA,
COCO bbox+segm eval, best-model export, last.ckpt). Warm start: rf-detr-seg-large.pt minus encoder tensors (repo default).
Re-running the same command resumes from <out>/last.ckpt.
"""
import argparse
import os


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--encoder", default="dinov3_windowed_splus")
    p.add_argument("--resolution", type=int, default=672)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-encoder", type=float, default=1.5e-4)
    p.add_argument("--ckpt-interval", type=int, default=2)
    p.add_argument("--warmup-epochs", type=float, default=0.0)
    p.add_argument("--lr-drop", type=int, default=None)
    p.add_argument("--shim-log-every", type=float, default=600.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--persistent-workers", choices=["auto", "on", "off"], default="auto",
                   help="off = workers restart each epoch (bounds RAM growth; 2026-12-15 memory-cap kill)")
    a = p.parse_args()

    import matcher_scipy_shim  # configs/: lab image has no C compiler for Triton

    matcher_scipy_shim.install(log_every_s=a.shim_log_every)

    from rfdetr import DinoV3DETRSegLarge

    last = os.path.join(a.out, "last.ckpt")
    resume = None if (a.no_resume or not os.path.isfile(last)) else last
    print(f"[train_seglarge] args={vars(a)} resume={resume}", flush=True)

    model = DinoV3DETRSegLarge(num_classes=90, encoder=a.encoder, resolution=a.resolution)
    try:
        net = model.model.model
        enc = sum(p.numel() for n, p in net.named_parameters() if ".encoder." in n)
        tot = sum(p.numel() for p in net.parameters())
        print(f"[train_seglarge] params total={tot/1e6:.2f}M encoder={enc/1e6:.2f}M", flush=True)
    except Exception as e:  # informational only
        print(f"[train_seglarge] param count skipped: {e!r}", flush=True)
    model.train(
        dataset_file="coco",
        dataset_dir=a.data,
        output_dir=a.out,
        epochs=a.epochs,
        batch_size=a.batch,
        grad_accum_steps=a.accum,
        num_workers=a.workers,
        lr=a.lr,
        lr_encoder=a.lr_encoder,
        warmup_epochs=a.warmup_epochs,
        checkpoint_interval=a.ckpt_interval,
        tensorboard=True,
        progress_bar="tqdm",
        train_log_on_step=True,
        resume=resume,
        **({} if a.persistent_workers == "auto" else {"persistent_workers": a.persistent_workers == "on"}),
        **({"lr_scheduler_kwargs": {"lr_drop": a.lr_drop}} if a.lr_drop is not None else {}),
    )
    print("[train_seglarge] finished", flush=True)


if __name__ == "__main__":
    main()
