"""[round 3: arch_patches5 + train_patches5 (crop fix, matcher ratio 8, long EMA, post-load init)]"""
"""Short A/B fine-tunes (3 epochs) of DinoV3DETRSegSmall; --variant applies configs/arch_patches.py at class level
before the model is built (control = no patch). Otherwise identical to train_coco_seg_ft.py.

Original description: Low-LR fine-tune of DinoV3DETRSegSmall on COCO 2017 instance segmentation from given initial weights.

Same model/data/pipeline as configs/train_coco_seg.py (512 px, EMA, COCO bbox+segm eval every epoch, best model
selected on segm_mAP_50_95, SciPy matcher shim), but:
  * --init-weights: full model weights (encoder included) loaded via the repo's pretrain_weights path
    (training/module_model.py: load_pretrain_weights), so the RF-DETR COCO transfer is skipped. No optimizer state.
  * --lr-scheduler cosine with lr_scheduler_kwargs.min_factor: LR goes base -> base*min_factor over the run
    (applied as a factor to every param group, so the encoder group decays the same way).
Trainer max_epochs is taken from train_config.epochs. Re-running resumes from <out>/last.ckpt when it exists
(Lightning restores the full state, so --init-weights is then irrelevant).
"""
import argparse
import os
import sys

sys.path.insert(0, '/scratch/sompote.you/dinov3detr/configs')
import train_patches5  # noqa: E402  (installs the crop fix at import; needed in DataLoader workers)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init-weights", required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lr-encoder", type=float, default=1.5e-5)
    p.add_argument("--lr-scheduler", default="cosine")
    p.add_argument("--min-factor", type=float, default=0.1)
    p.add_argument("--warmup-epochs", type=float, default=0.0)
    p.add_argument("--ckpt-interval", type=int, default=2)  # 1 would disable last.ckpt in the repo's trainer
    p.add_argument("--matcher", choices=["scipy", "triton"], default="scipy")
    p.add_argument("--shim-log-every", type=float, default=600.0)
    p.add_argument("--resolution", type=int, default=None, help="model/training resolution (default 512)")
    p.add_argument("--variant", default="control", help="control | grid96 | lateglobal (configs/arch_patches.py)")
    p.add_argument("--matcher-ratio", type=int, default=8)
    p.add_argument("--ema-long-decay", type=float, default=0.99912)
    p.add_argument("--no-resume", action="store_true")
    a = p.parse_args()

    if not os.path.isfile(a.init_weights):
        raise SystemExit(f"init weights not found: {a.init_weights}")
    if a.matcher == "scipy":
        import matcher_scipy_shim  # configs/matcher_scipy_shim.py: lab has no C compiler for Triton

        matcher_scipy_shim.install(log_every_s=a.shim_log_every)

    import arch_patches5 as arch_patches

    arch_patches.install(a.variant)
    if a.matcher_ratio: train_patches5.install_matcher_ratio(a.matcher_ratio)
    train_patches5.install_post_load_init()
    if a.ema_long_decay: os.makedirs(a.out, exist_ok=True); train_patches5.install_long_ema(a.out, a.ema_long_decay)
    print(f'[train-patch5] installed: {train_patches5._installed}', flush=True)

    from rfdetr import DinoV3DETRSegSmall

    last = os.path.join(a.out, "last.ckpt")
    resume = None if (a.no_resume or not os.path.isfile(last)) else last
    print(f"[train_short_ab] args={vars(a)} resume={resume}", flush=True)

    model = DinoV3DETRSegSmall(num_classes=90, pretrain_weights=a.init_weights, **({"resolution": a.resolution} if a.resolution else {}))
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
        lr_scheduler=a.lr_scheduler,
        lr_scheduler_kwargs={"min_factor": a.min_factor},
        warmup_epochs=a.warmup_epochs,
        checkpoint_interval=a.ckpt_interval,
        eval_interval=1,
        best_model_metric="map",  # segmentation models monitor val/segm_mAP_50_95 (trainer.py _BEST_MODEL_MONITOR_KEYS)
        tensorboard=True,
        progress_bar="tqdm",
        train_log_on_step=True,
        resume=resume,
    )
    print("[train_short_ab] finished", flush=True)


if __name__ == "__main__":
    main()
