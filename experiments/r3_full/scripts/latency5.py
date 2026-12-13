"""[round 3: arch_patches5 version]"""
"""[arch_patches5 version of latency.py; the cl runtime trick also applies to --kind rf]"""
"""GPU latency of the model forward on the export path (LWDETR.export(): boxes, logits, last-layer masks).
Same settings for every model: batch 1, FP16 weights and input (model.half()), random normalised input at the model
resolution, no pre/post-processing, CUDA-event timing (rfdetr.export._benchmark._measure_cuda) with 100 warmup and
1000 timed runs, in two modes: eager PyTorch, and the same forward captured once into a CUDA graph and replayed.
Usage: latency.py --kind ours|rf [--variant control|grid96|lateglobal] [--res N]
"""
import argparse, statistics, sys, torch

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["ours", "rf"], required=True)
ap.add_argument("--variant", default="control")
ap.add_argument("--res", type=int, default=None)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--runs", type=int, default=1000)
ap.add_argument("--bs", type=int, default=1)
ap.add_argument("--weights", default=None)
a = ap.parse_args()
P = "/scratch/sompote.you/dinov3detr"
sys.path.insert(0, f"{P}/configs")
import arch_patches5 as arch_patches
arch_patches.install(a.variant)
from rfdetr import DinoV3DETRSegSmall, RFDETRSegSmall

dev = torch.device("cuda")
if a.kind == "ours":
    m = DinoV3DETRSegSmall(num_classes=90, **({"resolution": a.res} if a.res else {}), pretrain_weights=a.weights or f"{P}/ckpt/coco_seg_small_ft/checkpoint_best_ema.pth", device="cpu")
else:
    m = RFDETRSegSmall(device="cpu")
res = a.res or m.model.resolution
net = m.model.model.eval()
net.export()
net = net.to(dev).half()
x = torch.randn(a.bs, 3, res, res, device=dev, dtype=torch.half)

def timings(fn):
    for _ in range(a.warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    out = []
    for _ in range(a.runs):
        s.record(); fn(); e.record(); torch.cuda.synchronize(); out.append(s.elapsed_time(e))
    return out

def report(mode, t):
    t = sorted(t)
    print(f"LATENCY kind={a.kind} variant={a.variant} res={res} bs=1 fp16 mode={mode} runs={len(t)} "
          f"bs={a.bs} per_img_mean={statistics.mean(t)/a.bs:.3f}ms mean={statistics.mean(t):.3f}ms p50={t[len(t)//2]:.3f}ms p90={t[int(len(t)*0.9)]:.3f}ms min={t[0]:.3f}ms", flush=True)

with torch.inference_mode():
    o = net(x)
    print(f"[{a.kind}/{a.variant}] outputs " + " ".join(str(tuple(v.shape)) for v in o) + f" {arch_patches.describe(net) if a.kind == 'ours' else ''}", flush=True)
    from rfdetr.export._benchmark import measure_latency
    r = measure_latency(lambda: net(x), label=f"{a.kind}-eager", device=dev, warmup=a.warmup, runs=a.runs)
    print(f"REPO measure_latency eager: {r}", flush=True)
    report("eager", timings(lambda: net(x)))
    try:
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(10):
                net(x)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_out = net(x)
        report("cudagraph", timings(g.replay))
    except Exception as ex:
        print(f"cudagraph capture failed: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
